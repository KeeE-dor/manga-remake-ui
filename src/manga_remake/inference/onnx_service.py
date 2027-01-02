"""ONNX model contracts, lazy session caching, integrity/shape verification, and batched execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from time import perf_counter
from typing import Any, Callable, Mapping

import numpy as np

from ..domain.errors import EngineError, ErrorCode, PipelineStage
from ..pipeline.stage import CancelToken
from .device import emit_inference_log, normalize_requested_device, select_ort_providers
from .manifest import ModelSpec, load_models_manifest, model_path, resolve_models_dir, verify_model_file


@dataclass(frozen=True)
class OnnxOutputSpec:
    name: str
    rank: int
    fixed_dims: dict[int, int]
    dtype: str = "float32"
    value_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class OnnxModelSpec:
    model_id: str
    filename: str
    stage: PipelineStage
    input_name: str
    input_rank: int
    input_fixed_dims: dict[int, int]
    outputs: tuple[OnnxOutputSpec, ...]
    companions: tuple[str, ...] = ()
    smoke_input_shape: tuple[int, ...] = (1, 3, 224, 224)


ONNX_MODEL_SPECS: dict[str, OnnxModelSpec] = {
    "matcher_resnet50.onnx": OnnxModelSpec(
        model_id="matcher_resnet50.onnx",
        filename="matcher_resnet50.onnx",
        stage=PipelineStage.MATCH,
        input_name="input",
        input_rank=4,
        input_fixed_dims={1: 3, 2: 224, 3: 224},
        outputs=(OnnxOutputSpec(name="embedding", rank=2, fixed_dims={1: 2048}),),
        smoke_input_shape=(1, 3, 224, 224),
    ),
    "dinov2_vits14.onnx": OnnxModelSpec(
        model_id="dinov2_vits14.onnx",
        filename="dinov2_vits14.onnx",
        stage=PipelineStage.MATCH,
        input_name="pixel_values",
        input_rank=4,
        input_fixed_dims={1: 3, 2: 224, 3: 224},
        outputs=(OnnxOutputSpec(name="last_hidden_state", rank=3, fixed_dims={1: 257, 2: 384}),),
        smoke_input_shape=(1, 3, 224, 224),
    ),
    "xfeat_backbone.onnx": OnnxModelSpec(
        model_id="xfeat_backbone.onnx",
        filename="xfeat_backbone.onnx",
        stage=PipelineStage.ALIGN,
        input_name="image",
        input_rank=4,
        input_fixed_dims={1: 3},
        outputs=(
            OnnxOutputSpec(name="descriptors", rank=4, fixed_dims={1: 64}),
            OnnxOutputSpec(name="heatmap", rank=4, fixed_dims={}),
            OnnxOutputSpec(name="reliability", rank=4, fixed_dims={}),
        ),
        companions=("xfeat_backbone.onnx.data",),
        smoke_input_shape=(1, 3, 64, 64),
    ),
}

SessionKey = tuple[str, str, str, str]  # (model_id, file_fingerprint, requested_device, precision)
SessionFactory = Callable[[Path, list[str]], Any]


@dataclass
class _CachedSession:
    key: SessionKey
    spec: OnnxModelSpec
    session: Any
    requested_device: str
    actual_device: str
    active_providers: tuple[str, ...]
    warnings: tuple[str, ...]


def _default_session_factory(model_path: Path, providers: list[str], *, background=False) -> Any:
    import onnxruntime as ort

    if providers == ["CPUExecutionProvider"]:
        from .cpu_policy import session_options
        options = session_options(ort, background=background)
        return ort.InferenceSession(str(model_path), sess_options=options, providers=providers)

    # Load the existing PyTorch CUDA DLLs before ORT resolves its CUDA provider.
    import sys
    if sys.platform == "win32" and "CUDAExecutionProvider" in providers:
        import torch  # noqa: F401
    return ort.InferenceSession(str(model_path), providers=providers)


def _default_available_providers() -> list[str]:
    import onnxruntime as ort

    return list(ort.get_available_providers())


def _device_from_providers(active_providers: list[str]) -> str:
    if "CUDAExecutionProvider" in active_providers:
        return "cuda"
    if "CoreMLExecutionProvider" in active_providers:
        return "mps"
    return "cpu"


def _validate_outputs(
    spec: OnnxModelSpec,
    output_names: list[str],
    outputs: list[np.ndarray],
    expected_batch: int,
) -> dict[str, np.ndarray]:
    if len(output_names) != len(outputs):
        raise EngineError(
            spec.stage,
            ErrorCode.INVALID_SHAPE,
            f"{spec.model_id}: output count mismatch names={output_names} got={len(outputs)}",
        )
    by_name = dict(zip(output_names, outputs))
    for out_spec in spec.outputs:
        if out_spec.name not in by_name:
            raise EngineError(
                spec.stage,
                ErrorCode.INVALID_SHAPE,
                f"{spec.model_id}: missing required output {out_spec.name!r} (got {list(by_name)})",
            )
        arr = np.asarray(by_name[out_spec.name])
        if arr.dtype != np.float32:
            raise EngineError(
                spec.stage,
                ErrorCode.INVALID_SHAPE,
                f"{spec.model_id}.{out_spec.name}: expected float32, got {arr.dtype}",
            )
        if arr.ndim != out_spec.rank:
            raise EngineError(
                spec.stage,
                ErrorCode.INVALID_SHAPE,
                f"{spec.model_id}.{out_spec.name}: expected rank {out_spec.rank}, got shape={arr.shape}",
            )
        if arr.shape[0] != expected_batch:
            raise EngineError(
                spec.stage,
                ErrorCode.INVALID_SHAPE,
                f"{spec.model_id}.{out_spec.name}: batch dim {arr.shape[0]} != {expected_batch}",
            )
        for dim_idx, dim_val in out_spec.fixed_dims.items():
            if arr.shape[dim_idx] != dim_val:
                raise EngineError(
                    spec.stage,
                    ErrorCode.INVALID_SHAPE,
                    f"{spec.model_id}.{out_spec.name}: dim[{dim_idx}] {arr.shape[dim_idx]} != {dim_val}",
                )
        if not np.isfinite(arr).all():
            raise EngineError(
                spec.stage,
                ErrorCode.INVALID_SHAPE,
                f"{spec.model_id}.{out_spec.name}: non-finite values detected",
            )
        if out_spec.value_range is not None:
            lo, hi = out_spec.value_range
            if float(arr.min()) < lo or float(arr.max()) > hi:
                raise EngineError(
                    spec.stage,
                    ErrorCode.INVALID_SHAPE,
                    f"{spec.model_id}.{out_spec.name}: values [{float(arr.min()):.5f}, {float(arr.max()):.5f}] outside [{lo}, {hi}]",
                )
    return {out_spec.name: np.asarray(by_name[out_spec.name]) for out_spec in spec.outputs}


def _extract_output_names(session: Any, spec: OnnxModelSpec) -> list[str]:
    if hasattr(session, "get_outputs"):
        return [o.name for o in session.get_outputs()]
    return [o.name for o in spec.outputs]


def _extract_active_providers(session: Any, fallback: list[str]) -> list[str]:
    if hasattr(session, "get_providers"):
        return list(session.get_providers())
    return list(fallback)


class OnnxSessionManager:
    """Lazy cache manager for the 4 verified ONNX models."""

    def __init__(
        self,
        models_dir: Path | str | None = None,
        *,
        manifest: dict[str, ModelSpec] | None = None,
        requested_device: str = "auto",
        precision: str = "fp32",
        allow_cpu_fallback: bool = True,
        session_factory: SessionFactory | None = None,
        available_providers: list[str] | None = None,
        run_smoke_test: bool = True,
    ) -> None:
        self._models_dir = resolve_models_dir(models_dir)
        self._manifest = manifest
        self._requested_device = normalize_requested_device(requested_device)
        self._precision = str(precision).strip().lower() or "fp32"
        self._allow_cpu_fallback = bool(allow_cpu_fallback)
        self._session_factory = session_factory or _default_session_factory
        self._available_providers = available_providers
        self._run_smoke_test = bool(run_smoke_test)
        self._lock = threading.RLock()
        self._sessions: dict[SessionKey, _CachedSession] = {}
        self.model_load_sec = 0.0
        self._load_counts: dict[SessionKey, int] = {}
        self._warnings: list[str] = []

    @property
    def requested_device(self) -> str:
        return self._requested_device

    @property
    def allow_cpu_fallback(self) -> bool:
        return self._allow_cpu_fallback

    def _get_spec(self, model_id: str) -> OnnxModelSpec:
        spec = ONNX_MODEL_SPECS.get(model_id)
        if spec is None:
            raise EngineError(
                PipelineStage.CONFIG,
                ErrorCode.INVALID_CONFIG,
                f"unknown ONNX model_id: {model_id!r}",
            )
        return spec

    def _create_session_with_policy(
        self,
        model_path: Path,
        spec: OnnxModelSpec,
        req_dev: str,
    ) -> tuple[Any, str, list[str], list[str]]:
        avail = (
            list(self._available_providers)
            if self._available_providers is not None
            else _default_available_providers()
        )
        providers, expected_device, warnings = select_ort_providers(req_dev, avail)
        if req_dev in ("cuda", "mps") and not self._allow_cpu_fallback and expected_device == "cpu":
            raise EngineError(
                spec.stage,
                ErrorCode.EXTERNAL_TOOL_FAILED,
                f"{spec.model_id}: requested {req_dev} provider unavailable and cpu fallback is disabled (available={avail})",
            )
        try:
            session = self._session_factory(model_path, providers)
            active = _extract_active_providers(session, providers)
            actual = _device_from_providers(active)
            if expected_device != "cpu" and actual == "cpu":
                if not self._allow_cpu_fallback:
                    raise EngineError(
                        spec.stage,
                        ErrorCode.EXTERNAL_TOOL_FAILED,
                        f"{spec.model_id}: requested {expected_device} provider silently fell back to cpu (active={active})",
                    )
                warnings.append("gpu_provider_fallback_cpu")
                emit_inference_log(
                    "warn",
                    "onnx_provider_fallback_cpu",
                    model_id=spec.model_id,
                    requested=expected_device,
                    active=active,
                )
            return session, actual, active, warnings
        except EngineError:
            raise
        except Exception as exc:
            if not self._allow_cpu_fallback or providers == ["CPUExecutionProvider"]:
                raise EngineError(
                    spec.stage,
                    ErrorCode.EXTERNAL_TOOL_FAILED,
                    f"{spec.model_id}: ONNX session init failed: {exc}",
                ) from exc
            warnings.append("gpu_init_failed_fallback_cpu")
            emit_inference_log(
                "warn",
                "onnx_provider_fallback_cpu",
                model_id=spec.model_id,
                requested=expected_device,
                reason=str(exc)[:200],
            )
            session = self._session_factory(model_path, ["CPUExecutionProvider"])
            active = _extract_active_providers(session, ["CPUExecutionProvider"])
            return session, "cpu", active, warnings

    def get_session(
        self,
        model_id: str,
        *,
        requested_device: str | None = None,
        precision: str | None = None,
    ) -> _CachedSession:
        """Verify integrity, lazily load, smoke-test outputs, and cache the ONNX session."""
        spec = self._get_spec(model_id)
        req_dev = normalize_requested_device(
            self._requested_device if requested_device is None else requested_device
        )
        prec = self._precision if precision is None else str(precision).strip().lower()
        manifest = load_models_manifest() if self._manifest is None else self._manifest
        v_res = verify_model_file(
            self._models_dir,
            spec.filename,
            manifest,
            stage=spec.stage,
            strict=True,
            verify_hash=True,
        )
        fingerprint = f"{v_res.actual_size}:{v_res.actual_sha256}"
        key: SessionKey = (spec.model_id, fingerprint, req_dev, prec)
        with self._lock:
            cached = self._sessions.get(key)
            if cached is not None:
                return cached
            load_start = perf_counter()
            session, actual_device, active_providers, warnings = self._create_session_with_policy(
                v_res.path, spec, req_dev
            )
            if self._run_smoke_test:
                dummy = np.zeros(spec.smoke_input_shape, dtype=np.float32)
                out_names = _extract_output_names(session, spec)
                raw_outs = session.run(out_names, {spec.input_name: dummy})
                _validate_outputs(spec, out_names, raw_outs, expected_batch=spec.smoke_input_shape[0])
            entry = _CachedSession(
                key=key,
                spec=spec,
                session=session,
                requested_device=req_dev,
                actual_device=actual_device,
                active_providers=tuple(active_providers),
                warnings=tuple(warnings),
            )
            self.model_load_sec += perf_counter() - load_start
            self._sessions[key] = entry
            self._load_counts[key] = self._load_counts.get(key, 0) + 1
            self._warnings.extend(warnings)
            emit_inference_log(
                "info",
                "onnx_session_loaded",
                model_id=spec.model_id,
                requested_device=req_dev,
                actual_device=actual_device,
                providers=active_providers,
            )
            return entry

    def _rebuild_cpu_session(self, failed_entry: _CachedSession) -> _CachedSession:
        spec = failed_entry.spec
        m_path = model_path(self._models_dir, spec.filename)
        with self._lock:
            current = self._sessions.get(failed_entry.key)
            if current is not None and current is not failed_entry and current.actual_device == "cpu":
                return current
            load_start = perf_counter()
            session = self._session_factory(m_path, ["CPUExecutionProvider"])
            active = _extract_active_providers(session, ["CPUExecutionProvider"])
            if self._run_smoke_test:
                dummy = np.zeros(spec.smoke_input_shape, dtype=np.float32)
                out_names = _extract_output_names(session, spec)
                raw_outs = session.run(out_names, {spec.input_name: dummy})
                _validate_outputs(spec, out_names, raw_outs, expected_batch=spec.smoke_input_shape[0])
            warning_tag = "gpu_runtime_fallback_cpu"
            warnings = tuple(dict.fromkeys([*failed_entry.warnings, warning_tag]))
            cpu_entry = _CachedSession(
                key=failed_entry.key,
                spec=spec,
                session=session,
                requested_device=failed_entry.requested_device,
                actual_device="cpu",
                active_providers=tuple(active),
                warnings=warnings,
            )
            self.model_load_sec += perf_counter() - load_start
            self._sessions[failed_entry.key] = cpu_entry
            self._load_counts[failed_entry.key] = self._load_counts.get(failed_entry.key, 0) + 1
            self._warnings.append(warning_tag)
            return cpu_entry

    def run_batch(
        self,
        model_id: str,
        feed_or_array: np.ndarray | Mapping[str, np.ndarray],
        *,
        requested_device: str | None = None,
        precision: str | None = None,
        cancel_token: CancelToken | None = None,
    ) -> dict[str, np.ndarray]:
        """Execute a validated batch through a cached ONNX session."""
        spec = self._get_spec(model_id)
        if cancel_token is not None:
            cancel_token.check_cancelled(spec.stage)
        cached = self.get_session(model_id, requested_device=requested_device, precision=precision)
        if isinstance(feed_or_array, Mapping):
            if spec.input_name not in feed_or_array:
                raise EngineError(
                    spec.stage,
                    ErrorCode.INVALID_SHAPE,
                    f"{spec.model_id}: missing input {spec.input_name!r}",
                )
            arr = np.asarray(feed_or_array[spec.input_name], dtype=np.float32)
            feed = {spec.input_name: arr}
        else:
            arr = np.asarray(feed_or_array, dtype=np.float32)
            feed = {spec.input_name: arr}
        if arr.ndim != spec.input_rank:
            raise EngineError(
                spec.stage,
                ErrorCode.INVALID_SHAPE,
                f"{spec.model_id}: expected input rank {spec.input_rank}, got shape={arr.shape}",
            )
        for dim_idx, dim_val in spec.input_fixed_dims.items():
            if arr.shape[dim_idx] != dim_val:
                raise EngineError(
                    spec.stage,
                    ErrorCode.INVALID_SHAPE,
                    f"{spec.model_id}: input dim[{dim_idx}] {arr.shape[dim_idx]} != {dim_val}",
                )
        if cancel_token is not None:
            cancel_token.check_cancelled(spec.stage)
        out_names = _extract_output_names(cached.session, spec)
        try:
            raw_outs = cached.session.run(out_names, feed)
        except (EngineError, ValueError):
            raise
        except Exception as exc:
            if (
                not self._allow_cpu_fallback
                or cached.actual_device == "cpu"
                or cached.active_providers == ("CPUExecutionProvider",)
            ):
                raise
            emit_inference_log(
                "warning",
                "onnx_runtime_fallback_cpu",
                model_id=spec.model_id,
                reason=type(exc).__name__,
            )
            cached = self._rebuild_cpu_session(cached)
            out_names = _extract_output_names(cached.session, spec)
            raw_outs = cached.session.run(out_names, feed)
        return _validate_outputs(spec, out_names, raw_outs, expected_batch=int(arr.shape[0]))

    def load_count(self, key: SessionKey | str) -> int:
        with self._lock:
            if isinstance(key, str):
                return sum(count for k, count in self._load_counts.items() if k[0] == key)
            return self._load_counts.get(key, 0)

    def total_load_count(self) -> int:
        with self._lock:
            return sum(self._load_counts.values())

    def cached_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def release(self, key: SessionKey) -> bool:
        with self._lock:
            return self._sessions.pop(key, None) is not None

    def release_all(self) -> None:
        with self._lock:
            self._sessions.clear()

    def diagnostics(self) -> dict[str, Any]:
        with self._lock:
            return {
                "models_dir": str(self._models_dir),
                "requested_device": self._requested_device,
                "precision": self._precision,
                "cached_count": self.cached_count(),
                "total_load_count": self.total_load_count(),
                "load_counts": {str(k): v for k, v in self._load_counts.items()},
                "sessions": [
                    {
                        "model_id": entry.spec.model_id,
                        "requested_device": entry.requested_device,
                        "actual_device": entry.actual_device,
                        "active_providers": list(entry.active_providers),
                        "warnings": list(entry.warnings),
                    }
                    for entry in self._sessions.values()
                ],
                "warnings": list(self._warnings),
            }
