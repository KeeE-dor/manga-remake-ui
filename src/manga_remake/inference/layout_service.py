"""Direct Python apexD1 layout & RoMa inference service reusing `manga_remake.layout`."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np

from ..domain.errors import EngineError, ErrorCode, PipelineStage
from ..pipeline.stage import CancelToken
from .device import emit_inference_log, normalize_requested_device
from .manifest import resolve_models_dir


def _validate_roma_outputs(warp: np.ndarray, confidence: np.ndarray) -> None:
    warp_arr = np.asarray(warp)
    conf_arr = np.asarray(confidence)
    if warp_arr.ndim != 3 or warp_arr.shape[-1] != 2:
        raise EngineError(
            PipelineStage.ALIGN,
            ErrorCode.INVALID_SHAPE,
            f"RoMa warp must have shape (H, W, 2), got {warp_arr.shape}",
        )
    if conf_arr.ndim != 2 or conf_arr.shape != warp_arr.shape[:2]:
        raise EngineError(
            PipelineStage.ALIGN,
            ErrorCode.INVALID_SHAPE,
            f"RoMa confidence must match warp (H, W)={warp_arr.shape[:2]}, got {conf_arr.shape}",
        )
    if not np.isfinite(warp_arr).all() or not np.isfinite(conf_arr).all():
        raise EngineError(
            PipelineStage.ALIGN,
            ErrorCode.INVALID_SHAPE,
            "RoMa warp/confidence contains non-finite values",
        )


def _align_page_top(
    align_mod: Any,
    opts: dict[str, Any],
    base: np.ndarray,
    top: np.ndarray,
    raw: list[Any],
    root: Path,
    detector: Any,
    run_roma: bool,
    w: int,
    h: int,
    *,
    device_override: str | None = None,
    allow_cpu_fallback: bool = True,
    roma_loader: Callable[[Path], Any] | None = None,
    runtime_state: Any = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], int]:
    if not run_roma:
        interp = align_mod._interp_flag(opts["resample_filter"])
        aligned, in_bounds = align_mod._center_resize_with_bounds(top, w, h, interp)
        metrics = {
            "mode": "identity" if in_bounds.all() else "center_resize",
            "p90_res": 0.0,
            "grad_before": 0.0,
            "grad_after": 0.0,
            "panel_hits": 0,
            "in_bounds_pct": round(float(in_bounds.mean()) * 100.0, 2),
        }
        return aligned, in_bounds, metrics, 0

    t1 = time.perf_counter()
    refine_kwargs: dict[str, Any] = {
        "detector": detector,
        "options": opts,
        "device_override": device_override,
        "allow_cpu_fallback": allow_cpu_fallback,
        "roma_loader": roma_loader,
        "runtime_state": runtime_state,
    }
    aligned, in_bounds, metrics = align_mod.refine(base, top, raw, root, **refine_kwargs)
    roma_ms = round((time.perf_counter() - t1) * 1000)
    return aligned, in_bounds, metrics, roma_ms


def _post_align_top(
    enhance_mod: Any,
    base: np.ndarray,
    top: np.ndarray,
    in_bounds: np.ndarray,
    metrics: dict[str, Any],
    opts: dict[str, Any],
    *,
    steps=None,
) -> tuple[np.ndarray, np.ndarray, str]:
    import cv2

    from ..pipeline.operations import Steps

    steps = steps or Steps()
    top, tone_status = steps.run(
        "align.tone", enhance_mod._apply_top_tone_match, base, top, in_bounds, opts["tone_match"]
    )
    in_bounds, rim_trim_px = steps.run(
        "align.rim",
        enhance_mod._trim_white_scan_rim,
        cv2.cvtColor(base, cv2.COLOR_RGB2GRAY),
        cv2.cvtColor(top, cv2.COLOR_RGB2GRAY),
        in_bounds,
    )
    metrics["rim_trim_px"] = rim_trim_px
    metrics["in_bounds_pct"] = round(float(in_bounds.mean()) * 100.0, 2)
    return top, in_bounds, tone_status


class LayoutInferenceService:
    """In-process apexD1 layout & RoMa service wrapping `manga_remake.layout`."""

    def __init__(
        self,
        models_dir: Path | str | None = None,
        *,
        requested_device: str = "auto",
        allow_cpu_fallback: bool = True,
        detector_factory: Callable[[Path], Any] | None = None,
        roma_loader: Callable[[Path], Any] | None = None,
    ) -> None:
        self._models_dir = resolve_models_dir(models_dir)
        self._requested_device = normalize_requested_device(requested_device)
        self._allow_cpu_fallback = bool(allow_cpu_fallback)
        self._detector_factory = detector_factory
        self._roma_loader = roma_loader
        self._lock = threading.RLock()
        self._apex_detector: Any | None = None
        self._roma: Any | None = None
        from ..layout.runtime import LayoutRuntimeState

        if self._requested_device == "cpu" and detector_factory is None and roma_loader is None:
            from .cpu_policy import configure_torch_cpu

            configure_torch_cpu()
        self._runtime_state = LayoutRuntimeState()
        self.model_load_sec = 0.0
        self.detector_load_count = 0
        self.roma_load_count = 0
        self._actual_device = "cpu"

    @property
    def keep_both_oom_disabled(self) -> bool:
        return self._runtime_state.keep_both_oom_disabled

    @property
    def requested_device(self) -> str:
        return self._requested_device

    @property
    def allow_cpu_fallback(self) -> bool:
        return self._allow_cpu_fallback

    @property
    def actual_device(self) -> str:
        with self._lock:
            if self._apex_detector is not None and hasattr(self._apex_detector, "device"):
                return str(self._apex_detector.device)
            return self._actual_device

    @property
    def models_dir(self) -> Path:
        return self._models_dir

    def _root_for_layout(self) -> Path:
        return self._models_dir.parent if self._models_dir.name == "models" else self._models_dir

    def _resolve_service_device(self, stage: PipelineStage) -> str:
        from ..layout import runtime

        try:
            return str(
                runtime._resolve_device(
                    self._requested_device,
                    allow_cpu_fallback=self._allow_cpu_fallback,
                )
            )
        except RuntimeError as exc:
            raise EngineError(stage, ErrorCode.EXTERNAL_TOOL_FAILED, str(exc)) from exc

    def get_apex_detector(self) -> Any:
        with self._lock:
            if self._apex_detector is not None:
                return self._apex_detector
            load_start = time.perf_counter()
            from ..layout.apex_mask import resolve_apex_weights

            weights = resolve_apex_weights(self._models_dir)
            if self._detector_factory is not None:
                resolved_dev = self._resolve_service_device(PipelineStage.SEGMENT)
                self._apex_detector = self._detector_factory(weights)
                if resolved_dev == "cpu" and getattr(self._apex_detector, "device", "cpu") != "cpu":
                    if hasattr(self._apex_detector, "move_to"):
                        self._apex_detector.move_to("cpu")
                    self._apex_detector.device = "cpu"
            else:
                from ..layout import apex_runtime

                try:
                    self._apex_detector = apex_runtime.ApexDetector(
                        weights,
                        device=self._requested_device,
                        allow_cpu_fallback=self._allow_cpu_fallback,
                    )
                except FileNotFoundError as exc:
                    raise EngineError(
                        PipelineStage.SEGMENT, ErrorCode.MISSING_MODEL, f"缺少 apexD1 权重文件: {weights}"
                    ) from exc
                except (ValueError, RuntimeError) as exc:
                    raise EngineError(
                        PipelineStage.SEGMENT, ErrorCode.EXTERNAL_TOOL_FAILED, str(exc)
                    ) from exc
            self.model_load_sec += time.perf_counter() - load_start
            self.detector_load_count += 1
            self._actual_device = str(getattr(self._apex_detector, "device", "cpu"))
            return self._apex_detector

    def get_roma(self) -> Any:
        with self._lock:
            if self._roma is not None:
                return self._roma
            load_start = time.perf_counter()
            root = self._root_for_layout()
            if self._roma_loader is not None:
                resolved_dev = self._resolve_service_device(PipelineStage.ALIGN)
                self._roma = self._roma_loader(root)
                self._runtime_state.roma_device = resolved_dev
            else:
                from ..layout import runtime

                try:
                    self._roma = runtime.create_roma_instance(
                        root,
                        target_device=self._requested_device,
                        allow_cpu_fallback=self._allow_cpu_fallback,
                    )
                except RuntimeError as exc:
                    raise EngineError(
                        PipelineStage.ALIGN, ErrorCode.EXTERNAL_TOOL_FAILED, str(exc)
                    ) from exc
                param = next(self._roma.parameters(), None) if hasattr(self._roma, "parameters") else None
                self._runtime_state.roma_device = (
                    param.device.type
                    if param is not None
                    else self._resolve_service_device(PipelineStage.ALIGN)
                )
            self.model_load_sec += time.perf_counter() - load_start
            self.roma_load_count += 1
            return self._roma

    def unload(self) -> None:
        with self._lock:
            self._apex_detector = None
            self._roma = None
            self._runtime_state.roma_device = "cpu"

    def release_all(self) -> None:
        with self._lock:
            self.unload()
            from ..layout import runtime

            if hasattr(runtime, "_release_cuda"):
                runtime._release_cuda()

    def predict_roma_correspondence(
        self,
        base_rgb: np.ndarray,
        top_rgb: np.ndarray,
        cancel_token: CancelToken | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run RoMa correspondence and strictly validate `(H, W, 2)` warp & `(H, W)` confidence."""
        if cancel_token is not None:
            cancel_token.check_cancelled(PipelineStage.ALIGN)
        import torch
        from ..layout import align, runtime

        dev = self._resolve_service_device(PipelineStage.ALIGN)
        oom_error = torch.cuda.OutOfMemoryError

        def _run_on(target_dev: str):
            return align._invoke_roma_on_device(
                None,
                base_rgb,
                top_rgb,
                self._root_for_layout(),
                target_dev,
                roma_loader=lambda _root: self.get_roma(),
                runtime_state=self._runtime_state,
            )

        try:
            _, pred = _run_on(dev)
        except oom_error as exc:
            last_exc = exc
            recovered = False
            with self._lock:
                detector = self._apex_detector
                det_on_cuda = detector is not None and (
                    getattr(detector, "_on_device", getattr(detector, "device", "cpu")) == "cuda"
                )
                if det_on_cuda:
                    if hasattr(detector, "move_to"):
                        detector.move_to("cpu")
                    else:
                        detector.device = "cpu"
                    if hasattr(runtime, "_release_cuda"):
                        runtime._release_cuda()
                    self._runtime_state.keep_both_oom_disabled = True
            if det_on_cuda:
                try:
                    _, pred = _run_on(dev)
                    recovered = True
                except oom_error as retry_exc:
                    last_exc = retry_exc
            if not recovered:
                if not self._allow_cpu_fallback or dev == "cpu":
                    raise EngineError(
                        PipelineStage.ALIGN,
                        ErrorCode.EXTERNAL_TOOL_FAILED,
                        f"RoMa CUDA out of memory on {dev}: {last_exc}",
                    ) from last_exc
                emit_inference_log(
                    "warning",
                    "roma_oom_fallback_cpu",
                    requested_device=dev,
                    reason="cuda_oom",
                )
                with self._lock:
                    if self._roma is not None and hasattr(self._roma, "to"):
                        self._roma.to("cpu")
                    self._runtime_state.roma_device = "cpu"
                    if hasattr(runtime, "_release_cuda"):
                        runtime._release_cuda()
                dev = "cpu"
                try:
                    _, pred = _run_on("cpu")
                except oom_error as cpu_exc:
                    raise EngineError(
                        PipelineStage.ALIGN,
                        ErrorCode.EXTERNAL_TOOL_FAILED,
                        f"RoMa out of memory on cpu fallback: {cpu_exc}",
                    ) from cpu_exc

        warp = pred["warp_AB"].float().cpu().numpy().squeeze()
        confidence = pred["overlap_AB"].float().cpu().numpy().squeeze()
        del pred
        _validate_roma_outputs(warp, confidence)
        with self._lock:
            self._actual_device = str(dev)
        if cancel_token is not None:
            cancel_token.check_cancelled(PipelineStage.ALIGN)
        return warp, confidence

    def prepare_components(
        self,
        base,
        top_in,
        raw,
        opts,
        run_roma,
        cancel_token,
        *,
        steps,
        detector=None,
    ):
        """Sample native RGB and align with RoMa before tone and rim correction."""
        from ..layout import align, enhance

        detector = self.get_apex_detector() if detector is None else detector
        h, w = base.shape[:2]
        aligned, in_bounds, metrics, roma_ms = steps.run(
            "align.warp",
            _align_page_top,
            align,
            opts,
            base,
            top_in,
            raw,
            self._root_for_layout(),
            detector,
            run_roma,
            w,
            h,
            device_override=self._requested_device,
            allow_cpu_fallback=self._allow_cpu_fallback,
            roma_loader=lambda _root: self.get_roma(),
            runtime_state=self._runtime_state,
        )
        if cancel_token is not None:
            cancel_token.check_cancelled(PipelineStage.ALIGN)
        aligned, in_bounds, tone_status = _post_align_top(
            enhance, base, aligned, in_bounds, metrics, opts, steps=steps
        )
        return aligned, in_bounds, metrics, roma_ms, tone_status
