"""Device selection, ORT provider validation, OpenCV inventory, and stderr JSON logging."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
import platform
import sys
from typing import Any, Sequence

from ..domain.errors import EngineError, ErrorCode, PipelineStage
from .manifest import resolve_models_dir

VALID_REQUESTED_DEVICES = ("auto", "cuda", "mps", "cpu")


def emit_inference_log(level: str, event: str, **fields: Any) -> None:
    """Emit structured JSON log line strictly to `sys.stderr` (never `sys.stdout`)."""
    payload: dict[str, Any] = {"level": str(level).lower(), "event": str(event)}
    for key, value in fields.items():
        if value is not None:
            payload[key] = value
    sys.stderr.write(
        "@INFER_LOG " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    )
    sys.stderr.flush()


def normalize_requested_device(requested_device: str | None) -> str:
    """Normalize requested device label to `auto | cuda | mps | cpu`."""
    dev = (requested_device or "auto").strip().lower()
    if dev not in VALID_REQUESTED_DEVICES:
        raise ValueError(f"unsupported requested_device={requested_device!r}")
    return dev


def select_ort_providers(
    requested_device: str,
    available_providers: Sequence[str],
) -> tuple[list[str], str, list[str]]:
    """Select ordered ORT execution providers and return `(providers, expected_device, warnings)`."""
    req = normalize_requested_device(requested_device)
    avail = list(available_providers)
    warnings: list[str] = []
    if req == "cpu":
        return ["CPUExecutionProvider"], "cpu", warnings
    if req == "cuda":
        if "CUDAExecutionProvider" in avail:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda", warnings
        warnings.append("cuda_provider_unavailable_fallback_cpu")
        return ["CPUExecutionProvider"], "cpu", warnings
    if req == "mps":
        if "CoreMLExecutionProvider" in avail:
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"], "mps", warnings
        warnings.append("coreml_provider_unavailable_fallback_cpu")
        return ["CPUExecutionProvider"], "cpu", warnings
    # auto: prefer CUDA -> CPU (do NOT blindly treat TensorrtExecutionProvider as usable)
    ordered: list[str] = []
    if "CUDAExecutionProvider" in avail:
        ordered.append("CUDAExecutionProvider")
    if "CoreMLExecutionProvider" in avail and not ordered:
        ordered.append("CoreMLExecutionProvider")
    ordered.append("CPUExecutionProvider")
    expected = "cuda" if "CUDAExecutionProvider" in ordered else (
        "mps" if "CoreMLExecutionProvider" in ordered else "cpu"
    )
    if "TensorrtExecutionProvider" in avail:
        warnings.append("tensorrt_skipped_unverified_runtime_dll")
    return ordered, expected, warnings


def probe_ort_session_providers(
    probe_model_path: Path | None,
    requested_device: str = "auto",
) -> dict[str, Any]:
    """Verify actual ORT session initialization instead of trusting `get_available_providers()`."""
    import onnxruntime as ort

    available = list(ort.get_available_providers())
    selected, expected_device, warnings = select_ort_providers(requested_device, available)
    info: dict[str, Any] = {
        "ort_version": str(ort.__version__),
        "requested_device": normalize_requested_device(requested_device),
        "available_providers": available,
        "selected_providers": selected,
        "expected_device": expected_device,
        "actual_device": "cpu",
        "session_init_checked": False,
        "active_providers": [],
        "warnings": list(warnings),
        "tensorrt_probe_error": None,
    }
    if probe_model_path is None or not Path(probe_model_path).is_file():
        info["warnings"].append("probe_model_missing")
        return info
    model_str = str(probe_model_path)
    if "TensorrtExecutionProvider" in available:
        try:
            sess_trt = ort.InferenceSession(model_str, providers=["TensorrtExecutionProvider"])
            trt_active = list(sess_trt.get_providers())
            if "TensorrtExecutionProvider" not in trt_active:
                info["tensorrt_probe_error"] = "TensorrtExecutionProvider silently dropped"
        except Exception as exc:
            info["tensorrt_probe_error"] = str(exc)[:240]
            info["warnings"].append("tensorrt_session_init_failed")
            emit_inference_log("warn", "ort_tensorrt_unavailable", reason=str(exc)[:200])
    try:
        sess = ort.InferenceSession(model_str, providers=selected)
        active = list(sess.get_providers())
        info["session_init_checked"] = True
        info["active_providers"] = active
        if "CUDAExecutionProvider" in active:
            info["actual_device"] = "cuda"
        elif "CoreMLExecutionProvider" in active:
            info["actual_device"] = "mps"
        else:
            info["actual_device"] = "cpu"
            if expected_device != "cpu":
                info["warnings"].append("gpu_provider_fallback_cpu")
                emit_inference_log(
                    "warn",
                    "ort_provider_fallback_cpu",
                    requested=expected_device,
                    active=active,
                )
    except Exception as exc:
        info["warnings"].append("ort_selected_init_failed_fallback_cpu")
        emit_inference_log("warn", "ort_provider_fallback_cpu", reason=str(exc)[:200])
        sess_cpu = ort.InferenceSession(model_str, providers=["CPUExecutionProvider"])
        info["session_init_checked"] = True
        info["active_providers"] = list(sess_cpu.get_providers())
        info["actual_device"] = "cpu"
    return info


def probe_opencv_distributions() -> list[dict[str, str]]:
    """Read-only inventory of all installed `opencv*` distributions (never uninstalls)."""
    found: list[dict[str, str]] = []
    for dist in importlib.metadata.distributions():
        name = (dist.metadata.get("Name") or "").strip()
        if name.lower().startswith("opencv"):
            found.append({"name": name, "version": str(dist.version)})
    found.sort(key=lambda item: (item["name"].lower(), item["version"]))
    return found


def probe_device_capabilities(models_dir: Path | str | None = None) -> dict[str, Any]:
    """Return local device capability report with non-local platforms marked `unverified`."""
    target_models_dir = resolve_models_dir(models_dir)
    probe_model = target_models_dir / "xfeat_backbone.onnx"
    torch_info: dict[str, Any] = {"available": False}
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        mps_ok = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        torch_info = {
            "available": True,
            "version": str(torch.__version__),
            "cuda_available": cuda_ok,
            "mps_available": mps_ok,
            "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else None,
        }
    except ImportError:
        pass
    ort_info = probe_ort_session_providers(probe_model if probe_model.is_file() else None)
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "opencv_distributions": probe_opencv_distributions(),
        "torch": torch_info,
        "onnxruntime": ort_info,
        "platforms": {
            "windows_cuda": {"status": "verified" if torch_info.get("cuda_available") else "unavailable"},
            "windows_directml": {"status": "unverified"},
            "macos_mps": {"status": "unverified"},
            "macos_coreml": {"status": "unverified"},
            "linux_cuda": {"status": "unverified"},
            "linux_cpu": {"status": "unverified"},
        },
    }


def check_provider_policy(service: Any, config: Any, stage: PipelineStage) -> None:
    """Do not let a permissive GPU service silently degrade during a strict run."""
    if config.resource.allow_cpu_fallback or service is None:
        return
    if service.requested_device != "cpu" and service.allow_cpu_fallback:
        raise EngineError(stage, ErrorCode.INVALID_CONFIG,
                          "Strict device policy requires a service constructed with allow_cpu_fallback=False")


def provider_key(service: Any) -> str:
    """Include the bound provider policy in the identity of cached inference."""
    return f"{getattr(service, 'requested_device', 'none')}:{getattr(service, 'allow_cpu_fallback', None)}"


def inference_failure(stage: PipelineStage, message: str, exc: Exception) -> EngineError:
    return EngineError(stage, ErrorCode.EXTERNAL_TOOL_FAILED, message,
                       source_chain=(f"{type(exc).__name__}: {exc}",))
