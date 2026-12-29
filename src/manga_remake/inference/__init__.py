"""Inference service and model lifecycle management (P2).

Exports are resolved lazily so importing `manga_remake.inference` never pulls in
Qt, PyTorch, ONNX Runtime, or OpenCV.
"""

from __future__ import annotations

from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ModelSpec": (".manifest", "ModelSpec"),
    "ModelVerifyResult": (".manifest", "ModelVerifyResult"),
    "load_models_manifest": (".manifest", "load_models_manifest"),
    "resolve_models_dir": (".manifest", "resolve_models_dir"),
    "verify_model_file": (".manifest", "verify_model_file"),
    "verify_all_models": (".manifest", "verify_all_models"),
    "atomic_install_file": (".downloader", "atomic_install_file"),
    "build_mirror_candidates": (".downloader", "build_mirror_candidates"),
    "check_offline_readiness": (".downloader", "check_offline_readiness"),
    "validate_download_url": (".downloader", "validate_download_url"),
    "validate_model_filename": (".downloader", "validate_model_filename"),
    "emit_inference_log": (".device", "emit_inference_log"),
    "probe_device_capabilities": (".device", "probe_device_capabilities"),
    "probe_opencv_distributions": (".device", "probe_opencv_distributions"),
    "probe_ort_session_providers": (".device", "probe_ort_session_providers"),
    "select_ort_providers": (".device", "select_ort_providers"),
    "ONNX_MODEL_SPECS": (".onnx_service", "ONNX_MODEL_SPECS"),
    "OnnxModelSpec": (".onnx_service", "OnnxModelSpec"),
    "OnnxOutputSpec": (".onnx_service", "OnnxOutputSpec"),
    "OnnxSessionManager": (".onnx_service", "OnnxSessionManager"),
    "LayoutInferenceService": (".layout_service", "LayoutInferenceService"),
    "LayoutPageResult": (".layout_service", "LayoutPageResult"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    from importlib import import_module

    module = import_module(mod_name, __name__)
    return getattr(module, attr_name)

