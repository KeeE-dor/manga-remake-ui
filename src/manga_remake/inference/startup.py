"""Probe real GPU operations before choosing the portable session backend."""
import os

from .device import emit_inference_log


def probe_acceleration(models):
    if os.getenv("MANGA_LAYOUT_FORCE_CPU") == "1":
        return "已指定 CPU 模式"
    try:
        import torch
        if torch.version.cuda is None:
            return "CPU 版"
        if not torch.cuda.is_available():
            return "未检测到可用的 NVIDIA GPU 或兼容驱动"
        torch.ones(1, device="cuda").sum().item()
        import numpy as np
        import onnxruntime as ort
        provider = "CUDAExecutionProvider"
        if provider not in ort.get_available_providers():
            return "ONNX Runtime 缺少 CUDA 支持"
        session = ort.InferenceSession(str(models / "matcher_resnet50.onnx"),
                                       providers=[provider, "CPUExecutionProvider"])
        if provider not in session.get_providers():
            return "ONNX CUDA 初始化失败"
        session.disable_fallback()
        session.run(None, {session.get_inputs()[0].name: np.zeros((1, 3, 224, 224), np.float32)})
        return ""
    except Exception as exc:
        emit_inference_log("warning", "gpu_probe_failed", reason=type(exc).__name__, detail=str(exc))
        return f"GPU 运行检查失败（{type(exc).__name__}）"

