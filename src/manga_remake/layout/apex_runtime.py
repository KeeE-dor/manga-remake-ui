"""Integrity-verified apexD1 runtime wrapper compatible with RoMa VRAM handoff."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from .apex_mask import APEX_D1_FILENAME, APEX_D1_SHA256, APEX_D1_SIZE, ApexDetection, resolve_apex_weights
from .apex_model import KoharuLayout
from .protocol import _log
from .runtime import _release_cuda, _resolve_device, verify_file_integrity

__all__ = [
    "APEX_D1_FILENAME",
    "APEX_D1_SIZE",
    "APEX_D1_SHA256",
    "ApexDetector",
    "resolve_apex_weights",
]


class ApexDetector:
    """Koharu Layout 3 (`apexD1`) wrapper supporting GPU/CPU handoff with RoMa."""

    def __init__(self, weights: Path | str, *, device: str | None = None, allow_cpu_fallback: bool = True) -> None:
        t0 = time.perf_counter()
        weight_path = Path(weights)
        verify_file_integrity(weight_path, APEX_D1_SIZE, APEX_D1_SHA256)
        self.allow_cpu_fallback = bool(allow_cpu_fallback)
        self._allow_cpu_fallback = self.allow_cpu_fallback
        self.device = _resolve_device(device, allow_cpu_fallback=self.allow_cpu_fallback)
        self._on_device = self.device
        self.net = KoharuLayout.from_pretrained(weight_path, name="apexD1", device=self.device)
        _log(
            "info",
            "apex_detector_loaded",
            device=self.device,
            elapsed_ms=round((time.perf_counter() - t0) * 1000),
            weights=str(weight_path),
        )

    def move_to(self, target: str) -> None:
        """Move weights between GPU and CPU only when device changes; clear CUDA cache on offload."""
        if self._on_device != target:
            self.net.clear_device_cache()
            self.net.to(target)
            self._on_device = target
            if target == "cpu":
                _release_cuda()

    def _infer_shared_with_fallback(self, rgb: np.ndarray, **kwargs):
        import torch

        self.move_to(self.device)
        try:
            return self.net.infer_shared(rgb, **kwargs)
        except torch.cuda.OutOfMemoryError:
            if not self.allow_cpu_fallback or self._on_device == "cpu":
                raise
            _log(
                "warning",
                "apex_oom_fallback_cpu",
                device=self._on_device,
                reason="cuda_oom",
            )
            self.move_to("cpu")
            self.device = "cpu"
            return self.net.infer_shared(rgb, **kwargs)

    def detect_detail(self, rgb: np.ndarray) -> ApexDetection:
        """Single-pass shared-ink inference returning split text/effect masks, extra mask, and kept boxes."""
        text_mask, effect_mask, extra_mask, kept_boxes, kept_kinds = self._infer_shared_with_fallback(rgb)
        return ApexDetection(
            norm_mask=np.ascontiguousarray(text_mask | effect_mask),
            extra_mask=extra_mask,
            kept_boxes=kept_boxes,
            kept_kinds=kept_kinds,
            text_mask=text_mask,
            effect_mask=effect_mask,
        )

    def predict_crop_detail(
        self, rgb_crop: np.ndarray, *, need_extra: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Shared-ink inference on a local zoom crop returning (norm_mask, extra_mask)."""
        text_mask, effect_mask, extra_mask, _boxes, _kinds = self._infer_shared_with_fallback(
            rgb_crop, need_extra=need_extra
        )
        return np.ascontiguousarray(text_mask | effect_mask), extra_mask
