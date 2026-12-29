"""Shared image preprocessing routines for ONNX inference models."""

from __future__ import annotations

from typing import Sequence

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _as_rgb_batch(images: np.ndarray | Sequence[np.ndarray]) -> list[np.ndarray]:
    if isinstance(images, np.ndarray):
        if images.ndim == 3:
            return [images]
        if images.ndim == 4:
            return [images[i] for i in range(images.shape[0])]
        raise ValueError(f"expected RGB HWC or NHWC array, got shape={images.shape}")
    items = list(images)
    if not items:
        raise ValueError("images batch must be non-empty")
    return items


def preprocess_imagenet_letterbox_rgb(
    images: np.ndarray | Sequence[np.ndarray],
    size: int = 224,
    pad_value: int = 255,
) -> np.ndarray:
    """Letterbox RGB images to `(B, 3, size, size)` float32 normalized with ImageNet stats."""
    import cv2

    batch = _as_rgb_batch(images)
    out = np.empty((len(batch), 3, size, size), dtype=np.float32)
    for idx, rgb in enumerate(batch):
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"expected RGB HWC image, got shape={rgb.shape}")
        h, w = rgb.shape[:2]
        scale = size / max(1, max(h, w))
        nw = max(1, min(size, int(round(w * scale))))
        nh = max(1, min(size, int(round(h * scale))))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
        canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
        x0 = (size - nw) // 2
        y0 = (size - nh) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = resized
        norm = (canvas.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        out[idx] = np.transpose(norm, (2, 0, 1))
    return out


def preprocess_xfeat_rgb(images: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
    """Convert RGB images of matching H/W to `(B, 3, H, W)` float32 scaled to `[0, 1]`."""
    batch = _as_rgb_batch(images)
    ref_hw = batch[0].shape[:2]
    out = np.empty((len(batch), 3, ref_hw[0], ref_hw[1]), dtype=np.float32)
    for idx, rgb in enumerate(batch):
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"expected RGB HWC image, got shape={rgb.shape}")
        if rgb.shape[:2] != ref_hw:
            raise ValueError(f"xfeat batch shapes must match: {rgb.shape[:2]} != {ref_hw}")
        out[idx] = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
    return out


def preprocess_ctd_1024_rgb(
    images: np.ndarray | Sequence[np.ndarray],
    target_size: int = 1024,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Aspect-ratio resize to `target_size` with bottom-right zero padding (aligned with `segment.rs`).

    Returns `(tensor_nchw_f32, meta)` where each meta item is `(orig_h, orig_w, resized_h, resized_w)`.
    """
    import cv2

    batch = _as_rgb_batch(images)
    out = np.zeros((len(batch), 3, target_size, target_size), dtype=np.float32)
    meta: list[tuple[int, int, int, int]] = []
    for idx, rgb in enumerate(batch):
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"expected RGB HWC image, got shape={rgb.shape}")
        h, w = rgb.shape[:2]
        scale = min(target_size / max(1, w), target_size / max(1, h))
        nw = max(1, min(target_size, int(round(w * scale))))
        nh = max(1, min(target_size, int(round(h * scale))))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, (nw, nh), interpolation=interp)
        out[idx, :, :nh, :nw] = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
        meta.append((h, w, nh, nw))
    return out, meta
