"""Shared image preprocessing routines for ONNX inference models."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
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


def _letterbox_one(idx, rgb, out, size, fill, image_cls):
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected RGB HWC image, got shape={rgb.shape}")
    h, w = rgb.shape[:2]
    scale = min(size / max(1, w), size / max(1, h))
    nw = max(1, min(size, int(math.floor(w * scale + 0.5))))
    nh = max(1, min(size, int(math.floor(h * scale + 0.5))))
    resized = np.asarray(
        image_cls.fromarray(rgb).resize((nw, nh), resample=image_cls.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    out[idx] = fill[:, None, None]
    x0 = (size - nw) // 2
    y0 = (size - nh) // 2
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    out[idx, :, y0:y0 + nh, x0:x0 + nw] = np.transpose(norm, (2, 0, 1))


def preprocess_imagenet_letterbox_rgb(
    images: np.ndarray | Sequence[np.ndarray],
    size: int = 224,
    pad_value: int = 0,
) -> np.ndarray:
    """Letterbox RGB images to `(B, 3, size, size)` float32 normalized with ImageNet stats.

    Matches Rust `matcher.rs::preprocess_image_for_matcher`: Lanczos3 resize, half-up rounding,
    centered placement, and ImageNet-normalized black (`pad_value=0`) background fill.
    """
    from PIL import Image

    batch = _as_rgb_batch(images)
    fill = (float(pad_value) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    out = np.empty((len(batch), 3, size, size), dtype=np.float32)
    if len(batch) >= 2:
        workers = min(len(batch), os.cpu_count() or 4, 8)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_letterbox_one, idx, rgb, out, size, fill, Image)
                       for idx, rgb in enumerate(batch)]
            for fut in futures:
                fut.result()
    else:
        _letterbox_one(0, batch[0], out, size, fill, Image)
    return out


def extract_dinov2_cls_embedding(last_hidden_state: np.ndarray) -> np.ndarray:
    """Extract the 0th CLS token (`[:, 0, :]`, 384-dim) from DINOv2 `last_hidden_state`."""
    arr = np.asarray(last_hidden_state, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] < 1 or arr.shape[2] != 384:
        raise ValueError(f"expected DINOv2 last_hidden_state (B, >=1, 384), got shape={arr.shape}")
    return np.ascontiguousarray(arr[:, 0, :], dtype=np.float32)


def l2_normalize_embeddings(vecs: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Validate finiteness and non-zero L2 norm (float64 accumulation), then normalize rows."""
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        if arr.size == 0:
            raise ValueError("embedding vector is empty")
        if not np.isfinite(arr).all():
            raise ValueError("embedding vector contains non-finite values")
        norm = float(np.sqrt(np.sum(arr.astype(np.float64) ** 2, dtype=np.float64)))
        if not math.isfinite(norm) or norm <= eps:
            raise ValueError("embedding vector has zero norm")
        return (arr.astype(np.float64) / norm).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError(f"expected non-empty 1D or 2D embeddings, got shape={arr.shape}")
    out = np.empty_like(arr, dtype=np.float32)
    for i in range(arr.shape[0]):
        row = arr[i]
        if not np.isfinite(row).all():
            raise ValueError(f"embedding row {i} contains non-finite values")
        norm = float(np.sqrt(np.sum(row.astype(np.float64) ** 2, dtype=np.float64)))
        if not math.isfinite(norm) or norm <= eps:
            raise ValueError(f"embedding row {i} has zero norm")
        out[i] = (row.astype(np.float64) / norm).astype(np.float32)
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
    *,
    out: np.ndarray | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Aspect-ratio resize to `target_size` with bottom-right zero padding (aligned with `segment.rs`).

    Returns `(tensor_nchw_f32, meta)` where each meta item is `(orig_h, orig_w, resized_h, resized_w)`.
    """
    from PIL import Image

    batch = _as_rgb_batch(images)
    shape = (len(batch), 3, target_size, target_size)
    if out is None:
        out = np.empty(shape, dtype=np.float32)
    elif out.shape != shape or out.dtype != np.float32 or not out.flags.c_contiguous:
        raise ValueError("Invalid CTD input buffer")
    meta: list[tuple[int, int, int, int]] = []
    for idx, rgb in enumerate(batch):
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"expected RGB HWC image, got shape={rgb.shape}")
        h, w = rgb.shape[:2]
        scale = min(target_size / max(1, w), target_size / max(1, h))
        nw = max(1, min(target_size, math.floor(w * scale + 0.5)))
        nh = max(1, min(target_size, math.floor(h * scale + 0.5)))
        # Most CTD tiles are already target-sized strided views into a larger page.
        out[idx, :, nh:, :] = 0
        out[idx, :, :nh, nw:] = 0
        resized = rgb
        if (nw, nh) != (w, h) or rgb.dtype != np.uint8:
            resized = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR))
        np.divide(resized.transpose(2, 0, 1), np.float32(255), out=out[idx, :, :nh, :nw], dtype=np.float32)
        meta.append((h, w, nh, nw))
    return out, meta
