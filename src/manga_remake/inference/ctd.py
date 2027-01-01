"""Shared global and feathered local CTD probabilities in the input image coordinates."""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from .preprocess import preprocess_ctd_1024_rgb


def _predict(session, img_rgb, scratch=None):
    args = {} if scratch is None else {"out": scratch}
    buf, ((h, w, rh, rw),) = preprocess_ctd_1024_rgb(img_rgb, **args)
    seg = session.run(["seg"], {session.get_inputs()[0].name: buf})[0]
    if seg.shape != (1, 1, 1024, 1024) or not np.isfinite(seg).all():
        raise ValueError(f"Invalid CTD probability map: {seg.shape}")
    prob = np.clip(seg[0, 0, :rh, :rw], 0.0, 1.0)
    mask = np.floor(prob * 255.0 + 0.5).astype(np.uint8)
    if (rh, rw) == (h, w):
        return mask
    return np.asarray(Image.fromarray(mask).resize((w, h), Image.Resampling.BILINEAR))


def _windows(size, tile, overlap):
    edge = size - tile
    for start in [*range(0, edge, tile - overlap), edge]:
        weight = np.ones(tile, np.float32)
        if overlap:
            ramp = np.arange(1, overlap + 1, dtype=np.float32) / overlap
            if start:
                weight[:overlap] = ramp
            if start < edge:
                weight[-overlap:] = ramp[::-1]
        yield slice(start, start + tile), weight


def _tiled(session, img_rgb, tile_size, tile_overlap):
    h, w = img_rgb.shape[:2]
    tw, th = min(max(64, tile_size), w), min(max(64, tile_size), h)
    overlap = min(tile_overlap, tw // 2, th // 2)
    sums = np.zeros((h, w), np.float32)
    weights = np.zeros_like(sums)
    # session.run is synchronous. Keep the buffer private to this page, never to the session.
    scratch = np.empty((1, 3, 1024, 1024), np.float32) if tw < w or th < h else None
    for y, wy in _windows(h, th, overlap):
        for x, wx in _windows(w, tw, overlap):
            pred = _predict(session, img_rgb[y, x], scratch)
            weight = np.maximum(wy[:, None] * wx, 1e-3)
            sums[y, x] += pred * weight
            weights[y, x] += weight
    return np.floor(sums / weights + 0.5).astype(np.uint8)


def predict_prob_map(
    session: Any,
    img_rgb: np.ndarray,
    *,
    small_text_enhancement: bool = True,
    tiled_inference: bool = True,
    tile_size: int = 1024,
    tile_overlap: int = 192,
) -> np.ndarray:
    """Run full-page CTD, optionally supplementing it with local text detections."""
    if img_rgb.dtype != np.uint8 or img_rgb.ndim != 3 or img_rgb.shape[2] != 3 or not img_rgb.size:
        raise ValueError("CTD requires non-empty uint8 RGB")
    if not small_text_enhancement:
        return _predict(session, img_rgb)
    h, w = img_rgb.shape[:2]
    if max(h, w) > 1024:
        global_map = _predict(session, img_rgb)
        local_map = _tiled(session, img_rgb, tile_size=1024, tile_overlap=192)
        return np.maximum(global_map, local_map)
    if tiled_inference:
        return _tiled(session, img_rgb, tile_size=tile_size, tile_overlap=tile_overlap)
    return _predict(session, img_rgb)
