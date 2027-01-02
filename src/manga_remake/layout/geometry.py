"""Compact lettering regions shared by apexD1 and RoMa. Bounds are half-open (y0, y1, x0, x1)."""

import numpy as np


def _mask_bbox(mask):
    # Reduce each axis instead of materializing two int64 coordinates per ink pixel.
    ys = np.flatnonzero(mask.any(axis=1))
    if not ys.size:
        return None
    xs = np.flatnonzero(mask.any(axis=0))
    return int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1


def _as_roi(item):
    if item is None:
        return None
    if isinstance(item, tuple):
        sub, bbox = item
        if bbox is None or sub is None:
            return None
        return sub, bbox
    if isinstance(item, np.ndarray):
        bbox = _mask_bbox(item)
        if bbox is None:
            return None
        y0, y1, x0, x1 = bbox
        return item[y0:y1, x0:x1], bbox
    return None


def _roi_to_window(sub, bbox, sl):
    wy0, wy1 = sl[0].start, sl[0].stop
    wx0, wx1 = sl[1].start, sl[1].stop
    out = np.zeros((wy1 - wy0, wx1 - wx0), dtype=bool)
    if bbox is None:
        return out
    y0, y1, x0, x1 = bbox
    iy0, iy1 = max(wy0, y0), min(wy1, y1)
    ix0, ix1 = max(wx0, x0), min(wx1, x1)
    if iy0 < iy1 and ix0 < ix1:
        out[iy0 - wy0:iy1 - wy0, ix0 - wx0:ix1 - wx0] = sub[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
    return out


def _bbox_slices(bbox, pad, h, w):
    if bbox is None:
        return None
    y0, y1, x0, x1 = bbox
    return slice(max(0, y0 - pad), min(h, y1 + pad)), slice(max(0, x0 - pad), min(w, x1 + pad))
