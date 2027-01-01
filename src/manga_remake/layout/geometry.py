"""紧凑 ROI 掩膜几何原语与检测掩膜上采样/去重工具。

位于 `scripts/layout` 基础层（仅依赖 `protocol`），被 `runtime`、`align`、`mask` 复用。
整条流水线统一采用 `(sub_mask, bbox)`（`bbox=(y0, y1, x0, x1)` 左闭右开）紧凑表达，
避免为每页数十个气泡/文字/分格各自分配整页大小的 bool 数组，显著降低内存占用与遍历耗时。
"""

import cv2
import numpy as np

from .protocol import BUBBLE, PANEL


def grow(m, n):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))
    src = m.astype(np.uint8, copy=False)
    if n < 24:
        return cv2.dilate(src, k) > 0

    # OpenCV's ellipse has symmetric, nested row spans. Each new width starts
    # a centered rectangle ending at the reflected row. Dilation distributes
    # over this union, and OpenCV has a separable path for filled rectangles.
    widths = k[:n + 1].sum(axis=1, dtype=np.int32)
    out = np.zeros_like(src, order="C")
    for row, width in enumerate(widths):
        if row and width == widths[row - 1]:
            continue
        rect = np.ones((2 * (n - row) + 1, width), np.uint8)
        cv2.bitwise_or(out, cv2.dilate(src, rect), dst=out)
    return out > 0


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


def _roi_overlap_count(sub1, b1, sub2, b2):
    if b1 is None or b2 is None:
        return 0
    y0 = max(b1[0], b2[0])
    y1 = min(b1[1], b2[1])
    x0 = max(b1[2], b2[2])
    x1 = min(b1[3], b2[3])
    if y0 >= y1 or x0 >= x1:
        return 0
    s1 = sub1[y0 - b1[0]:y1 - b1[0], x0 - b1[2]:x1 - b1[2]]
    s2 = sub2[y0 - b2[0]:y1 - b2[0], x0 - b2[2]:x1 - b2[2]]
    return int(np.count_nonzero(s1 & s2))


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


def _write_roi_or(canvas, sub, bbox):
    if bbox is not None:
        y0, y1, x0, x1 = bbox
        canvas[y0:y1, x0:x1] |= sub


def _bbox_slices(bbox, pad, h, w):
    if bbox is None:
        return None
    y0, y1, x0, x1 = bbox
    return slice(max(0, y0 - pad), min(h, y1 + pad)), slice(max(0, x0 - pad), min(w, x1 + pad))


def _fill_holes_sub(sub_mask):
    u8 = sub_mask.astype(np.uint8)
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return sub_mask.copy()
    solid = np.zeros_like(u8)
    cv2.drawContours(solid, contours, -1, 1, thickness=cv2.FILLED)
    return solid > 0


def _fill_holes(mask):
    h, w = mask.shape[:2]
    sl = _bbox_slices(_mask_bbox(mask), 1, h, w)
    if sl is None:
        return mask.copy()
    sub = mask[sl].astype(np.uint8)
    contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask.copy()
    solid = np.zeros_like(sub)
    cv2.drawContours(solid, contours, -1, 1, thickness=cv2.FILLED)
    out = mask.copy()
    out[sl] = solid > 0
    return out


def _upsample_mask_roi(m, h, w, occupied=1.0):
    """按预测掩膜非零 bbox 做局部仿射上采样，仅映射原图可见区域并返回紧凑 `(sub, bbox)`。"""
    mb = _mask_bbox(m > 0)
    if mb is None:
        return None
    my0, my1, mx0, mx1 = mb
    mh, mw = m.shape[:2]
    factor = mh * occupied / max(h, w)
    half = (factor - 1.0) / 2.0
    x0 = 0 if mx0 == 0 else max(0, int(np.floor((mx0 - 1.0 - half) / factor)) - 2)
    x1 = w if mx1 >= mw else min(w, int(np.ceil((mx1 - half) / factor)) + 2)
    y0 = 0 if my0 == 0 else max(0, int(np.floor((my0 - 1.0 - half) / factor)) - 2)
    y1 = h if my1 >= mh else min(h, int(np.ceil((my1 - half) / factor)) + 2)
    if x1 <= x0 or y1 <= y0:
        return None
    M_roi = np.float32([
        [factor, 0.0, x0 * factor + half],
        [0.0, factor, y0 * factor + half],
    ])
    warped = cv2.warpAffine(
        m,
        M_roi,
        (x1 - x0, y1 - y0),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    sub = warped > 0
    sb = _mask_bbox(sub)
    if sb is None:
        return None
    sy0, sy1, sx0, sx1 = sb
    return np.ascontiguousarray(sub[sy0:sy1, sx0:sx1]), (y0 + sy0, y0 + sy1, x0 + sx0, x0 + sx1)


def _is_duplicate_roi(sub, bbox, area, existing, areas):
    """按 ROI 交集面积判断 IoU > 0.72，抑制同类别重复检测（高置信度优先保留）。"""
    for (old_sub, old_bbox), old_area in zip(existing, areas):
        inter = _roi_overlap_count(sub, bbox, old_sub, old_bbox)
        if inter > 0 and inter > 0.72 * (area + old_area - inter):
            return True
    return False


def _postprocess_kept_masks(kept_masks, h, w, occupied=1.0):
    """将检测掩膜上采样并按 4 类（TEXT/EFFECT/BUBBLE/PANEL）分组；仅气泡与分格做重叠去重。"""
    groups = [[] for _ in range(4)]
    group_areas = [[] for _ in range(4)]
    for k, m in kept_masks:
        # Remap only the visible part of a top-left letterboxed page via exact ROI warp.
        roi = _upsample_mask_roi(m, h, w, occupied)
        if roi is None:
            continue
        sub, bbox = roi
        area = int(np.count_nonzero(sub))
        # Text and effect fragments are combined by pixel union downstream.
        if k in (BUBBLE, PANEL) and _is_duplicate_roi(sub, bbox, area, groups[k], group_areas[k]):
            continue
        groups[k].append((sub, bbox))
        group_areas[k].append(area)
    return groups


def select_connected(mask, seed, connectivity=8):
    """从 `mask` 中仅保留与 `seed` 相交（至少 1 像素）的连通域。"""
    if not (mask.any() and seed.any()):
        return np.zeros_like(mask, dtype=bool)
    n_lbl, lbl = cv2.connectedComponents(mask.astype(np.uint8), connectivity=connectivity)
    hit = np.zeros(n_lbl, dtype=bool)
    # Repeated labels all write True. No sort or change to global connectivity.
    hit[lbl[mask & seed]] = True
    hit[0] = False
    return hit[lbl]


def roi_sub(arr, bbox):
    y0, y1, x0, x1 = bbox
    return arr if arr.shape == (y1 - y0, x1 - x0) else arr[y0:y1, x0:x1]


def roi_in_window(item, bbox, sl):
    if isinstance(item, tuple):
        return _roi_to_window(item[0], item[1], sl)
    return _roi_to_window(roi_sub(item, bbox), bbox, sl) if bbox is not None else item[sl]
