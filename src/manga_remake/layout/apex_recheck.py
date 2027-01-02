"""Optional local zoom recheck planning and focus-scoped safe gating for apexD1 (5b).

Pure NumPy/OpenCV module (no PyTorch dependency). Combines three prioritized candidate
sources under a hard per-page GPU crop budget (`RecheckPolicy.max_calls`):
  - P1 (`unmatched_box`): active box detected on one image with no overlapping box on the other
  - P2 (`residual`): existing 5b uncovered high-confidence evidence clusters
  - P3 (`sfx_rim`): active small/medium SFX box with uncovered high-contrast perimeter rim
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Callable

import cv2
import numpy as np

from .apex_evidence import ChangeEvidence, rgb_absdiff_max
from .apex_filter import BlurPyramid, TEXT_FILTER_POLICY, filter_unchanged_components
from .apex_recovery import iter_active_boxes, rescue_candidates, select_zoom_windows

CropPredictor = Callable[[np.ndarray], np.ndarray | tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class RecheckPolicy:
    """Explicit trigger, budget, and focus-gating thresholds for optional 5b zoom recheck."""

    max_calls: int = 2
    window_scale: float = 0.34
    window_aspect: float = 1.25
    # P1: one-sided active box
    unmatched_max_area: int = 60_000
    unmatched_iou_max: float = 0.10
    unmatched_diff_min: int = 300
    unmatched_focus_pad: int = 24
    # P2: residual evidence clusters
    residual_side_hits_min: int = 20
    # P3: truncated SFX rim
    sfx_max_area: int = 40_000
    sfx_rim_kernel: int = 25
    sfx_rim_diff_min: int = 600
    sfx_focus_pad: int = 28


DEFAULT_RECHECK_POLICY = RecheckPolicy()


@dataclass(frozen=True)
class ZoomTask:
    """Single prioritized local recheck request on one side (`0=base`, `1=top`)."""

    rx: int
    ry: int
    rw: int
    rh: int
    side: int
    reason: str  # "unmatched_box" | "residual" | "sfx_rim"
    priority: int
    score: int
    focus_box: tuple[int, int, int, int] | None = None


def _window_size(shape: tuple[int, int], policy: RecheckPolicy) -> tuple[int, int]:
    h, w = shape
    width = min(w, max(64, int(min(h, w) * policy.window_scale)))
    height = min(h, max(64, int(width * policy.window_aspect)))
    return width, height


def _centered_window(
    box: tuple[int, int, int, int], shape: tuple[int, int], win_w: int, win_h: int
) -> tuple[int, int, int, int]:
    h, w = shape
    cx = (box[0] + box[2]) * 0.5
    cy = (box[1] + box[3]) * 0.5
    rx = max(0, min(w - win_w, round(cx - win_w * 0.5)))
    ry = max(0, min(h - win_h, round(cy - win_h * 0.5)))
    return rx, ry, win_w, win_h


def _box_iou(a: tuple[int, int, int, int], b: np.ndarray) -> float:
    ix0, iy0 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix1, iy1 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])) - inter
    return inter / max(1.0, ua)


def _contrast_mask(ev: ChangeEvidence, sl: tuple[slice, slice], gray_thresh: int) -> np.ndarray:
    diff = cv2.absdiff(ev.b_gray[sl], ev.p_gray[sl]) > gray_thresh
    if ev.has_color:
        rgb_diff = rgb_absdiff_max(ev.b_rgb[sl], ev.p_rgb[sl])
        diff |= ev.either_chroma[sl] & (rgb_diff >= 55)
    return diff & ev.valid_top[sl]


def _plan_unmatched_tasks(
    ev: ChangeEvidence,
    v_cur: np.ndarray,
    active_sides: tuple[list[tuple[tuple[int, int, int, int], int]], list[tuple[tuple[int, int, int, int], int]]],
    raw_boxes_pair: tuple[np.ndarray, np.ndarray],
    win_size: tuple[int, int],
    policy: RecheckPolicy,
) -> list[ZoomTask]:
    h, w = v_cur.shape
    tasks: list[ZoomTask] = []
    for side in (0, 1):
        other_boxes = raw_boxes_pair[1 - side]
        for box, _kind in active_sides[side]:
            area = (box[2] - box[0]) * (box[3] - box[1])
            if area > policy.unmatched_max_area:
                continue
            if any(_box_iou(box, ob) >= policy.unmatched_iou_max for ob in other_boxes):
                continue
            sl = np.s_[max(0, box[1] - 8):min(h, box[3] + 8), max(0, box[0] - 8):min(w, box[2] + 8)]
            uncov = int(np.count_nonzero(_contrast_mask(ev, sl, 80) & ~v_cur[sl]))
            if uncov < policy.unmatched_diff_min:
                continue
            rx, ry, rw, rh = _centered_window(box, (h, w), *win_size)
            tasks.append(ZoomTask(rx, ry, rw, rh, 1 - side, "unmatched_box", 1, uncov, box))
    return tasks


def _plan_residual_tasks(
    ev: ChangeEvidence,
    v_cur: np.ndarray,
    policy: RecheckPolicy,
) -> list[ZoomTask]:
    tasks: list[ZoomTask] = []
    for rx, ry, rw, rh, hits in select_zoom_windows(ev.b_any & ~v_cur, ev.p_any & ~v_cur):
        for side in (0, 1):
            if hits[side] >= policy.residual_side_hits_min:
                tasks.append(ZoomTask(rx, ry, rw, rh, side, "residual", 2, int(hits[side]), None))
    return tasks


def _plan_sfx_rim_tasks(
    ev: ChangeEvidence,
    v_cur: np.ndarray,
    active_sides: tuple[list[tuple[tuple[int, int, int, int], int]], list[tuple[tuple[int, int, int, int], int]]],
    win_size: tuple[int, int],
    policy: RecheckPolicy,
) -> list[ZoomTask]:
    h, w = v_cur.shape
    ring_k = np.ones((policy.sfx_rim_kernel, policy.sfx_rim_kernel), dtype=np.uint8)
    tasks: list[ZoomTask] = []
    for side in (0, 1):
        for box, kind in active_sides[side]:
            if kind != 1 or (box[2] - box[0]) * (box[3] - box[1]) > policy.sfx_max_area:
                continue
            sl = np.s_[max(0, box[1] - 20):min(h, box[3] + 20), max(0, box[0] - 20):min(w, box[2] + 20)]
            v_sl = v_cur[sl]
            if not np.any(v_sl):
                continue
            ring = (cv2.dilate(v_sl.astype(np.uint8), ring_k) > 0) & ~v_sl
            rim_diff = int(np.count_nonzero(ring & _contrast_mask(ev, sl, 90)))
            if rim_diff < policy.sfx_rim_diff_min:
                continue
            rx, ry, rw, rh = _centered_window(box, (h, w), *win_size)
            tasks.append(ZoomTask(rx, ry, rw, rh, side, "sfx_rim", 3, rim_diff, box))
    return tasks


def plan_zoom_tasks(
    ev: ChangeEvidence,
    u: np.ndarray,
    g: np.ndarray,
    v_cur: np.ndarray,
    box_pairs: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    policy: RecheckPolicy = DEFAULT_RECHECK_POLICY,
) -> list[tuple[ZoomTask, list[ZoomTask]]]:
    """Build prioritized, spatially deduplicated crop groups capped at `policy.max_calls`."""
    shape = v_cur.shape
    win_size = _window_size(shape, policy)
    active_b = iter_active_boxes(shape, box_pairs[0][0], box_pairs[0][1], u, g, max_effect_area=None)
    active_p = iter_active_boxes(shape, box_pairs[1][0], box_pairs[1][1], u, g, max_effect_area=None)
    active_sides = (active_b, active_p)

    candidates = (
        _plan_unmatched_tasks(ev, v_cur, active_sides, (box_pairs[0][0], box_pairs[1][0]), win_size, policy)
        + _plan_residual_tasks(ev, v_cur, policy)
        + _plan_sfx_rim_tasks(ev, v_cur, active_sides, win_size, policy)
    )
    candidates.sort(key=lambda t: (t.priority, -t.score))

    groups: list[tuple[ZoomTask, list[ZoomTask]]] = []
    for task in candidates:
        cx = task.rx + task.rw * 0.5
        cy = task.ry + task.rh * 0.5
        matched = False
        for host, members in groups:
            if host.side != task.side:
                continue
            if host.rx + 10 < cx < host.rx + host.rw - 10 and host.ry + 10 < cy < host.ry + host.rh - 10:
                members.append(task)
                matched = True
                break
        if not matched and len(groups) < policy.max_calls:
            groups.append((task, [task]))
    return groups


def _run_crop_predictor(
    predictor: CropPredictor, crop_rgb: np.ndarray, *, need_extra: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    params = inspect.signature(predictor).parameters
    accepts_need_extra = "need_extra" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    out = predictor(crop_rgb, need_extra=need_extra) if accepts_need_extra else predictor(crop_rgb)
    if isinstance(out, tuple) and len(out) == 2:
        return np.asarray(out[0], dtype=bool), np.asarray(out[1], dtype=bool)
    mask = np.asarray(out, dtype=bool)
    return mask, mask


def _focus_bounds(shape: tuple[int, int], box: tuple[int, int, int, int], pad: int) -> tuple[int, int, int, int]:
    h, w = shape
    return max(0, box[1] - pad), min(h, box[3] + pad), max(0, box[0] - pad), min(w, box[2] + pad)


def _focus_mask(shape: tuple[int, int], box: tuple[int, int, int, int], pad: int) -> np.ndarray:
    y0, y1, x0, x1 = _focus_bounds(shape, box, pad)
    m = np.zeros(shape, dtype=bool)
    m[y0:y1, x0:x1] = True
    return m


def _gate_sfx_rim(
    norm_full: np.ndarray, g: np.ndarray, bounds: tuple[int, int, int, int]
) -> np.ndarray:
    """Accept only high-confidence crop_norm components inside `bounds` that connect to confirmed `g`."""
    y0, y1, x0, x1 = bounds
    sl = np.s_[y0:y1, x0:x1]
    cand = norm_full[sl]
    if not np.any(cand):
        return np.zeros_like(cand)
    n, labels, _, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8))
    if n <= 1:
        return np.zeros_like(cand)
    touch = np.bincount(labels[cand & g[sl]], minlength=n) > 0
    touch[0] = False
    return touch[labels]


def apply_zoom_recheck(
    base_rgb: np.ndarray,
    top_rgb: np.ndarray,
    ev: ChangeEvidence,
    blur: BlurPyramid,
    u: np.ndarray,
    g: np.ndarray,
    v_cur: np.ndarray,
    box_pairs: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    zoom_predictor: CropPredictor,
    policy: RecheckPolicy = DEFAULT_RECHECK_POLICY,
) -> tuple[np.ndarray, dict[str, int]]:
    """Run budgeted local zoom recheck and return safely gated additional mask pixels + telemetry."""
    groups = plan_zoom_tasks(ev, u, g, v_cur, box_pairs, policy)
    if not groups:
        return np.zeros_like(v_cur), {
            "apex_zoom_calls": 0,
            "apex_zoom_px": 0,
            "apex_zoom_unmatched": 0,
            "apex_zoom_rim": 0,
        }

    shape = v_cur.shape
    imgs = (base_rgb, top_rgb)
    residual_loc = np.zeros(shape, dtype=bool)
    added = np.zeros(shape, dtype=bool)
    unmatched_cnt = 0
    rim_cnt = 0

    for host, members in groups:
        crop = imgs[host.side][host.ry:host.ry + host.rh, host.rx:host.rx + host.rw]
        need_extra = any(task.reason != "sfx_rim" for task in members)
        crop_norm, crop_extra = _run_crop_predictor(zoom_predictor, crop, need_extra=need_extra)
        norm_full = np.zeros(shape, dtype=bool)
        norm_full[host.ry:host.ry + host.rh, host.rx:host.rx + host.rw] = crop_norm
        norm_full &= ev.valid_top
        if need_extra:
            extra_full = np.zeros(shape, dtype=bool)
            extra_full[host.ry:host.ry + host.rh, host.rx:host.rx + host.rw] = crop_extra
            extra_full &= ev.valid_top
        else:
            extra_full = None

        for task in members:
            if task.reason == "residual":
                residual_loc |= norm_full | extra_full
            elif task.reason == "unmatched_box" and task.focus_box is not None:
                unmatched_cnt += 1
                focus = _focus_mask(shape, task.focus_box, policy.unmatched_focus_pad)
                local_norm = filter_unchanged_components(norm_full & focus, ev, blur, TEXT_FILTER_POLICY)
                local_extra = rescue_candidates(ev, u, extra_full & focus)
                if np.any(local_extra):
                    local_extra = filter_unchanged_components(local_extra, ev, blur, TEXT_FILTER_POLICY)
                added |= local_norm | local_extra
            elif task.reason == "sfx_rim" and task.focus_box is not None:
                rim_cnt += 1
                bounds = _focus_bounds(shape, task.focus_box, policy.sfx_focus_pad)
                sl = np.s_[bounds[0]:bounds[1], bounds[2]:bounds[3]]
                added[sl] |= _gate_sfx_rim(norm_full, g, bounds)

    if np.any(residual_loc):
        added |= rescue_candidates(ev, v_cur, residual_loc & ev.valid_top)

    stats = {
        "apex_zoom_calls": len(groups),
        "apex_zoom_px": int(np.count_nonzero(added & ~v_cur)),
        "apex_zoom_unmatched": unmatched_cnt,
        "apex_zoom_rim": rim_cnt,
    }
    return added, stats
