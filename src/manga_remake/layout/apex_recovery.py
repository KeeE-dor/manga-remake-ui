"""Multi-polarity candidate rescue, active-box completion, and residual zoom windowing."""

from __future__ import annotations

import cv2
import numpy as np

from .apex_evidence import (
    DEFAULT_EVIDENCE_POLICY,
    K3,
    KD,
    ChangeEvidence,
    EvidencePolicy,
)

MAX_EFFECT_BOX_AREA = 40_000
ACTIVE_BOX_PAD_PX = 8


def _select_supported_components(
    labels: np.ndarray,
    n: int,
    cand_fg: np.ndarray,
    base_mask: np.ndarray,
    ev_mask: np.ndarray,
    cand_bin: np.ndarray,
    min_sup: int,
) -> np.ndarray:
    """Select connected components where uncovered foreground is backed by >= `min_sup` evidence pixels."""
    fg_total = np.bincount(labels[cand_fg], minlength=n)
    fg_uncov = np.bincount(labels[cand_fg & ~base_mask], minlength=n)
    support = np.bincount(labels[ev_mask & ~base_mask & cand_bin], minlength=n)
    return (support >= min_sup) & (support >= 0.1 * fg_uncov) & (fg_uncov >= 0.2 * fg_total)


def rescue_candidates(
    ev: ChangeEvidence,
    base_mask: np.ndarray,
    cand_mask: np.ndarray,
    policy: EvidencePolicy = DEFAULT_EVIDENCE_POLICY,
) -> np.ndarray:
    """Accept connected components of `cand_mask` backed by dark, solid light, or color evidence."""
    if not np.any(cand_mask):
        return np.zeros_like(base_mask)
    c_u8 = cand_mask.astype(np.uint8)
    n, labels, _, _ = cv2.connectedComponentsWithStats(c_u8)
    if n <= 1:
        return np.zeros_like(base_mask)

    cand_bin = c_u8 > 0
    ink = np.minimum(ev.b_gray, ev.p_gray)
    take = _select_supported_components(labels, n, (ink < 145) & cand_bin, base_mask, ev.ev_dark, cand_bin, 10)

    wob_fg = (np.maximum(ev.b_gray, ev.p_gray) > policy.light_ink_min) & (ink < 80) & cand_bin
    take |= _select_supported_components(labels, n, wob_fg, base_mask, ev.ev_light, cand_bin, 15)

    if ev.has_color and np.any(ev.ev_color):
        rgb_diff = np.abs(ev.b_rgb.astype(np.int16) - ev.p_rgb.astype(np.int16)).max(axis=2)
        color_fg = ev.either_chroma & (rgb_diff >= policy.color_cand_dist_min) & cand_bin
        take |= _select_supported_components(labels, n, color_fg, base_mask, ev.ev_color, cand_bin, 15)

    take[0] = False
    return take[labels]


def iter_active_boxes(
    shape: tuple[int, int],
    boxes: np.ndarray,
    kinds: np.ndarray,
    u_base: np.ndarray,
    g_base: np.ndarray,
    *,
    max_effect_area: int | None = MAX_EFFECT_BOX_AREA,
) -> list[tuple[tuple[int, int, int, int], int]]:
    """Return clipped active (changed) boxes `(x0, y0, x1, y1)` and their `kind`."""
    h, w = shape
    active: list[tuple[tuple[int, int, int, int], int]] = []
    for box, kd in zip(boxes, kinds):
        x0, y0, x1, y1 = (int(round(float(v))) for v in box)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        bw, bh = x1 - x0, y1 - y0
        if bw <= 0 or bh <= 0:
            continue
        kind = int(kd)
        if max_effect_area is not None and kind == 1 and bw * bh > max_effect_area:
            continue
        sl = np.s_[y0:y1, x0:x1]
        u_in = int(np.count_nonzero(u_base[sl]))
        if u_in >= 20 and int(np.count_nonzero(g_base[sl])) < 0.3 * u_in:
            continue
        active.append(((x0, y0, x1, y1), kind))
    return active


def build_active_box_mask(
    shape: tuple[int, int],
    box_pairs: tuple[tuple[np.ndarray, np.ndarray], ...],
    u_base: np.ndarray,
    g_base: np.ndarray,
    *,
    pad: int = ACTIVE_BOX_PAD_PX,
    max_effect_area: int = MAX_EFFECT_BOX_AREA,
) -> np.ndarray:
    """Build padded mask of active (changed) kept boxes, excluding unchanged or giant SFX boxes."""
    h, w = shape
    bmask = np.zeros((h, w), dtype=bool)
    for boxes, kinds in box_pairs:
        for (x0, y0, x1, y1), _ in iter_active_boxes(
            shape, boxes, kinds, u_base, g_base, max_effect_area=max_effect_area
        ):
            bmask[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)] = True
    return bmask


def _grow_box_strokes(
    cand: np.ndarray,
    ev_new: np.ndarray,
    box_mask: np.ndarray,
    exclude: np.ndarray,
    min_sup: int,
) -> np.ndarray:
    if int(np.count_nonzero(ev_new)) < min_sup:
        return np.zeros_like(box_mask)
    n, labels, _, _ = cv2.connectedComponentsWithStats(cv2.dilate(cand.astype(np.uint8), K3))
    if n <= 1:
        return np.zeros_like(box_mask)
    take = np.bincount(labels[ev_new], minlength=n) >= min_sup
    take[0] = False
    sel = take[labels] & cand
    if not np.any(sel):
        return np.zeros_like(box_mask)
    return cv2.dilate(sel.astype(np.uint8), KD).astype(bool) & box_mask & ~exclude


def complete_active_boxes(
    ev: ChangeEvidence,
    v_cur: np.ndarray,
    box_mask: np.ndarray,
    policy: EvidencePolicy = DEFAULT_EVIDENCE_POLICY,
) -> np.ndarray:
    """Recover missed changed dark, solid light, and colored strokes inside active kept boxes."""
    out = np.zeros_like(v_cur)
    if not np.any(box_mask):
        return out

    unchanged_dark = (ev.b_gray < 145) & (ev.p_gray < 145)
    unchanged_light = (ev.b_gray > 175) & (ev.p_gray > 175)
    for ink_img, other_img, ev_map in ((ev.b_gray, ev.p_gray, ev.e1_box), (ev.p_gray, ev.b_gray, ev.e2_box)):
        cand = (ink_img < 145) & (other_img > 175) & box_mask
        out |= _grow_box_strokes(cand, ev_map & box_mask & ~v_cur, box_mask, unchanged_dark, 10)

    for light_img, other_img, ev_map in ((ev.b_gray, ev.p_gray, ev.l1_box), (ev.p_gray, ev.b_gray, ev.l2_box)):
        cand = (light_img > policy.light_ink_min) & (other_img < 80) & box_mask
        out |= _grow_box_strokes(cand, ev_map & box_mask & ~v_cur, box_mask, unchanged_dark | unchanged_light, 12)

    if ev.has_color and (np.any(ev.c1_box) or np.any(ev.c2_box)):
        rgb_diff = np.abs(ev.b_rgb.astype(np.int16) - ev.p_rgb.astype(np.int16)).max(axis=2)
        unchanged_rgb = rgb_diff < policy.color_unchanged_max
        cand_c = ev.either_chroma & (rgb_diff >= policy.color_cand_dist_min) & box_mask
        for ev_map in (ev.c1_box, ev.c2_box):
            out |= _grow_box_strokes(cand_c, ev_map & box_mask & ~v_cur, box_mask, unchanged_rgb, 12)

    return out


def select_zoom_windows(e1: np.ndarray, e2: np.ndarray) -> list[tuple[int, int, int, int, list[int]]]:
    """Select up to 2 residual-evidence windows for optional local zoom recheck (5b)."""
    h, w = e1.shape
    width = min(w, max(64, int(min(h, w) * 0.34)))
    height = min(h, max(64, int(width * 1.25)))
    rad = max(5, round(width * 0.025))
    ev = e1 | e2
    if not np.any(ev):
        return []
    dil = cv2.dilate(ev.astype(np.uint8), np.ones((rad * 2 + 1, rad * 2 + 1), dtype=np.uint8))
    n, labels, _, centers = cv2.connectedComponentsWithStats(dil)
    counts = np.bincount(labels[ev], minlength=n)
    found: list[tuple[int, int, int, int, list[int]]] = []
    for j in np.argsort(-counts):
        if j == 0 or counts[j] < 40 or len(found) >= 2:
            break
        cx, cy = centers[j]
        if any(x + 10 < cx < x + rw - 10 and y + 10 < cy < y + rh - 10 for x, y, rw, rh, _ in found):
            continue
        x = max(0, min(w - width, round(cx - width / 2)))
        y = max(0, min(h - height, round(cy - height / 2)))
        hits = [int(np.count_nonzero(q[y:y + height, x:x + width])) for q in (e1, e2)]
        found.append((x, y, width, height, hits))
    return found
