"""Single-model apexD1 dual-image change detection and mask composition (5a / 5b).

Pure NumPy/OpenCV implementation — no PyTorch import so domain/UI import isolation holds.
Implements the verified 5a (Shared-Ink Low+Obj + ActiveBox directional completion)
and optional 5b (+ residual-gated local zoom recheck) mask schemes.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .geometry import _mask_bbox
from .mask import _detect_oob_border, adjust_mask_pixels

APEX_D1_FILENAME = "apexD1.safetensors"
APEX_D1_SIZE = 1190095298
APEX_D1_SHA256 = "540bcacd2f185a5427b02cb59c2652b2922eb27a81e6a45f5bc992c9070e54a6"


def resolve_apex_weights(models_dir: Path | str | None = None) -> Path:
    """Resolve apexD1 weight path without importing torch: `MANGA_APEX_D1_WEIGHTS` -> `<models_dir>/apexD1.safetensors`."""
    env_val = os.environ.get("MANGA_APEX_D1_WEIGHTS", "").strip()
    if env_val:
        return Path(env_val).expanduser()
    if models_dir is not None:
        return Path(models_dir) / APEX_D1_FILENAME
    env_dir = os.environ.get("MANGA_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser() / APEX_D1_FILENAME
    return Path("models") / APEX_D1_FILENAME


# Active-box area cap for sound effects (kind == 1) to prevent giant SFX boxes
# from pulling in non-text background artwork changes.
MAX_EFFECT_BOX_AREA = 40_000


@dataclass(frozen=True)
class ApexDetection:
    """Per-image apexD1 outputs needed by alignment (RoMa) and dual-image mask composition."""

    norm_mask: np.ndarray  # bool [H, W]
    extra_mask: np.ndarray  # bool [H, W] (low-conf s>=0.10 k<2 | obj s>=0.40 k==2)
    kept_boxes: np.ndarray  # float32 [N, 4] x0, y0, x1, y1 in original image pixels
    kept_kinds: np.ndarray  # int64 [N] (0=text, 1=effect)

    @property
    def obj_count(self) -> int:
        return int(len(self.kept_boxes))

    def to_roma_groups(self) -> list[list[tuple[np.ndarray, tuple[int, int, int, int]]]]:
        """Convert detected lettering mask into 4-class ROI list so RoMa excludes text."""
        bbox = _mask_bbox(self.norm_mask)
        if bbox is None:
            return [[], [], [], []]
        y0, y1, x0, x1 = bbox
        sub = np.ascontiguousarray(self.norm_mask[y0:y1, x0:x1])
        return [[(sub, (y0, y1, x0, x1))], [], [], []]


def _evidence(ink: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Reliable newly added or erased dark strokes supported by local neighborhood density."""
    k9_ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    strong = (ink < 135) & (cv2.erode(other, k9_ell) > 195)
    return strong & (cv2.boxFilter(strong.astype(np.uint8), -1, (9, 9), normalize=False) >= 10)


def _rescue(ink: np.ndarray, base_mask: np.ndarray, cand_mask: np.ndarray, ev: np.ndarray) -> np.ndarray:
    """Accept connected components of `cand_mask` backed by uncovered dark change evidence."""
    if not np.any(cand_mask):
        return np.zeros_like(base_mask)
    c = cand_mask.astype(np.uint8)
    n, labels, _, _ = cv2.connectedComponentsWithStats(c)
    if n <= 1:
        return np.zeros_like(base_mask)
    dark = (ink < 145) & (c > 0)
    d = np.bincount(labels[dark], minlength=n)
    m = np.bincount(labels[dark & ~base_mask], minlength=n)
    support = np.bincount(labels[ev & ~base_mask & (c > 0)], minlength=n)
    take = (support >= 10) & (support >= 0.1 * m) & (m >= 0.2 * d)
    take[0] = False
    return take[labels]


def _unchanged(
    b_blur: np.ndarray,
    p_blur: np.ndarray,
    sub_mask: np.ndarray,
    rect: tuple[int, int, int, int],
    radius: int,
) -> bool:
    """Check whether a connected component remained unchanged between base and aligned top."""
    x, y, w, h = rect
    x0, y0 = max(0, x - 2), max(0, y - 2)
    x1, y1 = min(b_blur.shape[1], x + w + 2), min(b_blur.shape[0], y + h + 2)
    xx, yy = max(0, x0 - radius), max(0, y0 - radius)
    search = p_blur[yy:min(p_blur.shape[0], y1 + radius), xx:min(p_blur.shape[1], x1 + radius)]
    tpl = b_blur[y0:y1, x0:x1]
    if search.shape[0] < tpl.shape[0] or search.shape[1] < tpl.shape[1]:
        return False
    scores = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
    if score < 0.75:
        return False
    dx += xx - x0
    dy += yy - y0
    if y + dy < 0 or x + dx < 0 or y + h + dy > p_blur.shape[0] or x + w + dx > p_blur.shape[1]:
        return False
    a = b_blur[y:y + h, x:x + w][sub_mask].astype(np.float32)
    c = p_blur[y + dy:y + h + dy, x + dx:x + w + dx][sub_mask].astype(np.float32)
    a -= a.mean()
    c -= c.mean()
    denom = max(1.0, float(np.sqrt(float((a * a).sum()) * float((c * c).sum()))))
    return float((a * c).sum()) >= 0.90 * denom


def _filter_mask(
    union_mask: np.ndarray,
    b_blur: np.ndarray,
    p_blur: np.ndarray,
    ev: np.ndarray,
) -> np.ndarray:
    """Drop unchanged lettering components while protecting any component with >= 6 evidence pixels."""
    if not np.any(union_mask):
        return np.zeros_like(union_mask)
    radius = max(2, round(min(union_mask.shape) / 430))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(union_mask.astype(np.uint8))
    if n <= 1:
        return np.zeros_like(union_mask)
    keep = np.ones(n, dtype=bool)
    keep[0] = False
    protect = np.bincount(labels[ev], minlength=n) >= 6
    for j in range(1, n):
        if protect[j]:
            continue
        x, y, w, h, area = (int(v) for v in stats[j])
        if area >= 12 and _unchanged(b_blur, p_blur, labels[y:y + h, x:x + w] == j, (x, y, w, h), radius):
            keep[j] = False
    return keep[labels]


def _active_box_mask(
    shape: tuple[int, int],
    box_pairs: tuple[tuple[np.ndarray, np.ndarray], ...],
    u_base: np.ndarray,
    g_base: np.ndarray,
) -> np.ndarray:
    """Build mask of active (changed) kept boxes, excluding unchanged or giant SFX boxes."""
    h, w = shape
    bmask = np.zeros((h, w), dtype=bool)
    for boxes, kinds in box_pairs:
        for box, kd in zip(boxes, kinds):
            x0, y0, x1, y1 = (int(round(float(v))) for v in box)
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            bw, bh = x1 - x0, y1 - y0
            if bw <= 0 or bh <= 0:
                continue
            if int(kd) == 1 and bw * bh > MAX_EFFECT_BOX_AREA:
                continue
            sl = np.s_[y0:y1, x0:x1]
            u_in = int(np.count_nonzero(u_base[sl]))
            if u_in >= 20 and int(np.count_nonzero(g_base[sl])) < 0.3 * u_in:
                continue
            bmask[sl] = True
    return bmask


def _dir_box_complete(
    b_gray: np.ndarray,
    p_gray: np.ndarray,
    v_cur: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    box_mask: np.ndarray,
) -> np.ndarray:
    """Recover missed changed strokes inside active kept boxes without crossing unchanged dark lines."""
    out = np.zeros_like(v_cur)
    if not np.any(box_mask):
        return out
    k3 = np.ones((3, 3), dtype=np.uint8)
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    unchanged_dark = (b_gray < 145) & (p_gray < 145)
    for ink_img, other_img, ev in ((b_gray, p_gray, e1), (p_gray, b_gray, e2)):
        ev_new = ev & box_mask & ~v_cur
        if int(np.count_nonzero(ev_new)) < 10:
            continue
        cand = (ink_img < 145) & (other_img > 175) & box_mask
        n, labels, _, _ = cv2.connectedComponentsWithStats(cv2.dilate(cand.astype(np.uint8), k3))
        if n <= 1:
            continue
        sup = np.bincount(labels[ev_new], minlength=n)
        take = sup >= 10
        take[0] = False
        sel = take[labels] & cand
        if np.any(sel):
            sel = cv2.dilate(sel.astype(np.uint8), kd).astype(bool) & box_mask & ~unchanged_dark
            out |= sel
    return out


def _zoom_windows(e1: np.ndarray, e2: np.ndarray) -> list[tuple[int, int, int, int, list[int]]]:
    """Select up to 2 residual-evidence windows for optional local zoom recheck (5b)."""
    h, w = e1.shape
    width = max(64, int(min(h, w) * 0.34))
    height = max(64, int(width * 1.25))
    width, height = min(w, width), min(h, height)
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


def compose_apex_result(
    base_rgb: np.ndarray,
    top_rgb: np.ndarray,
    raw_det: ApexDetection,
    top_det: ApexDetection,
    *,
    valid_bounds: np.ndarray | None = None,
    zoom_recheck: bool = False,
    zoom_predictor: Callable[[np.ndarray], np.ndarray] | None = None,
    mask_expand_px: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Compose final binary replacement mask and review text mask from dual apexD1 detections."""
    b_gray = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY)
    p_gray = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2GRAY)
    valid_top = (
        np.asarray(valid_bounds, dtype=bool)
        if valid_bounds is not None
        else ~_detect_oob_border(b_gray, p_gray)
    )

    e1 = _evidence(b_gray, p_gray) & valid_top
    e2 = _evidence(p_gray, b_gray) & valid_top
    ev = e1 | e2
    ink = np.minimum(b_gray, p_gray)
    b_blur = cv2.GaussianBlur(b_gray, (7, 7), 1.2)
    p_blur = cv2.GaussianBlur(p_gray, (7, 7), 1.2)

    u = (raw_det.norm_mask | top_det.norm_mask) & valid_top
    extra = (raw_det.extra_mask | top_det.extra_mask) & valid_top
    c_extra = _rescue(ink, u, extra, ev)
    v_lo = u | c_extra

    g = _filter_mask(u, b_blur, p_blur, ev)
    bmask = _active_box_mask(
        u.shape,
        ((raw_det.kept_boxes, raw_det.kept_kinds), (top_det.kept_boxes, top_det.kept_kinds)),
        u,
        g,
    )
    c_box = _dir_box_complete(b_gray, p_gray, v_lo, e1, e2, bmask) & valid_top
    v_cur = v_lo | c_box

    zoom_calls = 0
    zoom_added_px = 0
    if zoom_recheck and zoom_predictor is not None:
        loc = np.zeros_like(u)
        for rx, ry, rw, rh, hits in _zoom_windows(e1 & ~v_cur, e2 & ~v_cur):
            for idx, img in enumerate((base_rgb, top_rgb)):
                if hits[idx] >= 20:
                    zoom_calls += 1
                    loc[ry:ry + rh, rx:rx + rw] |= np.asarray(zoom_predictor(img[ry:ry + rh, rx:rx + rw]), dtype=bool)
        if zoom_calls > 0:
            c_zoom = _rescue(ink, v_cur, loc & valid_top, ev)
            zoom_added_px = int(np.count_nonzero(c_zoom & ~v_cur))
            v_cur = v_cur | c_zoom

    cover_bool = _filter_mask(v_cur, b_blur, p_blur, ev) & valid_top
    result = cover_bool.astype(np.uint8) * 255
    if mask_expand_px:
        result = adjust_mask_pixels(result, mask_expand_px, valid_top)
    text = result.copy()
    stats = {
        "apex_extra_px": int(np.count_nonzero(c_extra & ~u)),
        "apex_box_px": int(np.count_nonzero(c_box & ~v_lo)),
        "apex_zoom_calls": zoom_calls,
        "apex_zoom_px": zoom_added_px,
    }
    return result, text, stats
