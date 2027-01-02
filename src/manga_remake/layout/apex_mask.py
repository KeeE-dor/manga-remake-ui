"""Single-model apexD1 dual-image mask composition facade (5a / 5b).

Pure NumPy/OpenCV implementation — no PyTorch import so domain/UI import isolation holds.
Algorithm stages are modularized into:
  - `apex_evidence.py`: dark-on-light, solid light-on-dark, and chromatic change evidence
  - `apex_filter.py`: shift-aware unchanged rejection with separate dialogue/SFX policies
  - `apex_recovery.py`: candidate rescue and padded active-box completion
  - `apex_recheck.py`: optional 5b budgeted local zoom recheck with focus-scoped safe gating
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import cv2
import numpy as np

from .apex_evidence import extract_change_evidence
from .apex_filter import (
    TEXT_FILTER_POLICY,
    build_blur_pyramid,
    filter_initial_split,
    filter_unchanged_components,
)
from .apex_recheck import CropPredictor, apply_zoom_recheck
from .apex_recovery import (
    build_active_box_mask,
    complete_active_boxes,
    rescue_candidates,
)
from .geometry import _mask_bbox

APEX_D1_FILENAME = "apexD1.safetensors"
APEX_D1_SIZE = 1190095298
APEX_D1_SHA256 = "540bcacd2f185a5427b02cb59c2652b2922eb27a81e6a45f5bc992c9070e54a6"


def _fit_oob_line(ys: np.ndarray, ds: np.ndarray, cross_len: int) -> tuple[float, float]:
    if ys.max() - ys.min() > cross_len * 0.2:
        slope, intercept = np.polyfit(ys, ds, 1)
        if abs(slope) <= 0.10:
            return float(slope), float(intercept)
    return 0.0, float(np.median(ds))


def _scan_oob_side(tw: np.ndarray, ba: np.ndarray, pad: int) -> np.ndarray | None:
    cross_len, axis_len = tw.shape
    edge_w = min(3, axis_len)
    if edge_w == 0 or float(tw[:, :edge_w].mean()) < 0.96 or float(ba[:, :edge_w].mean()) < 0.05:
        return None
    all_w = tw.all(axis=1)
    depths = np.where(all_w, axis_len, np.argmin(tw, axis=1))
    finite = depths[~all_w]
    if finite.size < max(16, int(cross_len * 0.15)):
        return None
    rough = int(np.percentile(finite, 20))
    if rough < 4 or float(ba[:, :rough].mean()) < 0.08:
        return None
    probe_w = min(axis_len, max(rough + 8, int(rough * 1.25)))
    art_rows = ba[:, :probe_w].any(axis=1)
    max_d = min(axis_len, max(rough * 2 + 24, rough + 80))
    anchors = (~all_w) & art_rows & (depths >= max(2, rough // 2)) & (depths <= max_d)
    if int(anchors.sum()) < max(16, int(cross_len * 0.10)):
        return None
    ys, ds = np.where(anchors)[0].astype(np.float64), depths[anchors].astype(np.float64)
    keep = ds <= (np.percentile(ds, 65) + 4.0)
    ys_k, ds_k = (ys[keep], ds[keep]) if int(keep.sum()) >= 8 else (ys, ds)
    a, b = _fit_oob_line(ys_k, ds_k, cross_len)
    inl = np.abs(ds - (a * ys + b)) <= 3.0
    if int(inl.sum()) >= 8:
        a, b = _fit_oob_line(ys[inl], ds[inl], cross_len)
    cut = np.ceil(a * np.arange(cross_len, dtype=np.float64) + b + pad).astype(np.int32)
    return np.clip(np.minimum(cut, depths + pad), 0, axis_len)


def _detect_oob_border(base_gray: np.ndarray, top_gray: np.ndarray, pad: int = 1) -> np.ndarray:
    h, w = top_gray.shape
    oob = np.zeros((h, w), dtype=bool)
    tw, ba = top_gray >= 252, base_gray < 230
    xs, ys = np.arange(w)[None, :], np.arange(h)[:, None]
    left = _scan_oob_side(tw, ba, pad)
    if left is not None:
        oob |= xs < left[:, None]
    right = _scan_oob_side(tw[:, ::-1], ba[:, ::-1], pad)
    if right is not None:
        oob |= xs >= (w - right[:, None])
    top = _scan_oob_side(tw.T, ba.T, pad)
    if top is not None:
        oob |= ys < top[None, :]
    bottom = _scan_oob_side(tw[::-1, :].T, ba[::-1, :].T, pad)
    if bottom is not None:
        oob |= ys >= (h - bottom[None, :])
    return oob


def adjust_mask_pixels(mask: np.ndarray, pixels: int, valid_bounds: np.ndarray) -> np.ndarray:
    """Adjust binary coverage in base-image pixels; preserve existing OOB coverage."""
    if not pixels:
        return mask
    binary = np.where(mask >= 128, 255, 0).astype(np.uint8)
    radius = abs(pixels)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    operation = cv2.dilate if pixels > 0 else cv2.erode
    result = operation(binary, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if pixels > 0:
        result[~valid_bounds & (binary == 0)] = 0
    return result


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


@dataclass(frozen=True)
class ApexDetection:
    """Per-image apexD1 outputs needed by alignment (RoMa) and dual-image mask composition."""

    norm_mask: np.ndarray  # bool [H, W] (text | effect)
    extra_mask: np.ndarray  # bool [H, W] (low-conf s>=0.10 k<2 | obj s>=0.40 k==2)
    kept_boxes: np.ndarray  # float32 [N, 4] x0, y0, x1, y1 in original image pixels
    kept_kinds: np.ndarray  # int64 [N] (0=text, 1=effect)
    text_mask: np.ndarray | None = None  # bool [H, W] (channel 0: dialogue)
    effect_mask: np.ndarray | None = None  # bool [H, W] (channel 1: SFX)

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


def compose_apex_result(
    base_rgb: np.ndarray,
    top_rgb: np.ndarray,
    raw_det: ApexDetection,
    top_det: ApexDetection,
    *,
    valid_bounds: np.ndarray | None = None,
    zoom_recheck: bool = False,
    zoom_predictor: CropPredictor | None = None,
    mask_expand_px: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Compose final binary replacement mask and review text mask from dual apexD1 detections."""
    if valid_bounds is not None:
        valid_top = np.asarray(valid_bounds, dtype=bool)
    else:
        valid_top = ~_detect_oob_border(
            cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY),
            cv2.cvtColor(top_rgb, cv2.COLOR_RGB2GRAY),
        )

    ev = extract_change_evidence(base_rgb, top_rgb, valid_top)
    blur = build_blur_pyramid(ev.b_gray, ev.p_gray)
    u, g = filter_initial_split(
        raw_det.norm_mask,
        top_det.norm_mask,
        raw_det.text_mask,
        raw_det.effect_mask,
        top_det.text_mask,
        top_det.effect_mask,
        ev,
        blur,
    )

    extra = (raw_det.extra_mask | top_det.extra_mask) & valid_top
    c_extra = rescue_candidates(ev, u, extra)
    v_lo = u | c_extra

    box_pairs = ((raw_det.kept_boxes, raw_det.kept_kinds), (top_det.kept_boxes, top_det.kept_kinds))
    bmask = build_active_box_mask(u.shape, box_pairs, u, g)
    c_box = complete_active_boxes(ev, v_lo, bmask) & valid_top
    v_cur = g | c_extra | c_box

    zoom_stats = {
        "apex_zoom_calls": 0,
        "apex_zoom_px": 0,
        "apex_zoom_unmatched": 0,
        "apex_zoom_rim": 0,
    }
    if zoom_recheck and zoom_predictor is not None:
        c_zoom, zoom_stats = apply_zoom_recheck(
            base_rgb, top_rgb, ev, blur, u, g, v_cur, box_pairs, zoom_predictor
        )
        v_cur = v_cur | c_zoom

    cover_bool = filter_unchanged_components(v_cur, ev, blur, TEXT_FILTER_POLICY) & valid_top
    result = cover_bool.astype(np.uint8) * 255
    if mask_expand_px:
        result = adjust_mask_pixels(result, mask_expand_px, valid_top)
    text = result.copy()
    stats = {
        "apex_extra_px": int(np.count_nonzero(c_extra & ~u)),
        "apex_box_px": int(np.count_nonzero(c_box & ~v_lo)),
        **zoom_stats,
    }
    return result, text, stats
