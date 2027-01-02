"""Shift-aware unchanged component filtering for apexD1 masks.

Separates dialogue (`TEXT_FILTER_POLICY`) from sound-effect (`EFFECT_FILTER_POLICY`)
filtering so:
  - Dialogue blocks with even a single changed character/punctuation (`ev_shifted >= 6`)
    inside a large shared-kanji sentence are strictly preserved.
  - Large hand-drawn/halftone SFX tolerate capped sparse edge jitter (`<= min(60, 0.5% * area)`)
    and halftone-smoothed correlation while never merging onto touching dialogue blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools

import cv2
import numpy as np

from .apex_evidence import ChangeEvidence, shifted_evidence_count


@dataclass(frozen=True)
class FilterPolicy:
    """Explicit unchanged-rejection thresholds for one lettering class."""

    fast_protect_min: int
    fast_protect_ratio: float
    fast_protect_cap: int
    shifted_ev_min: int
    shifted_ev_ratio: float
    shifted_ev_cap: int
    score_min: float = 0.75
    corr_min: float = 0.84
    corr_with_ev_min: float = 0.89
    sm_area_min: int = 1500
    sm_score_min: float = 0.78
    sm_corr_min: float = 0.91
    use_smooth_fallback: bool = True

    def fast_protect_threshold(self, area: int) -> int:
        if self.fast_protect_ratio <= 0.0:
            return self.fast_protect_min
        return min(self.fast_protect_cap, max(self.fast_protect_min, int(self.fast_protect_ratio * area)))

    def shifted_ev_threshold(self, area: int) -> int:
        if self.shifted_ev_ratio <= 0.0:
            return self.shifted_ev_min
        return min(self.shifted_ev_cap, max(self.shifted_ev_min, int(self.shifted_ev_ratio * area)))


TEXT_FILTER_POLICY = FilterPolicy(
    fast_protect_min=6,
    fast_protect_ratio=0.0,
    fast_protect_cap=6,
    shifted_ev_min=6,
    shifted_ev_ratio=0.0,
    shifted_ev_cap=6,
    use_smooth_fallback=False,
)

EFFECT_FILTER_POLICY = FilterPolicy(
    fast_protect_min=12,
    fast_protect_ratio=0.05,
    fast_protect_cap=120,
    shifted_ev_min=6,
    shifted_ev_ratio=0.005,
    shifted_ev_cap=60,
    use_smooth_fallback=True,
)


@dataclass(frozen=True)
class BlurPyramid:
    """Precomputed Gaussian-smoothed grayscale views shared across filter calls."""

    b_blur: np.ndarray
    p_blur: np.ndarray
    _b_gray: np.ndarray
    _p_gray: np.ndarray

    @functools.cached_property
    def b_sm(self) -> np.ndarray:
        return cv2.GaussianBlur(self._b_gray, (13, 13), 3.0)

    @functools.cached_property
    def p_sm(self) -> np.ndarray:
        return cv2.GaussianBlur(self._p_gray, (13, 13), 3.0)


def build_blur_pyramid(b_gray: np.ndarray, p_gray: np.ndarray) -> BlurPyramid:
    return BlurPyramid(
        b_blur=cv2.GaussianBlur(b_gray, (7, 7), 1.2),
        p_blur=cv2.GaussianBlur(p_gray, (7, 7), 1.2),
        _b_gray=b_gray,
        _p_gray=p_gray,
    )


def _masked_ncc(img_a: np.ndarray, img_b: np.ndarray, sub_mask: np.ndarray) -> float:
    a = img_a[sub_mask].astype(np.float32)
    c = img_b[sub_mask].astype(np.float32)
    a -= a.mean()
    c -= c.mean()
    denom = max(1.0, float(np.sqrt(float((a * a).sum()) * float((c * c).sum()))))
    return float((a * c).sum()) / denom


def _component_is_unchanged(
    ev: ChangeEvidence,
    blur: BlurPyramid,
    sub_mask: np.ndarray,
    rect: tuple[int, int, int, int],
    radius: int,
    area: int,
    policy: FilterPolicy,
) -> bool:
    """Return True if a component matches base/top after shift alignment with no real change evidence."""
    x, y, w, h = rect
    x0, y0 = max(0, x - 2), max(0, y - 2)
    x1, y1 = min(blur.b_blur.shape[1], x + w + 2), min(blur.b_blur.shape[0], y + h + 2)
    xx, yy = max(0, x0 - radius), max(0, y0 - radius)
    search = blur.p_blur[yy:min(blur.p_blur.shape[0], y1 + radius), xx:min(blur.p_blur.shape[1], x1 + radius)]
    tpl = blur.b_blur[y0:y1, x0:x1]
    if search.shape[0] < tpl.shape[0] or search.shape[1] < tpl.shape[1]:
        return False

    _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED))
    dx += xx - x0
    dy += yy - y0
    if y + dy < 0 or x + dx < 0 or y + h + dy > blur.p_blur.shape[0] or x + w + dx > blur.p_blur.shape[1]:
        return False

    corr = _masked_ncc(blur.b_blur[y:y + h, x:x + w], blur.p_blur[y + dy:y + h + dy, x + dx:x + w + dx], sub_mask)
    matched = score >= policy.score_min and corr >= policy.corr_min
    if not matched and policy.use_smooth_fallback and area >= policy.sm_area_min and score >= policy.sm_score_min:
        sm_corr = _masked_ncc(blur.b_sm[y:y + h, x:x + w], blur.p_sm[y + dy:y + h + dy, x + dx:x + w + dx], sub_mask)
        matched = sm_corr >= policy.sm_corr_min
    if not matched:
        return False

    ev_shifted = shifted_evidence_count(ev, sub_mask, rect, dx, dy)
    if ev_shifted is None:
        return corr >= 0.90
    if ev_shifted >= policy.shifted_ev_threshold(area):
        return False
    return not (ev_shifted >= policy.shifted_ev_min and corr < policy.corr_with_ev_min)


def filter_unchanged_components(
    union_mask: np.ndarray,
    ev: ChangeEvidence,
    blur: BlurPyramid,
    policy: FilterPolicy,
) -> np.ndarray:
    """Drop unchanged connected components according to `policy`."""
    if not np.any(union_mask):
        return np.zeros_like(union_mask)
    radius = max(6, round(min(union_mask.shape) / 220))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(union_mask.astype(np.uint8))
    if n <= 1:
        return np.zeros_like(union_mask)
    keep = np.ones(n, dtype=bool)
    keep[0] = False
    ev_cnt = np.bincount(labels[ev.ev_dark], minlength=n)
    for j in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[j])
        if area < 12 or ev_cnt[j] >= policy.fast_protect_threshold(area):
            continue
        sub = labels[y:y + h, x:x + w] == j
        if _component_is_unchanged(ev, blur, sub, (x, y, w, h), radius, area, policy):
            keep[j] = False
    return keep[labels]


def filter_initial_split(
    raw_norm: np.ndarray,
    top_norm: np.ndarray,
    raw_text: np.ndarray | None,
    raw_effect: np.ndarray | None,
    top_text: np.ndarray | None,
    top_effect: np.ndarray | None,
    ev: ChangeEvidence,
    blur: BlurPyramid,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter dialogue and SFX channels independently with their own policies to prevent bridging."""
    u = (raw_norm | top_norm) & ev.valid_top
    if raw_text is None and top_text is None:
        return u, filter_unchanged_components(u, ev, blur, TEXT_FILTER_POLICY)

    empty = np.zeros_like(u)
    u_text = ((raw_text if raw_text is not None else raw_norm) | (top_text if top_text is not None else top_norm)) & ev.valid_top
    u_effect = ((raw_effect if raw_effect is not None else empty) | (top_effect if top_effect is not None else empty)) & ev.valid_top
    g_text = filter_unchanged_components(u_text, ev, blur, TEXT_FILTER_POLICY)
    # Sever already-kept dialogue pixels from SFX so a touching changed bubble
    # cannot donate change evidence into an adjacent unchanged background SFX.
    g_effect = filter_unchanged_components(u_effect & ~g_text, ev, blur, EFFECT_FILTER_POLICY)
    return u, g_text | g_effect
