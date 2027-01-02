"""Color-agnostic dual-image change evidence for apexD1 mask composition.

Pure NumPy/OpenCV module (no PyTorch dependency). Extracts three orthogonal
shift-tolerant stroke evidence channels:
  1. Dark-on-light (standard manga black text on white/bright background)
  2. Solid light-on-dark (white text on solid black background; erode3 rejects halftones)
  3. Chromatic contrast (any colored text or text on colored background, e.g. blue-on-black,
     black-on-red, yellow-on-purple) via per-channel RGB neighborhood envelopes [erode, dilate],
     which are mathematically zero on pure B&W halftones and fast-skipped on grayscale pages.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools

import cv2
import numpy as np

K9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
K7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
K3 = np.ones((3, 3), dtype=np.uint8)
KD = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


@dataclass(frozen=True)
class EvidencePolicy:
    """Thresholds for dark-on-light, solid light-on-dark, and chromatic change evidence."""

    dark_ink_max: int = 135
    light_bg_min: int = 195
    light_ink_min: int = 185
    dark_bg_max: int = 70
    chroma_min: int = 45
    color_dist_min: int = 65
    color_cand_dist_min: int = 55
    color_unchanged_max: int = 35
    density_min: int = 10


DEFAULT_EVIDENCE_POLICY = EvidencePolicy()


@dataclass(frozen=True)
class ChangeEvidence:
    """Precomputed multi-polarity change evidence maps in base-image coordinates."""

    b_rgb: np.ndarray
    p_rgb: np.ndarray
    b_gray: np.ndarray
    p_gray: np.ndarray
    valid_top: np.ndarray
    has_color: bool
    either_chroma: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    e1_box: np.ndarray
    e2_box: np.ndarray
    l1: np.ndarray
    l2: np.ndarray
    l1_box: np.ndarray
    l2_box: np.ndarray
    c1: np.ndarray
    c2: np.ndarray
    c1_box: np.ndarray
    c2_box: np.ndarray

    @functools.cached_property
    def ev_dark(self) -> np.ndarray:
        return self.e1 | self.e2

    @property
    def ev_light(self) -> np.ndarray:
        return self.l1 | self.l2

    @property
    def ev_color(self) -> np.ndarray:
        return self.c1 | self.c2

    @property
    def b_any(self) -> np.ndarray:
        return self.e1 | self.l1 | self.c1

    @property
    def p_any(self) -> np.ndarray:
        return self.e2 | self.l2 | self.c2


def _density_filter(strong: np.ndarray, min_count: int) -> np.ndarray:
    if not np.any(strong):
        return np.zeros_like(strong, dtype=bool)
    return strong & (cv2.boxFilter(strong.astype(np.uint8), -1, (9, 9), normalize=False) >= min_count)


def rgb_chroma(rgb: np.ndarray) -> np.ndarray:
    """Per-pixel chroma span max(R,G,B) - min(R,G,B) as uint8."""
    r, g, b = cv2.split(rgb)
    return cv2.subtract(cv2.max(cv2.max(r, g), b), cv2.min(cv2.min(r, g), b))


def rgb_absdiff_max(a_rgb: np.ndarray, b_rgb: np.ndarray) -> np.ndarray:
    """Per-pixel L_inf RGB absolute difference max(|R1-R2|, |G1-G2|, |B1-B2|) as uint8."""
    c0, c1, c2 = cv2.split(cv2.absdiff(a_rgb, b_rgb))
    return cv2.max(cv2.max(c0, c1), c2)


def color_envelope_distance(src_rgb: np.ndarray, other_rgb: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Per-pixel L_inf RGB distance of `src_rgb` outside `other_rgb`'s local [erode, dilate] range."""
    hi = cv2.subtract(src_rgb, cv2.dilate(other_rgb, kernel))
    lo = cv2.subtract(cv2.erode(other_rgb, kernel), src_rgb)
    c0, c1, c2 = cv2.split(cv2.max(hi, lo))
    return cv2.max(cv2.max(c0, c1), c2)


def dark_evidence(
    ink: np.ndarray,
    other: np.ndarray,
    kernel: np.ndarray = K9,
    policy: EvidencePolicy = DEFAULT_EVIDENCE_POLICY,
) -> np.ndarray:
    """Reliable dark-on-light stroke evidence supported by local 9x9 density."""
    strong = (ink < policy.dark_ink_max) & (cv2.erode(other, kernel) > policy.light_bg_min)
    return _density_filter(strong, policy.density_min)


def light_evidence(
    light: np.ndarray,
    other: np.ndarray,
    kernel: np.ndarray = K9,
    policy: EvidencePolicy = DEFAULT_EVIDENCE_POLICY,
    light_eroded: np.ndarray | None = None,
) -> np.ndarray:
    """Reliable solid light-on-dark stroke evidence (erode3 rejects B&W halftone dots)."""
    eroded = cv2.erode(light, K3) if light_eroded is None else light_eroded
    strong = (eroded > policy.light_ink_min) & (cv2.dilate(other, kernel) < policy.dark_bg_max)
    return _density_filter(strong, policy.density_min)


def color_evidence(
    src_rgb: np.ndarray,
    other_rgb: np.ndarray,
    either_chroma: np.ndarray,
    kernel: np.ndarray = K9,
    policy: EvidencePolicy = DEFAULT_EVIDENCE_POLICY,
) -> np.ndarray:
    """Reliable chromatic contrast evidence (e.g. blue-on-black, black-on-red, colored-on-colored)."""
    dist = color_envelope_distance(src_rgb, other_rgb, kernel)
    strong = either_chroma & (cv2.erode(dist, K3) >= policy.color_dist_min)
    return _density_filter(strong, policy.density_min)


def extract_change_evidence(
    base_rgb: np.ndarray,
    top_rgb: np.ndarray,
    valid_top: np.ndarray,
    policy: EvidencePolicy = DEFAULT_EVIDENCE_POLICY,
) -> ChangeEvidence:
    """Compute all polarity evidence maps once per page; fast-skips RGB color work on B&W pages."""
    b_gray = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY)
    p_gray = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2GRAY)
    either_chroma = ((rgb_chroma(base_rgb) >= policy.chroma_min) | (rgb_chroma(top_rgb) >= policy.chroma_min)) & valid_top
    has_color = bool(np.any(either_chroma))

    e1 = dark_evidence(b_gray, p_gray, K9, policy) & valid_top
    e2 = dark_evidence(p_gray, b_gray, K9, policy) & valid_top
    e1_box = dark_evidence(b_gray, p_gray, K7, policy) & valid_top
    e2_box = dark_evidence(p_gray, b_gray, K7, policy) & valid_top

    b_erode3 = cv2.erode(b_gray, K3)
    p_erode3 = cv2.erode(p_gray, K3)
    l1 = light_evidence(b_gray, p_gray, K9, policy, light_eroded=b_erode3) & valid_top
    l2 = light_evidence(p_gray, b_gray, K9, policy, light_eroded=p_erode3) & valid_top
    l1_box = light_evidence(b_gray, p_gray, K5, policy, light_eroded=b_erode3) & valid_top
    l2_box = light_evidence(p_gray, b_gray, K5, policy, light_eroded=p_erode3) & valid_top

    if has_color:
        c1 = color_evidence(base_rgb, top_rgb, either_chroma, K9, policy) & valid_top
        c2 = color_evidence(top_rgb, base_rgb, either_chroma, K9, policy) & valid_top
        c1_box = color_evidence(base_rgb, top_rgb, either_chroma, K5, policy) & valid_top
        c2_box = color_evidence(top_rgb, base_rgb, either_chroma, K5, policy) & valid_top
    else:
        empty = np.zeros(b_gray.shape, dtype=bool)
        c1 = c2 = c1_box = c2_box = empty

    return ChangeEvidence(
        b_rgb=base_rgb,
        p_rgb=top_rgb,
        b_gray=b_gray,
        p_gray=p_gray,
        valid_top=valid_top,
        has_color=has_color,
        either_chroma=either_chroma,
        e1=e1,
        e2=e2,
        e1_box=e1_box,
        e2_box=e2_box,
        l1=l1,
        l2=l2,
        l1_box=l1_box,
        l2_box=l2_box,
        c1=c1,
        c2=c2,
        c1_box=c1_box,
        c2_box=c2_box,
    )


def shifted_evidence_count(
    ev: ChangeEvidence,
    sub_mask: np.ndarray,
    rect: tuple[int, int, int, int],
    dx: int,
    dy: int,
    policy: EvidencePolicy = DEFAULT_EVIDENCE_POLICY,
) -> int | None:
    """Count strong multi-polarity change pixels inside `sub_mask` after shifting top by `(dx, dy)`."""
    x, y, w, h = rect
    pad = 4
    by0, bx0 = max(0, y - pad), max(0, x - pad)
    by1, bx1 = min(ev.b_gray.shape[0], y + h + pad), min(ev.b_gray.shape[1], x + w + pad)
    py0, px0 = by0 + dy, bx0 + dx
    py1, px1 = by1 + dy, bx1 + dx
    if py0 < 0 or px0 < 0 or py1 > ev.p_gray.shape[0] or px1 > ev.p_gray.shape[1]:
        return None

    bp, pp = ev.b_gray[by0:by1, bx0:bx1], ev.p_gray[py0:py1, px0:px1]
    s_dark = ((bp < policy.dark_ink_max) & (cv2.erode(pp, K9) > policy.light_bg_min)) | (
        (pp < policy.dark_ink_max) & (cv2.erode(bp, K9) > policy.light_bg_min)
    )
    s_light = ((cv2.erode(bp, K3) > policy.light_ink_min) & (cv2.dilate(pp, K9) < policy.dark_bg_max)) | (
        (cv2.erode(pp, K3) > policy.light_ink_min) & (cv2.dilate(bp, K9) < policy.dark_bg_max)
    )
    s_all = s_dark | s_light

    if ev.has_color:
        b_patch = ev.b_rgb[by0:by1, bx0:bx1]
        p_patch = ev.p_rgb[py0:py1, px0:px1]
        chroma = (rgb_chroma(b_patch) >= policy.chroma_min) | (rgb_chroma(p_patch) >= policy.chroma_min)
        if np.any(chroma):
            d1 = color_envelope_distance(b_patch, p_patch, K9)
            d2 = color_envelope_distance(p_patch, b_patch, K9)
            s_all |= chroma & ((cv2.erode(d1, K3) >= policy.color_dist_min) | (cv2.erode(d2, K3) >= policy.color_dist_min))

    s_ev = _density_filter(s_all, policy.density_min)
    return int(np.count_nonzero(s_ev[y - by0:y - by0 + h, x - bx0:x - bx0 + w] & sub_mask))
