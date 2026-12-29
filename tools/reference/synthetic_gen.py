"""Deterministic synthetic sample and grayscale-matrix fixture generator."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SYNTHETIC_SCENARIO_NAMES: tuple[str, ...] = (
    "unchanged",
    "text_shift",
    "white_on_black",
    "light_gray_paper",
    "multi_panel",
    "cropped_border",
    "double_spread",
    "empty_prior",
    "angled_rotation",
    "manual_soft_edge",
    "same_filename_conflict",
)

MANUAL_ALPHA_LEVELS: tuple[int, ...] = (0, 1, 127, 128, 254, 255)
CORE_GRAY_VALUES: tuple[int, ...] = tuple(range(201, 220))
BOUNDARY_GRAY_VALUES: tuple[int, ...] = (200, 220, 222)
COVERAGE_MODES: tuple[tuple[int, str], ...] = ((0, "TextOnly"), (1, "PlainBubble"))


@dataclass(frozen=True)
class SyntheticSample:
    name: str
    base: np.ndarray
    top: np.ndarray
    raw_objs: list[list[np.ndarray]]
    top_objs: list[list[np.ndarray]]
    prior: np.ndarray
    valid_bounds: np.ndarray
    metadata: dict[str, Any]


@dataclass(frozen=True)
class GrayMatrixCase:
    group: str
    gray: int
    source: int
    mode: int
    mode_name: str
    base: np.ndarray
    top: np.ndarray
    raw_objs: list[list[np.ndarray]]
    top_objs: list[list[np.ndarray]]
    prior: np.ndarray
    room_mask: np.ndarray
    glyph_mask: np.ndarray
    top_glyph_slice: tuple[slice, slice]
    blank_paper_slice: tuple[slice, slice]


def _empty_objs() -> list[list[np.ndarray]]:
    return [[], [], [], []]


def _make_bubble_sample(
    name: str,
    h: int,
    w: int,
    paper: int,
    ink: int,
    raw_rect: tuple[int, int, int, int] | None,
    top_rect: tuple[int, int, int, int] | None,
    bg: int = 165,
) -> SyntheticSample:
    base = np.full((h, w, 3), bg, dtype=np.uint8)
    top = base.copy()
    bubble = np.zeros((h, w), dtype=bool)
    bubble[20:h - 20, 20:w - 20] = True
    base[bubble] = paper
    top[bubble] = paper
    raw_glyphs: list[np.ndarray] = []
    if raw_rect is not None:
        y0, y1, x0, x1 = raw_rect
        base[y0:y1, x0:x1] = ink
        g = np.zeros((h, w), dtype=bool)
        g[y0:y1, x0:x1] = True
        raw_glyphs.append(g)
    if top_rect is not None:
        y0, y1, x0, x1 = top_rect
        top[y0:y1, x0:x1] = ink
    return SyntheticSample(
        name=name,
        base=base,
        top=top,
        raw_objs=[raw_glyphs, [], [bubble], []],
        top_objs=[[], [], [bubble], []],
        prior=np.zeros((h, w), dtype=np.uint8),
        valid_bounds=np.ones((h, w), dtype=bool),
        metadata={"paper": paper, "ink": ink, "shape": [h, w, 3]},
    )


def _make_multi_panel() -> SyntheticSample:
    h, w = 200, 200
    base = np.full((h, w, 3), 248, dtype=np.uint8)
    base[96:104, :] = 16
    top = base.copy()
    b1 = np.zeros((h, w), dtype=bool)
    b2 = np.zeros((h, w), dtype=bool)
    b1[16:84, 24:176] = True
    b2[116:184, 24:176] = True
    base[34:68, 56:72] = 15
    top[42:58, 48:116] = 15
    base[134:168, 120:136] = 15
    top[144:160, 80:148] = 15
    g1 = np.zeros((h, w), dtype=bool)
    g1[34:68, 56:72] = True
    g2 = np.zeros((h, w), dtype=bool)
    g2[134:168, 120:136] = True
    return SyntheticSample(
        name="multi_panel",
        base=base,
        top=top,
        raw_objs=[[g1, g2], [], [b1, b2], []],
        top_objs=[[], [], [b1, b2], []],
        prior=np.zeros((h, w), dtype=np.uint8),
        valid_bounds=np.ones((h, w), dtype=bool),
        metadata={"panel_count": 2, "shape": [h, w, 3]},
    )


def _make_cropped_border() -> SyntheticSample:
    sample = _make_bubble_sample("cropped_border", 160, 160, 250, 15, (50, 100, 12, 26), (62, 82, 48, 112))
    vb = np.ones((160, 160), dtype=bool)
    vb[:, :20] = False
    return SyntheticSample(
        name="cropped_border",
        base=sample.base,
        top=sample.top,
        raw_objs=sample.raw_objs,
        top_objs=sample.top_objs,
        prior=sample.prior,
        valid_bounds=vb,
        metadata={"oob_left_cols": 20, "shape": [160, 160, 3]},
    )


def _make_angled_rotation() -> SyntheticSample:
    h, w = 160, 160
    base = np.full((h, w, 3), 245, dtype=np.uint8)
    top = base.copy()
    cv2.rectangle(base, (40, 50), (62, 110), (15, 15, 15), -1)
    cv2.rectangle(top, (55, 65), (120, 88), (15, 15, 15), -1)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 4.0, 1.0)
    top_rot = cv2.warpAffine(top, mat, (w, h), borderValue=(245, 245, 245))
    b = np.zeros((h, w), dtype=bool)
    b[20:140, 20:140] = True
    g = np.zeros((h, w), dtype=bool)
    g[50:110, 40:62] = True
    return SyntheticSample(
        name="angled_rotation",
        base=base,
        top=top_rot,
        raw_objs=[[g], [], [b], []],
        top_objs=[[], [], [b], []],
        prior=np.zeros((h, w), dtype=np.uint8),
        valid_bounds=np.ones((h, w), dtype=bool),
        metadata={"rotation_deg": 4.0, "shape": [h, w, 3]},
    )


def _make_manual_soft_edge() -> SyntheticSample:
    h, w = 64, 120
    base = np.full((h, w, 3), 40, dtype=np.uint8)
    top = np.full((h, w, 3), 230, dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.uint8)
    for idx, val in enumerate(MANUAL_ALPHA_LEVELS):
        alpha[:, idx * 20:(idx + 1) * 20] = val
    return SyntheticSample(
        name="manual_soft_edge",
        base=base,
        top=top,
        raw_objs=_empty_objs(),
        top_objs=_empty_objs(),
        prior=alpha,
        valid_bounds=np.ones((h, w), dtype=bool),
        metadata={"alpha_levels": list(MANUAL_ALPHA_LEVELS), "shape": [h, w, 3]},
    )


def _make_same_filename_conflict() -> SyntheticSample:
    base = np.full((64, 64, 3), 240, dtype=np.uint8)
    top = base.copy()
    conflict_cases = [
        {"id": "existing_png", "has_png": True, "has_mrp": False, "stale_checkpoint": False, "partial_set": False, "batch_collision": False},
        {"id": "existing_mrp", "has_png": False, "has_mrp": True, "stale_checkpoint": False, "partial_set": False, "batch_collision": False},
        {"id": "stale_checkpoint", "has_png": True, "has_mrp": True, "stale_checkpoint": True, "partial_set": False, "batch_collision": False},
        {"id": "half_output_set", "has_png": True, "has_mrp": False, "stale_checkpoint": False, "partial_set": True, "batch_collision": False},
        {"id": "batch_target_collision", "has_png": False, "has_mrp": False, "stale_checkpoint": False, "partial_set": False, "batch_collision": True},
    ]
    return SyntheticSample(
        name="same_filename_conflict",
        base=base,
        top=top,
        raw_objs=_empty_objs(),
        top_objs=_empty_objs(),
        prior=np.zeros((64, 64), dtype=np.uint8),
        valid_bounds=np.ones((64, 64), dtype=bool),
        metadata={"conflict_fixtures": conflict_cases, "shape": [64, 64, 3]},
    )


def build_synthetic_scenarios() -> dict[str, SyntheticSample]:
    """Build all 11 deterministic synthetic regression scenarios."""
    scenarios = [
        _make_bubble_sample("unchanged", 140, 140, 250, 15, (50, 86, 62, 74), (50, 86, 62, 74)),
        _make_bubble_sample("text_shift", 140, 140, 250, 15, (48, 90, 40, 56), (60, 80, 72, 114)),
        _make_bubble_sample("white_on_black", 140, 140, 18, 242, (48, 90, 62, 74), (62, 76, 46, 94), bg=12),
        _make_bubble_sample("light_gray_paper", 140, 140, 212, 15, (48, 90, 65, 71), (65, 71, 48, 90)),
        _make_multi_panel(),
        _make_cropped_border(),
        _make_bubble_sample("double_spread", 140, 280, 250, 15, (48, 90, 60, 76), (62, 78, 188, 236)),
        _make_bubble_sample("empty_prior", 140, 140, 250, 15, None, (62, 78, 48, 92)),
        _make_angled_rotation(),
        _make_manual_soft_edge(),
        _make_same_filename_conflict(),
    ]
    return {s.name: s for s in scenarios}


def build_grayscale_matrix_cases() -> list[GrayMatrixCase]:
    """Build the 88-case grayscale matrix (76 core + 12 boundary)."""
    room = np.zeros((140, 140), dtype=bool)
    room[10:130, 10:130] = True
    glyph = np.zeros_like(room)
    glyph[48:90, 65:71] = True
    raw_objs = [[glyph], [], [room], []]
    top_objs = [[], [], [room], []]
    prior = np.zeros_like(room, dtype=np.uint8)
    groups = [("core", CORE_GRAY_VALUES), ("boundary", BOUNDARY_GRAY_VALUES)]
    cases: list[GrayMatrixCase] = []
    for group_name, values in groups:
        for gray in values:
            for source in (gray, 252):
                cases.extend(_make_gray_pair(group_name, gray, source, raw_objs, top_objs, prior, room, glyph))
    return cases


def _make_gray_pair(
    group_name: str,
    gray: int,
    source: int,
    raw_objs: list[list[np.ndarray]],
    top_objs: list[list[np.ndarray]],
    prior: np.ndarray,
    room: np.ndarray,
    glyph: np.ndarray,
) -> list[GrayMatrixCase]:
    base = np.full((140, 140, 3), source, dtype=np.uint8)
    top = np.full_like(base, gray)
    base[glyph] = 15
    top[65:71, 48:90] = 15
    return [
        GrayMatrixCase(
            group=group_name,
            gray=gray,
            source=source,
            mode=mode,
            mode_name=mode_name,
            base=base,
            top=top,
            raw_objs=raw_objs,
            top_objs=top_objs,
            prior=prior,
            room_mask=room,
            glyph_mask=glyph,
            top_glyph_slice=(slice(65, 71), slice(48, 90)),
            blank_paper_slice=(slice(20, 36), slice(20, 120)),
        )
        for mode, mode_name in COVERAGE_MODES
    ]


def _sample_digest(sample: SyntheticSample) -> str:
    h = hashlib.sha256()
    h.update(sample.base.tobytes())
    h.update(sample.top.tobytes())
    h.update(sample.prior.tobytes())
    h.update(sample.valid_bounds.tobytes())
    return h.hexdigest()


def build_synthetic_manifest() -> dict[str, Any]:
    """Produce a commit-safe JSON manifest with zero binary image data."""
    scenarios = build_synthetic_scenarios()
    gray_cases = build_grayscale_matrix_cases()
    return {
        "schema_version": 1,
        "scenario_count": len(scenarios),
        "scenarios": [
            {
                "name": name,
                "input_sha256": _sample_digest(sample),
                "metadata": sample.metadata,
            }
            for name, sample in scenarios.items()
        ],
        "grayscale_matrix": {
            "core_count": sum(1 for c in gray_cases if c.group == "core"),
            "boundary_count": sum(1 for c in gray_cases if c.group == "boundary"),
            "total_count": len(gray_cases),
            "core_gray_range": [CORE_GRAY_VALUES[0], CORE_GRAY_VALUES[-1]],
            "boundary_gray_values": list(BOUNDARY_GRAY_VALUES),
            "sources": ["same_gray", 252],
            "coverage_modes": [name for _, name in COVERAGE_MODES],
        },
        "target_real_pages_contract": {
            "page_ids": ["005", "006", "017", "023", "025", "045", "120"],
            "privacy": "in_memory_only_no_paths_or_images_committed",
        },
    }


def write_synthetic_manifest(path: Path) -> Path:
    manifest = build_synthetic_manifest()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "synthetic" / "manifest.json"
    write_synthetic_manifest(out_path)
    print(f"wrote {out_path}")
