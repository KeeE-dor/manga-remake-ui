"""Map original mask-policy test names to the port without rewriting assertions."""
import importlib
import os
from pathlib import Path
import unittest

import cv2
import numpy as np
import pytest

from manga_remake.layout import enhance, geometry, mask
from tools.reference.khl_capture import _legacy_scripts_path

ROOT = Path(os.environ.get("MANGA_RS_ROOT", Path(__file__).resolve().parents[2] / "manga-remake-rs"))
with _legacy_scripts_path(ROOT):
    policy = importlib.import_module("test_koharu_layout_policy")


def _cases():
    for cls in (policy.ComposeGeometryTests, policy.AlignmentAndEnhancementTests,
                policy.AlignmentAndMaskingFixesTests, policy.LayoutBoundaryFixTests):
        for method in unittest.defaultTestLoader.getTestCaseNames(cls):
            if any(word in method for word in ("_roma_", "homography", "smooth_nonrigid",
                                               "panel_affine", "grad_cosine", "isolated_mode")):
                continue
            yield cls(method)


@pytest.mark.parametrize("case", list(_cases()), ids=lambda c: c.id().split(".", 1)[1])
def test_ported_policy(case, monkeypatch):
    # Keep the legacy KHL1 harness, substituting only the ported algorithm entry points.
    for module in (geometry, enhance, mask):
        for name, obj in vars(module).items():
            if getattr(obj, "__module__", None) == module.__name__ and hasattr(policy.kl, name):
                monkeypatch.setattr(policy.kl, name, obj)
    # Only the external Rust fixture reads a mutable last-call mapping.
    local = {}
    original = mask.compose_result

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        local.update(result[2])
        return result

    monkeypatch.setattr(mask, "compose_result", capture)
    monkeypatch.setattr(policy.kl, "_LAST_COMPOSE_STATS", local)
    assert policy.kl.compose is mask.compose
    assert policy.kl._clean_oob_pixels is enhance._clean_oob_pixels
    case.debug()


def test_adjacent_bubble_room_preserves_neighbour_and_outline():
    base = np.full((180, 280, 3), 248, np.uint8)
    left, right = [np.zeros(base.shape[:2], np.uint8) for _ in range(2)]
    for x, bubble in ((80, left), (200, right)):
        cv2.circle(bubble, (x, 90), 60, 1, -1)
        cv2.circle(base, (x, 90), 60, (15, 15, 15), 3)
    top = base.copy()
    glyph = np.zeros_like(left, bool)
    glyph[70:104, 72:84] = True
    base[glyph] = 12
    top[82:94, 57:99] = 12
    rooms = [(left | right).astype(bool)]
    cover, _ = mask.compose(base, top, [[glyph], [], rooms, []], [[], [], rooms, []],
                            np.zeros_like(left), mask_coverage=mask.MASK_COVERAGE_PLAIN_BUBBLE)
    assert cover[glyph].all()
    assert not cover[:, 138:].any()
