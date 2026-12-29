"""Rust blend_soft_alpha_opt boundary cases and automatic mask semantics."""
import numpy as np
import pytest

from manga_remake.domain.errors import EngineError
from manga_remake.engines.blend import blend_soft_alpha


def test_all_alpha_levels_and_channel_rounding():
    alpha = np.arange(256, dtype=np.uint8)[None, :]
    base = np.full((1, 256, 3), [0, 100, 255], np.uint8)
    top = np.full_like(base, [255, 200, 0])
    expected = [[[(x*(255-a)+y*a+127)//255 for x, y in ((0,255),(100,200),(255,0))]
                 for a in range(256)]]
    np.testing.assert_array_equal(blend_soft_alpha(base, top, alpha), expected)
    assert alpha[0, 127] == 127


def test_none_zero_and_mismatched_bounds():
    base = np.full((4, 4, 3), [0, 100, 200], np.uint8)
    top = np.full((3, 2, 3), [255, 200, 0], np.uint8)
    mask = np.full((2, 3), 128, np.uint8)
    mask[0, :2] = 0, 255
    out = blend_soft_alpha(base, top, mask)
    assert out[0, 0].tolist() == [0, 100, 200]
    assert out[0, 1].tolist() == [255, 200, 0]
    assert out[1, 0].tolist() == [128, 150, 100]
    np.testing.assert_array_equal(out[2:], base[2:])
    np.testing.assert_array_equal(out[:, 2:], base[:, 2:])
    np.testing.assert_array_equal(blend_soft_alpha(base, top, None)[:3, :2], top)
    np.testing.assert_array_equal(blend_soft_alpha(base, top, np.zeros_like(mask)), base)
    with pytest.raises(EngineError):
        blend_soft_alpha(base, top, mask.astype(float))


def test_manual_edit_preserves_soft_mask_and_previous_snapshot():
    from manga_remake.domain.types import PageLayers
    from manga_remake.engines.blend import apply_manual_mask

    base = np.zeros((1, 6, 3), np.uint8)
    top = np.full_like(base, 255)
    old = PageLayers(base, top, np.zeros((1, 6), np.uint8))
    alpha = np.array([[0, 1, 127, 128, 254, 255]], np.uint8)
    edited = apply_manual_mask(old, alpha)
    np.testing.assert_array_equal(edited.flattened[..., 0], alpha)
    alpha.fill(0)
    assert edited.edit_version == 1 and edited.mask[0, 2] == 127
    assert old.edit_version == 0 and not old.mask.any()


def test_absent_automatic_mask_cannot_replace_page():
    from manga_remake.domain.config import ConfigV2
    from manga_remake.domain.types import MaskResult
    from manga_remake.engines.blend import BlendEngine
    from manga_remake.pipeline.stage import StageContext

    base = np.zeros((2, 2, 3), np.uint8)
    data = dict(base_rgb=base, processed_top=255-base, mask_result=MaskResult(None, None, None, "auto", (2, 2)))
    with pytest.raises(EngineError):
        BlendEngine().run(data, StageContext(ConfigV2()))
