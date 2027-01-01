from dataclasses import replace

import numpy as np
import pytest

from manga_remake.domain.config import ConfigV2, load_config_dict
from manga_remake.domain.errors import EngineError
from manga_remake.layout.mask import adjust_mask_pixels, compose_result
from manga_remake.pipeline.cache import mask_params_fingerprint, align_params_fingerprint
from manga_remake.pipeline.plan import apply_preset, export_preset
from manga_remake.storage.files import config_dict
from tools.reference.synthetic_gen import build_synthetic_scenarios


def test_signed_morphology_and_bounds():
    mask = np.zeros((31, 31), np.uint8)
    mask[10:21, 10:21] = 255
    valid = np.ones(mask.shape, bool)
    assert adjust_mask_pixels(mask, 0, valid) is mask
    grow = adjust_mask_pixels(mask, 3, valid)
    shrink = adjust_mask_pixels(mask, -3, valid)
    assert np.count_nonzero(grow) > np.count_nonzero(mask) > np.count_nonzero(shrink)
    assert grow[7, 15] == 255 and grow[6, 15] == 0
    assert shrink[13, 15] == 255 and shrink[12, 15] == 0
    assert not adjust_mask_pixels(mask, -16, valid).any()
    valid[:, :10] = False
    assert not adjust_mask_pixels(mask, 3, valid)[:, :10].any()
    np.testing.assert_array_equal(mask[10:21, 10:21], 255)


@pytest.mark.parametrize('pixels', [-64, -3, 0, 3, 64])
def test_config_preset_cache_roundtrip(pixels):
    cfg = ConfigV2()
    changed = replace(cfg, mask=replace(cfg.mask, mask_expand_px=pixels))
    assert load_config_dict(config_dict(changed)).mask.mask_expand_px == pixels
    assert apply_preset(cfg, export_preset(changed, include_params=True)).mask == changed.mask
    assert align_params_fingerprint(changed) == align_params_fingerprint(cfg)
    assert (mask_params_fingerprint(changed) == mask_params_fingerprint(cfg)) == (pixels == 0)


@pytest.mark.parametrize('value', [True, 1.5, '3', -65, 65])
def test_invalid_pixels_rejected(value):
    with pytest.raises(EngineError):
        load_config_dict({'version': 2, 'mask': {'mask_expand_px': value}})


@pytest.mark.parametrize('legacy', [0, 1, 2])
def test_legacy_and_compose(legacy):
    cfg = load_config_dict({'version': 2, 'mask': {'mask_expand': legacy}})
    assert cfg.mask.mask_expand == legacy and cfg.mask.mask_expand_px == 0
    s = build_synthetic_scenarios()['text_shift']
    args = (s.base, s.top, s.raw_objs, s.top_objs, s.prior, s.valid_bounds, legacy)
    old = compose_result(*args)[0]
    zero = compose_result(*args, mask_expand_px=0)[0]
    small = compose_result(*args, mask_expand_px=-3)[0]
    np.testing.assert_array_equal(old, zero)
    assert np.count_nonzero(small) < np.count_nonzero(old)


def test_pixel_widgets():
    from PyQt6.QtWidgets import QApplication
    from manga_remake.ui.controls import Controls
    app = QApplication.instance() or QApplication([])
    controls = Controls(ConfigV2(), {}, lambda cn, en: cn)
    field = controls.fields["mask", "mask_expand_px"]
    for pixels in (-3, 0, 7):
        field.setValue(pixels)
        assert controls.values(["", "", ""])[0].mask.mask_expand_px == pixels
    controls.close()


def test_fallback_pixels():
    from types import SimpleNamespace
    from manga_remake.engines.mask.engine import _coverage
    from manga_remake.pipeline.stage import StageContext
    from manga_remake.pipeline.operations import Steps
    prior = np.zeros((41, 41), np.uint8)
    prior[20, 20] = 255
    aligned = SimpleNamespace(warped_prior=prior, route='ctd_direct', valid_mask=np.ones(prior.shape, bool))
    areas = []
    for px in [-8, 0, 3]:
        cfg = ConfigV2()
        cfg = replace(cfg, mask=replace(cfg.mask, mask_expand_px=px))
        cover, *_ = _coverage({'detection_failure': None}, StageContext(cfg), aligned, prior.shape, Steps(cfg), {})
        areas.append(np.count_nonzero(cover))
    assert areas[0] == 0 < areas[1] < areas[2]
