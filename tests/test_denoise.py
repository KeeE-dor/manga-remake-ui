from dataclasses import asdict, replace

import cv2
import numpy as np
import pytest

from manga_remake.domain.config import ConfigV2, TopDenoiseLevel as D, encode_khl1_options, load_config_dict
from manga_remake.layout.enhance import _apply_top_denoise, _auto_denoise_level
from manga_remake.layout.protocol import _parse_align_options
from manga_remake.pipeline.plan import apply_preset, export_preset


@pytest.mark.parametrize("level", list(D))
def test_denoise_roundtrip_without_sharpen(level):
    cfg = ConfigV2()
    cfg = replace(cfg, align=replace(cfg.align, top_denoise=level))
    assert apply_preset(ConfigV2(), export_preset(cfg)).align == cfg.align
    assert load_config_dict(asdict(cfg)).align == cfg.align
    assert _parse_align_options(encode_khl1_options(cfg.align, cfg.mask))["denoise_level"] == level


def test_legacy_strong_and_explicit_off():
    raw = asdict(ConfigV2())
    raw["align"]["top_sharpen"] = 3
    assert load_config_dict(raw).align.top_denoise == D.OFF
    del raw["align"]["top_denoise"]
    assert load_config_dict(raw).align.top_denoise == D.MEDIUM
    top = np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    np.testing.assert_array_equal(_apply_top_denoise(top, D.MEDIUM), cv2.bilateralFilter(top, 5, 18, 18))


def test_auto_and_edge_preservation():
    clean = np.full((256, 256, 3), 200, np.uint8)
    clean[:, 100:102] = 0
    assert _apply_top_denoise(clean, D.AUTO) is clean
    noise = np.random.default_rng(1).normal(0, 4, clean.shape[:2])
    top = np.clip(clean + noise[..., None], 0, 255).astype(np.uint8)
    assert _apply_top_denoise(top, D.OFF) is top
    assert _auto_denoise_level(top) == D.LIGHT
    for level in (D.AUTO, D.LIGHT, D.MEDIUM, D.STRONG):
        result = _apply_top_denoise(top, level)
        assert result[:, :90].std() < top[:, :90].std()
        assert result[:, 100:102].max() < 20


@pytest.mark.parametrize("active", [True, False])
def test_denoise_without_sharpen_in_pipeline(active):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from manga_remake.engines.mask.engine import Sharpen

    cfg = ConfigV2()
    cfg = replace(cfg, align=replace(cfg.align, top_denoise=D.MEDIUM))
    ctx = SimpleNamespace(config=cfg, cancel_token=Mock())
    top = np.random.default_rng(9).integers(190, 210, (64, 64, 3), dtype=np.uint8)
    result = Sharpen().run(dict(selected_top=top, enhance_active=active), ctx)
    np.testing.assert_array_equal(result["sharp_top"], cv2.bilateralFilter(top, 5, 18, 18))


def test_ui_denoise_choices():
    from PyQt6.QtWidgets import QApplication
    from manga_remake.ui.controls import control, read

    app = QApplication.instance() or QApplication([])
    field = control("top_denoise", D.OFF)
    assert field.count() == 5
    for index, level in enumerate(D):
        field.setCurrentIndex(index)
        assert read(field) == level
    field.close()
    app.processEvents()
