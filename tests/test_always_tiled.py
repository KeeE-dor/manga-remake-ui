from unittest.mock import Mock

import numpy as np
import pytest

from manga_remake.inference import ctd


@pytest.mark.parametrize('shape', [(32, 48), (640, 800), (1024, 1024), (1100, 1400)])
def test_all_resolutions_ignore_legacy_disable(monkeypatch, shape):
    image = np.zeros((*shape, 3), np.uint8)
    local = np.full(shape, 123, np.uint8)
    tiled = Mock(return_value=local)
    whole = Mock(return_value=np.zeros(shape, np.uint8))
    monkeypatch.setattr(ctd, '_tiled', tiled)
    monkeypatch.setattr(ctd, '_predict', whole)
    result = ctd.predict_prob_map(None, image, small_text_enhancement=False, tiled_inference=False, tile_size=64, tile_overlap=0)
    tiled.assert_called_once_with(None, image, tile_size=1024, tile_overlap=192)
    np.testing.assert_array_equal(result, local)
    assert whole.call_count == int(max(shape) > 1024)


def test_small_image_is_one_tile(monkeypatch):
    image = np.zeros((63, 47, 3), np.uint8)
    predict = Mock(return_value=np.full((63, 47), 77, np.uint8))
    monkeypatch.setattr(ctd, '_predict', predict)
    result = ctd.predict_prob_map(None, image, tiled_inference=False)
    assert predict.call_count == 1 and result.shape == (63, 47)
    assert (result == 77).all()


def test_obsolete_controls_hidden():
    from PyQt6.QtWidgets import QApplication
    from manga_remake.domain.config import ConfigV2
    from manga_remake.ui.controls import Controls
    app = QApplication.instance() or QApplication([])
    panel = Controls(ConfigV2(), {}, lambda cn, en: cn)
    for key in ('small_text_enhancement', 'tiled_inference', 'tile_size', 'tile_overlap'):
        assert panel.fields['mask', key].isHidden()
    from PyQt6.QtWidgets import QPushButton
    assert panel.output_dir_label.isHidden()
    assert not any(b.text() in ('保存为 JSON', '打开工程') for b in panel.findChildren(QPushButton))
    panel.set_output_dir('example-output')
    panel.close()
