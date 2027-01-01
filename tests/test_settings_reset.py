from test_ui import app, window
from manga_remake.domain.config import ConfigV2
import pytest


@pytest.mark.parametrize('tab', range(6))
def test_reset_button_restores_settings_and_keeps_paths(window, monkeypatch, tab):
    paths = [p.text() for p in window.paths]
    window.controls.fields['mask', 'mask_expand_px'].setValue(-9)
    window.controls.fields['output', 'jpeg_quality'].setValue(37)
    window.controls.desktop['undo'].set_binding('F8')
    window.stack.setCurrentWidget(window.controls)
    window.controls.tab_bar.set_current_index(tab)
    monkeypatch.setattr(window, '_restart_scores', lambda: None)
    window.controls.reset_btn.click()
    cfg, ui, _ = window.values()
    assert cfg.mask == ConfigV2().mask
    assert cfg.output.jpeg_quality == ConfigV2().output.jpeg_quality
    assert cfg.align == ConfigV2().align
    assert ui['undo'] == 'Ctrl+Z'
    assert ui['theme'] == 'dark' and ui['color'] == 'coral'
    assert [p.text() for p in window.paths] == paths
    assert window.stack.currentWidget() is window.controls
    assert window.controls.stack.currentIndex() == tab
    assert window.controls.tab_bar._anim_pos == float(tab)
    assert window.anim_driver.anim.settings_tab.pos == float(tab)
    assert window._settings_timer.isActive()
    window._settings_timer.stop()


def test_reset_cancel_leaves_settings_unchanged(window, monkeypatch):
    window.controls.fields['mask', 'mask_expand_px'].setValue(-9)
    before = window.values()[0]
    monkeypatch.setattr(window, 'confirm_unsaved_edit_replacement', lambda reason: False)
    window.controls.reset_btn.click()
    assert window.values()[0] == before
    window._settings_timer.stop()
