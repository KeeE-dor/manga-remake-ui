from test_ui import app, window
from PyQt6.QtGui import QShortcut


def test_removed_global_bindings_and_editor_space(window):
    assert not {'preview', 'export', 'match'} & window.controls.desktop.keys()
    assert window._app_shortcuts == []
    keys = [s.key().toString() for s in window.findChildren(QShortcut)]
    assert 'Ctrl+S' not in keys and 'Ctrl+M' not in keys
    space = window._ed_shortcuts['Space']
    assert space.key().toString() == 'Space'
    for index in (0, 2, 1, 0):
        window.stack.setCurrentIndex(index)
        assert space.isEnabled() == (index == 1)
    window._sync_mouse_shortcuts({'preview': 'MouseBack', 'export': 'F8', 'match': 'F9'})
    assert all(scope == 'editor' for scope, _ in window._mouse_shortcuts.values())
    window.controls.desktop['undo'].set_binding('Space')
    assert not window.controls._check_shortcuts()
    window.controls.desktop['undo'].set_binding('Ctrl+Z')
    window._settings_timer.stop()
