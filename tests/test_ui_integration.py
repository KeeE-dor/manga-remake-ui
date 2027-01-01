"""Exercise the actual UI worker with the modular plan and a trusted local plugin."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from manga_remake.domain.config import AlgorithmId
from manga_remake.pipeline.plan import BUILTINS
from manga_remake.pipeline.plugins import bind, enable
from manga_remake.ui.window import Window
from manga_remake.ui.worker_proc import RemoteWorkspace


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _wait(win: Window, timeout: float = 15.0) -> None:
    deadline = monotonic() + timeout
    while win.tasks.current or win.files.pending or win._settings_write is not None:
        win.tick()
        QTest.qWait(10)
        assert monotonic() < deadline, f"Timed out waiting for tasks={win.tasks.current} files={win.files.pending}"
    win.tick()
    QTest.qWait(10)


def _close_window(win: Window, app: QApplication) -> None:
    win.close()
    app.processEvents()


def test_default_ui_does_not_load_torch():
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    env.pop("MANGA_UI_WORKER_MODE", None)
    subprocess.run([sys.executable, "-c",
                    "import sys; from manga_remake.ui.window import Window; assert 'torch' not in sys.modules"],
                   check=True, env=env, timeout=30)


def test_worker_plugin_preview_in_process_mode(tmp_path, app, monkeypatch):
    monkeypatch.setenv("MANGA_UI_WORKER_MODE", "process")
    with patch.dict(BUILTINS._items):
        extensions = enable([Path(__file__).resolve().parents[1] / "examples/plugins/multiply"])
        win = Window(tmp_path / "settings.json", tmp_path, extensions=extensions)
        try:
            for field, name, value in zip(win.paths, ("base", "top", "out"), (10, 0, None)):
                folder = tmp_path / name
                folder.mkdir()
                field.setText(str(folder))
                if value is not None:
                    image = Image.new("RGB", (96, 80), (value,) * 3)
                    if name == "top":
                        image.paste((70, 70, 70), (3, 5, 10, 14))
                    image.save(folder / "001.png")
            win.show()
            win.match()
            _wait(win)
            assert isinstance(win.tasks.work, RemoteWorkspace)
            cfg = win.values()[0]
            cfg = replace(cfg, align=replace(cfg.align, algorithm_id=AlgorithmId.ALIGN_DIRECT_RESIZE),
                          mask=replace(cfg.mask, manual_mode=True, roma_refine=False, koharu_layout=False))
            cfg = bind(cfg, extensions)
            win.controls.apply_config(cfg)
            win.preview()
            _wait(win, timeout=30)
            assert win.canvas.doc is not None
            assert (win.canvas.doc.layers.top[5:14, 3:10] == 140).all()
            assert not win.canvas.doc.mask.any()
            assert win.tasks.work._client.spawn_count == 1
        finally:
            _close_window(win, app)
