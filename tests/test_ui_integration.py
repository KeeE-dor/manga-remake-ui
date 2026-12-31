"""Exercise the actual UI worker with the modular plan and a trusted local plugin."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from threading import get_ident
from unittest.mock import patch

import numpy as np
from PIL import Image

from manga_remake.domain.config import AlgorithmId
from manga_remake.pipeline.manager import PresetStore
from manga_remake.pipeline.plan import BUILTINS
from manga_remake.pipeline.plugins import bind, enable
from manga_remake.ui.window import Window
from manga_remake.ui.worker_proc import RemoteWorkspace
from test_p13_pipeline_manager import _close_window, _wait, app


def test_default_ui_does_not_load_torch():
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    env.pop("MANGA_UI_WORKER_MODE", None)
    subprocess.run([sys.executable, "-c",
                    "import sys; from manga_remake.ui.window import Window; assert 'torch' not in sys.modules"],
                   check=True, env=env, timeout=30)


def test_worker_plugin_and_canvas_ab(tmp_path, app, monkeypatch):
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
            assert win.apply_pipeline_config(cfg, "manual")
            win.preview()
            _wait(win, timeout=30)
            pid = win.canvas.doc.raw.page_id
            assert win._last_page_outcome.page_id == pid
            assert win._page_reports[pid] and win._page_diagnostics[pid]
            assert not win.canvas.doc.mask.any()
            win.stack.setCurrentIndex(3)
            win.pipeline_ab_compare(None, bind(cfg, extensions), "canvas", "plugin")
            _wait(win, timeout=30)
            # Manual blank projects intentionally bypass mask.modify. Use an RGB
            # filter so a real plugin must run even without model weights.
            tab = win.pipeline_panel._ab_tab
            a, b = tab._outcome_a.layers, tab._outcome_b.layers
            assert np.count_nonzero((a.top != b.top).any(axis=2)) == 63
            assert (b.top[5:14, 3:10] == 140).all()
            np.testing.assert_array_equal(win.canvas.doc.layers.top, a.top)
            assert tab._comparison.mask_diff_px == 0
            assert not win.canvas.doc.mask.any()
            assert win.tasks.work._client.spawn_count == 1
        finally:
            _close_window(win, app)


def test_preset_scan_off_ui_thread_and_no_rescan_on_sync(tmp_path, app, monkeypatch):
    threads = []
    original = PresetStore.list_presets

    def scan(store):
        threads.append(get_ident())
        return original(store)

    monkeypatch.setattr(PresetStore, "list_presets", scan)
    win = Window(tmp_path / "settings.json", tmp_path)
    try:
        _wait(win)
        assert threads and get_ident() not in threads
        count = len(threads)
        win.sync_pipeline_panel()
        win.sync_pipeline_panel()
        _wait(win)
        assert len(threads) == count
    finally:
        _close_window(win, app)


def test_ab_preview_ignores_late_work(tmp_path, app, monkeypatch):
    from threading import Event
    from types import SimpleNamespace
    from time import monotonic
    from PyQt6.QtTest import QTest
    from manga_remake.ui.pipeline_panel import _ABCompareTab

    def until(predicate):
        end = monotonic() + 5
        while not predicate():
            assert monotonic() < end
            QTest.qWait(5)

    win = Window(tmp_path / "settings.json", tmp_path)
    tab = win.pipeline_panel._ab_tab
    entered, release = Event(), Event()
    threads = []

    def compose(a, b, mode, overlay):
        threads.append(get_ident())
        if mode == "a":
            entered.set()
            assert release.wait(5)
        return np.full((200, 300, 3), 20 if mode == "a" else 90, np.uint8)

    monkeypatch.setattr(_ABCompareTab, "_compose_preview_rgb", staticmethod(compose))
    try:
        layers = SimpleNamespace(base=np.zeros((200, 300, 3), np.uint8))
        tab._outcome_a = tab._outcome_b = SimpleNamespace(layers=layers)
        tab.set_preview_mode("a")
        until(entered.is_set)
        old = tab._preview_jobs.pending["ab_preview"][0]
        tab.set_preview_mode("diff")
        tab.set_preview_mode("b")
        until(lambda: not tab.preview_label.pixmap().isNull())
        release.set()
        until(old.done)
        app.processEvents()
        assert tab.preview_label.pixmap().toImage().pixelColor(0, 0).red() == 90
        assert len(threads) == 2 and get_ident() not in threads
        tab.set_preview_mode("a")
        tab.clear_result()
        QTest.qWait(40)
        assert tab.preview_label.pixmap().isNull() and not tab._preview_jobs.pending
    finally:
        release.set()
        _close_window(win, app)
