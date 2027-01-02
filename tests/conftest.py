"""Shared test fixtures for headless Qt and fast Window lifecycle."""
from __future__ import annotations

import os
from pathlib import Path
from time import monotonic

from PIL import Image
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def wait_for(predicate, timeout: float = 8.0, msg: str = "") -> None:
    from PyQt6.QtTest import QTest

    deadline = monotonic() + timeout
    while not predicate():
        assert monotonic() < deadline, msg or "Timed out waiting for UI condition"
        QTest.qWait(10)


def close_window(win, app) -> None:
    from PyQt6.QtCore import QEvent

    win.clear_preview()
    for task, _, _ in list(win.saves.pending.values()):
        task.result(timeout=5)
    win.saves.poll(win.say)
    if win.tasks.current:
        win.tasks.cancel()
        wait_for(lambda: not win.tasks.current)
    win.close()
    for pool in (win.model.pool, win.tasks.pool, win.files.pool, win.saves.pool):
        pool.shutdown(wait=True)
    win.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.fixture(scope="session")
def app():
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(tmp_path: Path, app, monkeypatch):
    from manga_remake.ui.window import Window

    monkeypatch.setenv("MANGA_UI_WORKER_MODE", "inproc")
    raw, top, out = tmp_path / "base", tmp_path / "top", tmp_path / "out"
    for folder in (raw, top, out):
        folder.mkdir()
    for i in range(3):
        Image.new("RGB", (96, 120), (20 + i * 30, 50, 80)).save(raw / f"{i:03d}.png")
        Image.new("RGB", (96, 120), (25 + i * 30, 55, 85)).save(top / f"{i:03d}.png")
    win = Window(tmp_path / "config" / "settings.json", tmp_path)
    monkeypatch.setattr(win, "_restart_scores", lambda: None)
    for field, folder in zip(win.paths, (raw, top, out)):
        field.setText(str(folder))
    win.show()
    win.match()
    wait_for(lambda: not win.tasks.current and not win.files.pending)
    assert not win.last
    yield win
    close_window(win, app)
