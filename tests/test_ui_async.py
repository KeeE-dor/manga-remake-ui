"""Deterministic event-driven UI tests. No performance thresholds or model downloads."""
from concurrent.futures import ThreadPoolExecutor
import os
from threading import Event, get_ident
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtCore import QEvent
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from manga_remake.domain.types import PageBusinessStatus, PageLayers
from manga_remake.ui import table
from manga_remake.ui.cache import Thumbnails
from manga_remake.ui.dispatch import Wakeup
from manga_remake.ui.window import Window
from tools.reference.perf_ui import make_pair


def wait_for(predicate):
    deadline = monotonic() + 5
    while not predicate():
        assert monotonic() < deadline
        QTest.qWait(2)


@pytest.fixture
def ui(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = Window(tmp_path / "config" / "settings.json", tmp_path)
    monkeypatch.setattr(table, "thumb", lambda *_: QImage(32, 32, QImage.Format.Format_RGB32))
    window.paths[2].setText(str(tmp_path))
    window.show()
    pairs = [make_pair(i) for i in range(4)]
    window.matched((pairs, [p.top for p in pairs]))
    wait_for(lambda: not window.files.pending)
    yield window
    window.close()
    for pool in (window.tasks.pool, window.model.pool, window.files.pool, window.saves.pool):
        pool.shutdown(wait=True)
    window.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_signal_coalesces_burst_and_discards_late_events(ui):
    thread = get_ident()
    calls = []
    wake = Wakeup(lambda: calls.append(get_ident()))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(wake.post, range(100)))
        assert not calls
        wait_for(lambda: len(calls) == 1)
        pool.submit(wake.post).result()
        wake.close()
        pool.submit(wake.post).result()
    QApplication.processEvents()
    assert calls == [thread]


def test_preview_no_timer_no_rescan_and_correct_thread(ui, monkeypatch):
    calls, resets, threads = [], [], []
    base = np.zeros((60, 50, 3), np.uint8)
    layers = PageLayers(base, 255-base, base[..., 0], None, base)
    result = SimpleNamespace(layers=layers, status=PageBusinessStatus.COMPLETED, reports=())
    from manga_remake.ui import window
    original = window.Document

    def build(*args):
        threads.append(get_ident())
        return original(*args)

    monkeypatch.setattr(window, "Document", build)
    monkeypatch.setattr(table, "scan_projects", lambda *args: calls.append(1) or set())
    monkeypatch.setattr("manga_remake.application.workflow.Workspace.render", lambda *args: result)
    ui.editor_queue_model.modelReset.connect(lambda: resets.append(True))
    for step in (1, 1, -1):
        ui._select_source_row(ui.current() + step)
        ui.preview()
        ui.timer.stop()
        wait_for(lambda: not ui.tasks.current)
        assert ui.canvas.doc.raw.page_id == ui.pairs.rows[ui.current()].raw.page_id
    assert len(threads) == 3 and get_ident() not in threads
    assert not calls and not resets and not ui.timer.isActive()


def test_obsolete_directory_cannot_replace_new_index(ui, tmp_path, monkeypatch):
    started, release = Event(), Event()
    ids = [row.raw.page_id for row in ui.pairs.rows]
    main = get_ident()

    def scan(root, pages, stop):
        assert get_ident() != main
        if root.name == "slow":
            started.set()
            assert release.wait(4)
            return {ids[0]}
        return {ids[1]}

    monkeypatch.setattr(table, "scan_projects", scan)
    ui.paths[2].setText(str(tmp_path / "slow"))
    assert started.wait(2)
    old = ui.files.pending["project_index"][0]
    try:
        ui.paths[2].setText(str(tmp_path / "fast"))
        wait_for(lambda: ui.editor_queue_model._saved_ids == {ids[1]})
    finally:
        release.set()
    old.result(timeout=3)
    QTest.qWait(10)
    assert ui.editor_queue_model._saved_ids == {ids[1]}
    ui.paths[2].clear()
    assert not ui.editor_queue_model._saved_ids


def test_index_current_legacy_and_session_updates(ui, tmp_path):
    for rel in ("remake/remake_projects/0.mrp", "remake_projects/1.mrp"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True)
        path.touch()
    queue = ui.editor_queue_model
    queue.reindex()
    ui.saved_pages.add(ui.pairs.rows[2].raw.page_id)
    wait_for(lambda: not ui.files.pending)
    assert [queue.index(i).data(table.ROLE_QUEUE_STATUS)[1] for i in range(4)] == [
        "high", "high", "high", "pending"]
    queue.set_descending(True)
    assert queue.row_for_source(0) == 3 and queue.source_row(3) == 0
    ui.invalidate()
    assert not queue._saved_ids and not queue.rowCount()


def test_save_and_thumbnails_wake_without_active_pipeline(ui, monkeypatch):
    from manga_remake.editor import Document
    from manga_remake.editor.saves import Save
    base = np.zeros((60, 50, 3), np.uint8)
    doc = Document(PageLayers(base, 255-base, base[..., 0], None, base), ui.pairs.rows[0].raw)
    doc.paint((2, 3), (5, 6), 3, 255)
    doc.finish()
    monkeypatch.setattr(Save, "write", lambda job, token: job.target)
    ui.saves.submit(doc, ui.prefs.path.with_suffix(".mrp"))
    ui.model.thumbnail(doc.raw)
    wait_for(lambda: not ui.saves.pending and not ui.model.pending)
    assert not doc.dirty and ui.model.thumbnail(doc.raw) is not None
    assert not ui.timer.isActive()


def test_cache_clear_does_not_restore_inflight_decode(tmp_path, ui):
    cache = Thumbnails(tmp_path / "other")
    page = ui.pairs.rows[0].raw

    def decode(*args):
        cache.clear()
        return QImage(12, 12, QImage.Format.Format_RGB32)

    with ThreadPoolExecutor(1) as pool:
        assert not pool.submit(cache.lookup, page, 12, decode).result().isNull()
    with cache.open() as db:
        assert db.execute("SELECT count(*) FROM thumbnails").fetchone()[0] == 0


def test_drag_rejects_file_and_accepts_directory_async(ui, tmp_path):
    file = tmp_path / "test.txt"
    file.touch()
    card = ui.sidebar.folder_cards[0]
    card.folderDropped.emit(str(file))
    wait_for(lambda: not ui.files.pending)
    assert not ui.paths[0].text()
    card.folderDropped.emit(str(tmp_path))
    wait_for(lambda: ui.paths[0].text() == str(tmp_path))


def test_rejected_queued_export_does_not_stall_next(ui, monkeypatch):
    cfg, _, paths = ui.values()
    seen = []
    monkeypatch.setattr("manga_remake.ui.window.preflight", lambda *a, **kw: [])
    monkeypatch.setattr(ui, "confirm", lambda planned, **kwargs: seen.append(planned))
    ui.queue.append(((), paths, None, {}, None))
    ui.queue.append(((), paths, cfg, {}, None))
    ui.start_next()
    wait_for(lambda: seen)
    assert not ui.queue and not ui.tasks.current


def test_close_drops_late_file_completion(ui):
    started, release = Event(), Event()
    calls = []

    def slow(stop):
        started.set()
        assert release.wait(3)
        return 1

    ui.files.submit("late", slow, calls.append)
    assert started.wait(2)
    try:
        assert ui.close()
    finally:
        release.set()
    ui.files.pool.shutdown(wait=True)
    QApplication.processEvents()
    assert not calls
