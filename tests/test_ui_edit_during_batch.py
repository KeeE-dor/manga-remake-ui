"""Tests for concurrent browsing, editing, and saving while a batch remake is running."""
from __future__ import annotations

import os
from pathlib import Path
from threading import Event
from time import monotonic

import numpy as np
from PIL import Image
import pytest
from PyQt6.QtCore import QEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from manga_remake.application import batch
from manga_remake.domain.types import PageBusinessStatus, PageLayers, PageOutcome, VersionGuard
from manga_remake.storage.files import open_project, project_path
from manga_remake.ui import table
from manga_remake.ui.window import Window


def _wait(predicate, timeout: float = 8.0, msg: str = ""):
    deadline = monotonic() + timeout
    while not predicate():
        assert monotonic() < deadline, msg or "Timed out waiting for condition"
        QTest.qWait(10)


@pytest.fixture
def book3(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    win = Window(tmp_path / "config" / "settings.json", tmp_path)
    for field, name in zip(win.paths, ("base", "top", "out")):
        folder = tmp_path / name
        folder.mkdir()
        if name != "out":
            for i in range(3):
                Image.new("RGB", (96, 120), (20 + i * 30, 50, 80)).save(folder / f"{i:03d}.png")
        field.setText(str(folder))
    win.show()
    win.match()
    _wait(lambda: not win.tasks.current and not win.files.pending)
    assert not win.last
    yield win
    win.clear_preview()
    _wait(lambda: not win.saves.pending)
    win.close()
    for pool in (win.model.pool, win.tasks.pool, win.files.pool, win.saves.pool):
        pool.shutdown(wait=True)
    win.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def _fake_outcome(pair, *, mask_val: int = 0) -> PageOutcome:
    base = np.asarray(Image.open(pair.raw.path))
    mask = np.full(base.shape[:2], mask_val, np.uint8)
    layers = PageLayers(base, 255 - base, mask, None, base)
    return PageOutcome(
        pair.raw.page_id,
        PageBusinessStatus.COMPLETED,
        VersionGuard("batch", 1, 0),
        (),
        layers,
    )


def _start_gated_batch(win: Window):
    """Start a 3-page batch where page 0 completes on disk and page 2 blocks on an Event."""
    p0, p1, p2 = (row.raw.page_id for row in win.pairs.rows)
    p2_entered, p2_release = Event(), Event()

    def gated_render_inputs(pair, _token, _inputs):
        if pair.raw.page_id == p2:
            p2_entered.set()
            assert p2_release.wait(8)
        return _fake_outcome(pair, mask_val=0)

    win.tasks.work.render_inputs = gated_render_inputs
    win.decide = lambda *a: "fail"
    win.export(True)
    _wait(p2_entered.is_set, msg=f"Batch did not reach page 2: {win.message}")
    # Page 0 is settled before page 2 starts render_inputs in Flow.run.
    _wait(lambda: p0 in win.saved_pages, msg="Page 0 did not settle live via on_page_done")
    assert win.tasks.current is not None and win.tasks.current[0] == "export"
    return (p0, p1, p2), p2_release


def test_edit_and_save_completed_page_during_running_batch(book3: Window):
    win = book3
    (p0, _p1, _p2), release = _start_gated_batch(win)
    try:
        # Live queue status updated without directory rescan.
        assert p0 in win.editor_queue_model._saved_ids
        assert win.editor_queue_model.index(0).data(table.ROLE_QUEUE_STATUS)[1] == "high"

        # Open completed page 0 via preview(browse=True) while batch is still blocked on page 2.
        win._select_source_row(0)
        win.preview(browse=True)
        _wait(lambda: win.canvas.doc is not None and not win.files.pending)
        assert win.stack.currentIndex() == 1
        assert win.canvas.doc.raw.page_id == p0
        assert win._is_batch_running()

        # Paint, undo, paint again, and save directly to the existing MRP via ed_save_btn.
        doc = win.canvas.doc
        doc.paint((20, 20), (40, 20), 6, 255)
        doc.finish()
        assert doc.mask[20, 30] == 255
        win.canvas.history(False)
        assert doc.mask[20, 30] == 0
        doc.paint((25, 35), (45, 35), 6, 255)
        doc.finish()
        assert doc.dirty

        win.ed_save_btn.click()
        _wait(lambda: not win.saves.pending and not doc.dirty)
        assert not win.saves.failed
        assert not win.last

        mrp_path = project_path(Path(win.paths[2].text()), win.pairs.rows[0].raw)
        png_path = Path(win.paths[2].text()) / "remake" / "remake_output" / "000.png"
        assert mrp_path.is_file()
        assert png_path.is_file()
        saved_layers = open_project(mrp_path)[1]
        assert saved_layers.edit_version > 0
        assert saved_layers.mask[35, 35] == 255
        exported_rgb = np.asarray(Image.open(png_path).convert("RGB"))
        np.testing.assert_array_equal(exported_rgb[35, 35], doc.composite[35, 35])
        assert tuple(exported_rgb[35, 35]) == (235, 205, 175)
        assert win._is_batch_running()
    finally:
        release.set()
        _wait(lambda: not win.tasks.current)
    assert win.result and win.result["ok"] is True


def test_open_unremade_page_waits_and_auto_loads_on_page_done(book3: Window):
    win = book3
    (_p0, _p1, p2), release = _start_gated_batch(win)
    try:
        # Select page 2 which has not finished yet and browse to it in Editor.
        win._select_source_row(2)
        win.preview(browse=True)
        _wait(lambda: not win.files.pending)
        assert win.stack.currentIndex() == 1
        assert win.canvas.doc is None
        assert win._waiting_batch_page_id == p2
        assert "尚未重嵌" in win.message or "not remade" in win.message.lower()
        assert not win.last

        # Unblock page 2; on_page_done must auto-load page 2 into the Editor.
        release.set()
        _wait(lambda: win.canvas.doc is not None and not win.tasks.current and not win.files.pending)
        assert win.canvas.doc.raw.page_id == p2
        assert win._waiting_batch_page_id is None
    finally:
        release.set()
        _wait(lambda: not win.tasks.current)


def test_reopen_mrp_and_explicit_remake_guard_during_batch(book3: Window, tmp_path: Path):
    win = book3
    # Pre-create a standalone MRP outside the current batch output for reopen().
    pair0 = win.pairs.rows[0]
    work = win.tasks.work
    work.runner.config = win.values()[0]
    work.render = lambda pair, _tok: _fake_outcome(pair, mask_val=128)
    job, = batch.preflight(work, [pair0], tmp_path / "external_out")
    assert batch.execute(work, [job])["ok"]
    external_mrp = job.paths["project"]

    (_p0, _p1, _p2), release = _start_gated_batch(win)
    try:
        # Switching to Editor tab auto-opens a completed page when doc is None.
        win._select_source_row(2)
        win.stack.setCurrentIndex(1)
        _wait(lambda: win.canvas.doc is not None and not win.files.pending)
        assert win.canvas.doc.raw.page_id == _p0

        # Explicit single-page remake is blocked gracefully with a clear message without disrupting batch.
        win.ed_remake_btn.click()
        assert win._is_batch_running()
        assert "批量重制进行中" in win.message or "batch running" in win.message.lower()
        assert not win.last

        # reopen(existing_mrp) loads via FileJobs during active batch without Tasks.submit rejection.
        win.reopen(external_mrp)
        _wait(lambda: win.inspecting and win.canvas.doc is not None and not win.files.pending)
        assert win.inspecting is True
        assert win.stack.currentIndex() == 1
        assert win.canvas.doc.mask[10, 10] == 128
        assert win._is_batch_running()
        assert not win.last
    finally:
        release.set()
        _wait(lambda: not win.tasks.current)


def test_batch_finish_preserves_dirty_editor_doc_and_config_switch_open(book3: Window):
    win = book3
    (p0, _p1, _p2), release = _start_gated_batch(win)
    try:
        # Change mask coverage during batch so active config differs from batch_cfg.
        cov = win.controls.fields["mask", "mask_coverage"]
        cov.setCurrentIndex(1 if cov.currentIndex() == 0 else 0)

        # Page 0 still opens cleanly despite config change.
        win._select_source_row(0)
        win.preview(browse=True)
        _wait(lambda: win.canvas.doc is not None and not win.files.pending)
        doc = win.canvas.doc
        assert doc.raw.page_id == p0

        # Make dirty unsaved edits while batch finishes.
        doc.paint((15, 15), (30, 15), 5, 255)
        doc.finish()
        assert doc.dirty

        release.set()
        _wait(lambda: not win.tasks.current)
        assert win.result and win.result["ok"] is True
        assert win.canvas.doc is doc
        assert doc.dirty is True
        assert doc.mask[15, 20] == 255
    finally:
        release.set()
        _wait(lambda: not win.tasks.current)


@pytest.mark.parametrize("stop", [True, False])
def test_browse_previous_project_during_overwrite(book3, tmp_path, stop):
    win = book3
    work = win.tasks.work
    pair = win.pairs.rows[2]
    work.runner.config = win.values()[0]
    work.render = lambda page, token: _fake_outcome(page, mask_val=128)
    job, = batch.preflight(work, [pair], tmp_path / "out")
    assert batch.execute(work, [job])["ok"]
    field = win.controls.fields["mask", "mask_coverage"]
    field.setCurrentIndex(1 - field.currentIndex())
    win.controls.fields["output", "overwrite_existing_remake"].setChecked(True)
    entered, release = Event(), Event()

    def render(page, token, inputs):
        if page == pair:
            entered.set()
            assert release.wait(8)
        return _fake_outcome(page)

    work.render_inputs = render
    win.export(True)
    try:
        _wait(entered.is_set)
        win._select_source_row(2)
        win.preview(browse=True)
        _wait(lambda: not win.files.pending)
        assert win.canvas.doc is not None and win.canvas.doc.mask[0, 0] == 128
        if stop:
            win.tasks.cancel()
    finally:
        release.set()
        _wait(lambda: not win.tasks.current and not win.files.pending)
    assert win.canvas.doc.mask[0, 0] == (128 if stop else 0)
    win.clear_preview()
    win.pages.discard(pair.raw.page_id)
    win.preview(browse=True)
    _wait(lambda: not win.tasks.current and not win.files.pending)
    assert not win.editor_queue_model.load_failed(pair)
    assert win.canvas.doc.mask[0, 0] == (128 if stop else 0)
    if stop:
        win.clear_preview()
        win.pages.discard(pair.raw.page_id)
        with job.paths["project"].open("ab") as stream:
            stream.write(b"changed")
        win.preview(browse=True)
        _wait(lambda: not win.tasks.current and not win.files.pending)
        assert win.canvas.doc is None and win.editor_queue_model.load_failed(pair)


def _edited_page(win):
    from manga_remake.editor import Document
    pair = win.pairs.rows[0]
    doc = Document(_fake_outcome(pair).layers, pair.raw, pair.top)
    win.canvas.attach(doc)
    doc.paint((15, 20), (30, 20), 5, 255)
    doc.finish()
    assert doc.dirty
    return pair, doc


def test_close_write_error_keeps_window_and_retry(book3, monkeypatch):
    win = book3
    pair, doc = _edited_page(win)
    original = batch.atomic

    def full_disk(path, *args, **kwargs):
        if path.suffix == ".mrp":
            raise OSError("disk full")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(batch, "atomic", full_disk)
    try:
        assert not win.close()
        assert win.isVisible() and doc.dirty and len(win.saves.failed) == 1
        monkeypatch.setattr(batch, "atomic", original)
        win.saves.retry()
        _wait(lambda: not win.saves.pending)
        assert not doc.dirty and not win.saves.failed
        saved = project_path(Path(win.paths[2].text()), pair.raw)
        assert open_project(saved)[1].mask[20, 20] == 255
        assert win.close()
    finally:
        win.saves.failed.clear()


def test_output_change_during_save_isolates_revision(book3, tmp_path, monkeypatch):
    from manga_remake.ui.window import _ReplaceSave
    win = book3
    pair, doc = _edited_page(win)
    pid = pair.raw.page_id
    old, new = tmp_path / "out", tmp_path / "new"
    entered, release = Event(), Event()
    original = _ReplaceSave.write

    def delayed(item, token):
        entered.set()
        assert release.wait(5)
        return original(item, token)

    monkeypatch.setattr(_ReplaceSave, "write", delayed)
    try:
        assert win._auto_save_on_page_switch(doc) and entered.wait(3)
        win.paths[2].setText(str(new))
        assert win._pending_save_page(pair, None) is None
    finally:
        release.set()
    _wait(lambda: not win.saves.pending)
    assert doc.dirty and pid not in win.saved_pages and pid not in win._batch_project_paths
    first = project_path(old, pair.raw)
    before = first.read_bytes()
    win._batch_project_paths[pid] = first  # A stale hint must also be rejected independently.
    doc.paint((15, 40), (30, 40), 5, 255)
    doc.finish()
    assert win._auto_save_on_page_switch(doc)
    _wait(lambda: not win.saves.pending)
    assert not win.saves.failed and not doc.dirty
    assert first.read_bytes() == before
    assert open_project(project_path(new, pair.raw))[1].mask[40, 20] == 255
    assert (new / "remake/remake_output/000.png").is_file()


@pytest.mark.parametrize("previous_edit", [False, True])
def test_autosave_reopens_and_preflights_without_conflict(book3, tmp_path, previous_edit):
    from manga_remake.storage.files import digest, read_json
    from manga_remake.ui.pages import browse_project, read_saved
    win, root = book3, tmp_path / "out"
    pair = win.pairs.rows[0]
    work = win.tasks.work
    cfg = work.runner.config = win.values()[0]
    work.render = lambda page, token: _fake_outcome(page)
    edits = {}
    if previous_edit:
        from manga_remake.editor import Document
        doc = Document(_fake_outcome(pair).layers, pair.raw, pair.top)
        doc.paint((10, 60), (20, 60), 4, 255)
        edits[pair.raw.page_id] = doc.freeze()
    job, = batch.preflight(work, [pair], root, edits=edits)
    assert batch.execute(work, [job])["ok"]
    args = pair, "test", cfg, root, win.tasks.models, lambda: False
    page, status = browse_project(*args)
    assert status == "mrp"
    win.canvas.attach(page.doc)
    for y in (20, 40):
        page.doc.paint((15, y), (30, y), 5, 255)
        page.doc.finish()
        assert win._auto_save_on_page_switch(page.doc)
        _wait(lambda: not win.saves.pending)
        assert not win.saves.failed and not page.doc.dirty
        record = read_json(job.paths["receipt"])
        assert record["complete"]
        for name in ("image", "project"):
            assert record["files"][name] == digest(job.paths[name])
        assert browse_project(*args)[1] == "mrp"
        assert read_saved(*args).doc.mask[y, 20] == 255
        assert batch.preflight(work, [pair], root)[0].status == "reused"
        edits = {pair.raw.page_id: page.doc.freeze()}
        assert batch.preflight(work, [pair], root, edits=edits)[0].status == "reused"
    with job.paths["project"].open("ab") as stream:
        stream.write(b"changed")
    assert browse_project(*args)[1] == "rejected"
    assert batch.preflight(work, [pair], root)[0].status == "conflict"


@pytest.mark.parametrize("action", ["auto", "save", "cancel", "discard"])
def test_match_list_switch_protects_edits(book3, tmp_path, monkeypatch, action):
    from unittest.mock import Mock
    from PyQt6.QtWidgets import QMessageBox

    win = book3
    win._select_source_row(0)
    pair, doc = _edited_page(win)
    win.identity = pair.raw.page_id
    win.stack.setCurrentIndex(0)
    win.controls.desktop["auto_save"].setChecked(action == "auto")
    buttons = QMessageBox.StandardButton
    ask = Mock(return_value={"save": buttons.Save, "discard": buttons.Discard}.get(action, buttons.Cancel))
    monkeypatch.setattr(QMessageBox, "question", ask)
    win.table.selectRow(1)
    _wait(lambda: not win.saves.pending)
    assert ask.call_count == int(action != "auto")
    assert win.current() == (0 if action == "cancel" else 1)
    path = project_path(tmp_path / "out", pair.raw)
    if action in ("auto", "save"):
        assert not doc.dirty and open_project(path)[1].mask[20, 20] == 255
    else:
        assert not path.exists()
    if action == "cancel":
        assert win.canvas.doc is doc and doc.dirty


@pytest.mark.parametrize("change", ["base", "top", "rematch"])
def test_cancel_input_change_keeps_document(book3, tmp_path, monkeypatch, change):
    from PyQt6.QtWidgets import QMessageBox

    win = book3
    win._select_source_row(0)
    pair, doc = _edited_page(win)
    win.identity = pair.raw.page_id
    win.controls.desktop["auto_save"].setChecked(False)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Cancel)
    before = [f.text() for f in win.paths]
    if change == "rematch":
        win.match()
    else:
        win.paths[int(change == "top")].setText(str(tmp_path / "other"))
    assert [f.text() for f in win.paths] == before
    assert not win.tasks.current and win.canvas.doc is doc and doc.dirty
    assert win.pairs.rows[0] == pair


@pytest.mark.parametrize("retry_before_poll", [False, True])
def test_retry_old_failure_cannot_replace_newer_revision(book3, tmp_path, monkeypatch, retry_before_poll):
    from manga_remake.editor.saves import Save

    win = book3
    _, doc = _edited_page(win)
    path = tmp_path / "edit.mrp"
    original = Save.write

    def fail(item, token):
        raise OSError("disk full")

    monkeypatch.setattr(Save, "write", fail)
    try:
        win.saves.submit(doc, path)
        _wait(lambda: not win.saves.pending)
        assert len(win.saves.failed) == 1
        monkeypatch.setattr(Save, "write", original)
        doc.paint((15, 40), (30, 40), 5, 255)
        win.saves.submit(doc, path)
        if retry_before_poll:
            win.saves.retry()
            assert len(win.saves.pending) == 1
        _wait(lambda: not win.saves.pending)
        win.saves.retry()
        _wait(lambda: not win.saves.pending)
        assert not win.saves.failed and not doc.dirty
        np.testing.assert_array_equal(open_project(path)[1].mask, doc.mask)
    finally:
        win.saves.failed.clear()


def _export_page(win, root):
    pair = win.pairs.rows[0]
    work = win.tasks.work
    work.runner.config = win.values()[0]
    work.render = lambda page, token: _fake_outcome(page)
    job, = batch.preflight(work, [pair], root)
    assert batch.execute(work, [job])["ok"]
    win._select_source_row(0)
    return job


@pytest.mark.parametrize("mode", ["EXPORT_IMAGE", "EXPORT_NATIVE_PSD", "EXPORT_LAYERED_DIR"])
def test_autosave_export_modes(book3, tmp_path, mode):
    from manga_remake.domain.config import AlgorithmId
    from manga_remake.storage.files import digest, read_json

    win, root = book3, tmp_path / "out"
    field = win.controls.fields["output", "exporter_id"]
    exporter = getattr(AlgorithmId, mode)
    field.setCurrentIndex(field.findData(exporter))
    assert win.values()[0].output.exporter_id == exporter
    job = _export_page(win, root)
    win.preview(browse=True)
    _wait(lambda: not win.tasks.current and not win.files.pending)
    doc = win.canvas.doc
    try:
        for y in (20, 40):
            doc.paint((15, y), (30, y), 5, 255)
            doc.finish()
            assert win._auto_save_on_page_switch(doc)
            _wait(lambda: not win.saves.pending)
            assert not win.saves.failed and not doc.dirty
            record = read_json(job.paths["receipt"])
            assert record["files"] == {k: digest(p) for k, p in job.paths.items() if k != "receipt"}
            assert open_project(job.paths["project"])[1].mask[y, 20] == 255
            assert batch.preflight(win.tasks.work, [job.pair], root)[0].status == "reused"
            if "mask.png" in job.paths:
                assert Image.open(job.paths["mask.png"]).getpixel((20, y)) == 255
    finally:
        win.saves.failed.clear()


@pytest.mark.parametrize("during", ["none", "paint", "reopen"])
def test_manual_save_confirms_only_submitted_document_and_revision(book3, tmp_path, during, monkeypatch):
    win = book3
    win._select_source_row(0)
    pair, doc = _edited_page(win)
    win.identity = pair.raw.page_id
    submitted = doc.version
    win.stack.setCurrentIndex(1)
    win.preview_key = win.preview_signature(pair, win.values()[0])
    record = win._record_export_outcomes

    def before_confirmation(*args, **kwargs):
        nonlocal doc
        if during == "paint":
            doc.paint((15, 40), (30, 40), 5, 255)
            doc.finish()
        elif during == "reopen":
            _, doc = _edited_page(win)
        return record(*args, **kwargs)

    monkeypatch.setattr(win, "_record_export_outcomes", before_confirmation)
    win.export()
    _wait(lambda: not win.tasks.current and not win.files.pending)
    assert win.result and win.result["ok"], win.result
    saved = open_project(project_path(tmp_path / "out", pair.raw))[1]
    assert saved.mask[20, 20] == 255 and saved.mask[40, 20] == 0
    assert doc.dirty == (during != "none")
    assert doc.saved == (0 if during == "reopen" else submitted)


def test_browse_retains_review_reason(book3, tmp_path):
    win = book3
    job = _export_page(win, tmp_path / "out")
    pid = job.pair.raw.page_id
    win.editor_queue_model.mark_saved(pid, review_reason="alignment")
    win.preview(browse=True)
    _wait(lambda: not win.tasks.current and not win.files.pending)
    assert win.canvas.doc is not None and not win.canvas.doc.dirty
    assert win.editor_queue_model._review_reasons[pid] == "alignment"


def test_layered_autosave_adds_mask_to_full_top(book3, tmp_path):
    from dataclasses import replace
    from manga_remake.domain.config import AlgorithmId
    from manga_remake.storage.files import digest, read_json

    win, root = book3, tmp_path / "out"
    field = win.controls.fields["output", "exporter_id"]
    field.setCurrentIndex(field.findData(AlgorithmId.EXPORT_LAYERED_DIR))
    field = win.controls.fields["mask", "model_id"]
    field.setCurrentIndex(field.findData(AlgorithmId.MASK_FULL_TOP))
    pair = win.pairs.rows[0]
    work = win.tasks.work
    work.runner.config = win.values()[0]

    def render(page, token):
        result = _fake_outcome(page)
        return replace(result, layers=replace(result.layers, mask=None))

    work.render = render
    job, = batch.preflight(work, [pair], root)
    assert "mask.png" not in job.paths
    assert batch.execute(work, [job])["ok"]
    win._select_source_row(0)
    win.preview(browse=True)
    _wait(lambda: not win.tasks.current and not win.files.pending)
    doc = win.canvas.doc
    try:
        for y in (20, 40):
            doc.paint((15, y), (30, y), 5, 0)
            doc.finish()
            assert doc.dirty and win._auto_save_on_page_switch(doc)
            _wait(lambda: not win.saves.pending)
            assert not win.saves.failed and not doc.dirty
            record = read_json(job.paths["receipt"])
            mask = job.paths["manifest.json"].with_name("mask.png")
            assert record["files"]["mask.png"] == digest(mask)
            assert open_project(job.paths["project"])[1].mask[y, 20] == 0
    finally:
        win.saves.failed.clear()
