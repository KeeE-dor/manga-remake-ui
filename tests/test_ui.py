"""Focused desktop UI smoke & regression tests."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from threading import Event

import numpy as np
from PIL import Image
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QShortcut
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QMessageBox, QPushButton

from manga_remake.domain.config import ConfigV2
from manga_remake.domain.types import PageBusinessStatus, PageLayers, PageOutcome, VersionGuard
from manga_remake.storage.files import open_project, project_path
from manga_remake.ui.model import PathCache, Preferences, existing_dir
from manga_remake.ui.status_bar import format_eta
from manga_remake.ui.window import Window

from conftest import close_window, wait_for


def _fake_outcome(pair, *, rgb_fill: tuple[int, int, int] = (20, 40, 60), mask_val: int = 0) -> PageOutcome:
    base = np.asarray(Image.open(pair.raw.path))
    flat = np.empty_like(base)
    flat[...] = rgb_fill
    mask = np.full(base.shape[:2], mask_val, np.uint8)
    layers = PageLayers(base, 255 - base, mask, None, flat)
    return PageOutcome(pair.raw.page_id, PageBusinessStatus.COMPLETED, VersionGuard("test", 1, 0), (), layers)


def test_default_ui_does_not_load_torch():
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    env.pop("MANGA_UI_WORKER_MODE", None)
    subprocess.run(
        [sys.executable, "-c", "import sys; from manga_remake.ui.window import Window; assert 'torch' not in sys.modules"],
        check=True,
        env=env,
        timeout=30,
    )


def test_settings_tabs_obsolete_controls_and_roundtrip(window: Window):
    window.stack.setCurrentIndex(2)
    assert window.controls.stack.count() == 6
    for idx in range(6):
        window.controls.tab_bar._tabs[idx].click()
        assert window.controls.tab_bar.current_index() == idx
        assert window.controls.stack.currentIndex() == idx

    for key in ("small_text_enhancement", "tiled_inference", "tile_size", "tile_overlap", "mask_coverage", "apex_zoom_recheck"):
        assert ("mask", key) not in window.controls.fields
    for key in ("koharu_light", "koharu_percent"):
        assert ("resource", key) not in window.controls.fields
    assert window.controls.output_dir_label.isHidden()
    assert not any(b.text() in ("保存为 JSON", "打开工程") for b in window.controls.findChildren(QPushButton))

    window.controls.fields["mask", "mask_expand_px"].setValue(-3)
    window.controls.fields["output", "jpeg_quality"].setValue(88)
    cfg, _ui, _ = window.values()
    assert cfg.mask.mask_expand_px == -3
    assert cfg.output.jpeg_quality == 88

    window.remake_view.threshold_stepper.setValue(0.60)
    assert window.remake_view.threshold_stepper.value() == pytest.approx(0.60)
    window.remake_view.threshold_stepper.setValue(0.85)
    assert window.remake_view.threshold_stepper.value() == pytest.approx(0.85)


def test_reset_settings_restores_defaults_and_cancel_guard(window: Window, monkeypatch):
    paths = [p.text() for p in window.paths]
    window.controls.fields["mask", "mask_expand_px"].setValue(-9)
    window.controls.fields["output", "jpeg_quality"].setValue(37)
    window.controls.desktop["undo"].set_binding("F8")
    window.stack.setCurrentWidget(window.controls)
    window.controls.tab_bar.set_current_index(2)

    # Cancelling confirmation leaves settings untouched.
    before = window.values()[0]
    monkeypatch.setattr(window, "confirm_unsaved_edit_replacement", lambda _reason: False)
    window.controls.reset_btn.click()
    assert window.values()[0] == before

    # Confirming restores defaults while preserving live folders and active tab.
    monkeypatch.setattr(window, "confirm_unsaved_edit_replacement", lambda _reason: True)
    window.controls.reset_btn.click()
    cfg, ui, _ = window.values()
    assert cfg.mask == ConfigV2().mask
    assert cfg.output.jpeg_quality == ConfigV2().output.jpeg_quality
    assert ui["undo"] == "Ctrl+Z" and ui["theme"] == "dark" and ui["color"] == "coral"
    assert [p.text() for p in window.paths] == paths
    assert cfg.align == ConfigV2().align
    assert window._settings_timer.isActive()
    assert window.controls.stack.currentIndex() == 2
    window._settings_timer.stop()


def test_shortcut_scope_and_removed_global_bindings(window: Window):
    assert not {"preview", "export", "match"} & window.controls.desktop.keys()
    assert window._app_shortcuts == []
    keys = [s.key().toString() for s in window.findChildren(QShortcut)]
    assert "Ctrl+S" not in keys and "Ctrl+M" not in keys
    space = window._ed_shortcuts["Space"]
    for index in (0, 2, 1, 0):
        window.stack.setCurrentIndex(index)
        assert space.isEnabled() == (index == 1)
    window.controls.desktop["undo"].set_binding("Space")
    assert not window.controls._check_shortcuts()
    window.controls.desktop["undo"].set_binding("Ctrl+Z")
    window._settings_timer.stop()


def test_path_cache_persistence_and_corrupt_recovery(tmp_path: Path):
    parent = tmp_path / "Vol01"
    parent.mkdir()
    assert existing_dir(str(parent / "deleted" / "leaf")) == str(parent)
    assert existing_dir("") == ""

    cache_path = tmp_path / "config" / "last_paths.json"
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text("{bad json", encoding="utf-8")
    c = PathCache(cache_path)
    assert c.data == {}
    c.remember_folder("raw_dir", str(parent))
    c.remember_file("last_mrp_dir", str(parent / "001.mrp"))
    reloaded = PathCache(cache_path)
    assert reloaded.get("raw_dir") == str(parent)
    assert reloaded.get("last_mrp_dir") == str(parent)


def test_candidate_drawer_conflict_swap_and_transfer(window: Window):
    top0 = window.pairs.rows[0].top.page_id
    top1 = window.pairs.rows[1].top.page_id

    def click_candidate(target_id):
        for row_idx in range(window.choices.rowCount()):
            idx = window.choices.index(row_idx, 0)
            if idx.data(Qt.ItemDataRole.UserRole) == target_id:
                rect = window.listing.visualRect(idx)
                QTest.mouseClick(window.listing.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
                return
        raise AssertionError(f"Candidate {target_id} not found")

    window.table.selectRow(0)
    window.show_choices()
    QTest.qWait(15)
    click_candidate(top1)
    assert window.candidate._conflict_banner.isVisible()
    window.candidate._swap_btn.click()
    assert window.pairs.rows[0].top.page_id == top1
    assert window.pairs.rows[1].top.page_id == top0

    window.table.selectRow(0)
    window.show_choices()
    QTest.qWait(15)
    click_candidate(top0)
    window.candidate._transfer_btn.click()
    assert window.pairs.rows[0].top.page_id == top0
    assert window.pairs.rows[1].top is None


def test_overwrite_toggle_zero_modal_export_and_eta(window: Window, app, monkeypatch):
    assert format_eta(5, lambda c, _e: c) == "5秒"
    assert "分" in format_eta(125, lambda c, _e: c)

    monkeypatch.setattr(QMessageBox, "exec", lambda *_a, **_k: pytest.fail("Unexpected QMessageBox"))
    toggle = window.controls.fields["output", "overwrite_existing_remake"]
    assert toggle.isChecked() is False
    toggle.setChecked(True)
    window.save()
    wait_for(lambda: not window.tasks.current and window._settings_write is None)
    assert window._finish_settings_write()
    assert Preferences(window.prefs.path).cfg.output.overwrite_existing_remake is True

    reopened = Window(window.prefs.path, window.tasks.models)
    try:
        assert reopened.values()[0].output.overwrite_existing_remake is True
    finally:
        close_window(reopened, app)

    window.tasks.work.render_inputs = lambda pair, _tok, _inp: _fake_outcome(pair)
    window.export(True)
    wait_for(lambda: not window.tasks.current and not window.files.pending)
    assert window.result and window.result["ok"] is True


def test_batch_running_allows_browsing_editing_and_preserves_dirty_doc(window: Window):
    p0, _p1, p2 = (row.raw.page_id for row in window.pairs.rows)
    p2_entered, p2_release = Event(), Event()

    def gated_render(pair, _tok, _inp):
        if pair.raw.page_id == p2:
            p2_entered.set()
            assert p2_release.wait(8)
        return _fake_outcome(pair, mask_val=0)

    window.tasks.work.render_inputs = gated_render
    window.decide = lambda *_: "fail"
    window.export(True)
    try:
        wait_for(p2_entered.is_set)
        wait_for(lambda: p0 in window.saved_pages)
        assert window._is_batch_running()

        # Change a setting during batch; completed page 0 still opens & saves edits cleanly.
        exp = window.controls.fields["mask", "mask_expand_px"]
        exp.setValue(2 if exp.value() == 0 else 0)
        window._select_source_row(0)
        window.preview(browse=True)
        wait_for(lambda: window.canvas.doc is not None and not window.files.pending)
        doc = window.canvas.doc
        assert doc.raw.page_id == p0

        doc.paint((20, 20), (40, 20), 6, 255)
        doc.finish()
        assert doc.dirty
        window.ed_save_btn.click()
        wait_for(lambda: not window.saves.pending and not doc.dirty)
        saved_layers = open_project(project_path(Path(window.paths[2].text()), window.pairs.rows[0].raw))[1]
        assert saved_layers.mask[20, 30] == 255

        # Keep another unsaved edit while batch finishes.
        doc.paint((15, 35), (30, 35), 5, 255)
        doc.finish()
        p2_release.set()
        wait_for(lambda: not window.tasks.current)
        assert window.result and window.result["ok"] is True
        assert window.canvas.doc is doc and doc.dirty
    finally:
        p2_release.set()
        wait_for(lambda: not window.tasks.current)


def test_reopened_failed_snapshot_keeps_revision_and_dirty_state(window, tmp_path):
    from weakref import ref
    from manga_remake.editor import Document
    from manga_remake.editor.saves import Save

    pair = window.pairs.rows[0]
    doc = Document(_fake_outcome(pair).layers, pair.raw, pair.top)
    doc.paint((10, 20), (30, 20), 4, 255)
    doc.finish()
    dest = tmp_path / "retry.mrp"
    key = (doc.id, doc.version, dest)
    item = Save(ref(doc), doc.freeze(), pair.raw, pair.top, {}, dest)
    window.saves.failed[key] = item
    del doc
    try:
        assert item.owner() is None
        restored = window._pending_save_page(pair, None).doc
        assert restored.dirty and restored.id == key[0]
        assert item.owner() is restored
        restored.paint((10, 40), (30, 40), 4, 255)
        window.saves.submit(restored, dest)
        wait_for(lambda: not window.saves.pending)
        assert not restored.dirty and not window.saves.failed
        assert open_project(dest)[1].mask[40, 20] == 255
    finally:
        window.saves.failed.clear()


def test_editor_toolbar_single_row(window, app):
    window.stack.setCurrentIndex(1)
    bar = window.ed_toolbar
    buttons = (window.ed_ref_toggle_btn, window.ed_brush_btn, window.ed_brush_tune_btn,
               window.ed_opacity_btn,
               window.ed_mask_btn, window.ed_layer_btn, window.ed_remake_btn,
               window.ed_dual_btn, window.ed_zoom_reset_btn, window.ed_clear_mask_btn,
               window.ed_save_btn)
    for width in (800, 1200):
        window.resize(width, 700)
        app.processEvents()
        assert bar.height() == 48
        assert all(b.isVisible() and b.height() == 32 for b in buttons)
        assert len({b.y() for b in buttons}) == 1
        assert all(a.geometry().right() < b.x() for a, b in zip(buttons, buttons[1:]))
        assert buttons[-1].geometry().right() < bar.width()
        center = (window.ed_mask_btn.x() + window.ed_layer_btn.geometry().right()) / 2
        assert abs(center - bar.width() / 2) <= 1
    assert not window.ed_clear_mask_btn.text() and window.ed_clear_mask_btn.accessibleName()
    assert window.ed_save_btn.property("variant") == "primary"


def test_dual_canvas_alignment_when_sidebar_toggles(window, app):
    from manga_remake.editor import Document

    window.resize(1080, 840)
    window.stack.setCurrentIndex(1)
    pair = window.pairs.rows[0]
    window.canvas.attach(Document(_fake_outcome(pair).layers, pair.raw, pair.top))
    app.processEvents()
    for _ in range(2):
        rail = window.sidebar
        target = rail.COLLAPSED if rail.expanded else rail.EXPANDED
        rail.menu_btn.click()
        wait_for(lambda: rail.width() == target)
        app.processEvents()
        assert abs(window.ref_canvas.width() - window.canvas.width()) <= 1
        assert window.ref_canvas.height() == window.canvas.height()
        assert window.ed_ref_toggle_btn.isVisible()
    window.ed_dual_btn.click()
    assert not window.ed_ref_toggle_btn.isVisible()
    window.ed_dual_btn.click()
    app.processEvents()
    assert window.ed_ref_toggle_btn.isVisible()
    assert abs(window.ref_canvas.width() - window.canvas.width()) <= 1


def test_pairs_occupants_index_matches_linear_scan():
    from manga_remake.application.workflow import Pair
    from manga_remake.domain.types import MatchStatus, PageRef, PairDecision
    from manga_remake.ui.model import Pairs

    pages = [PageRef("raw", f"{i:03d}.png", f"{i:03d}", f"r{i}") for i in range(4)]
    tops = [PageRef("top", f"t{i:03d}.png", f"t{i:03d}", f"t{i}") for i in range(4)]
    rows = [
        Pair(p, t, PairDecision.auto(p.page_id, t.page_id, 0.9, status=MatchStatus.CONFIRMED))
        for p, t in zip(pages, tops, strict=True)
    ]
    book = Pairs()
    book.install(rows, tops)

    def linear(target, exclude_row=-1):
        if target is None:
            return []
        return [
            idx for idx, pair in enumerate(book.rows)
            if idx != exclude_row and pair.top and (
                pair.top.page_id == target
                or (isinstance(target, str) and target in (pair.top.page_id.relative_path, str(pair.top.page_id)))
            )
        ]

    def check_all():
        queries = [None, *(t.page_id for t in tops), *(t.page_id.relative_path for t in tops), *(str(t.page_id) for t in tops)]
        for q in queries:
            for ex in (-1, 0, 1, 2, 3):
                assert book.occupants(q, exclude_row=ex) == linear(q, ex)

    check_all()
    book.choose(0, "replace", tops[1].page_id, reuse=True)
    check_all()
    book.choose(2, "unpair")
    check_all()
    book.rows = book.simple_rows({0: 0.95, 1: 0.95, 2: 0.5, 3: 0.95}, 0.8)
    check_all()


def test_editor_queue_model_row_for_source_modes(window: Window):
    queue = window.editor_queue_model
    assert [queue.row_for_source(i) for i in range(3)] == [0, 1, 2]
    assert queue.row_for_source(99) == -1
    queue.set_descending(True)
    assert [queue.row_for_source(i) for i in range(3)] == [2, 1, 0]
    window.pairs.choose(1, "exclude")
    queue.set_filter("excluded")
    assert queue.row_for_source(1) == 0
    assert queue.row_for_source(0) == -1
    assert queue.row_for_source(2) == -1


def test_status_bar_set_running_dedup_and_palette_reset(window: Window, monkeypatch):
    from manga_remake.ui.theme import LIGHT_PALETTE

    bar = window.status_bar
    calls = []
    orig = bar._refresh_progress
    monkeypatch.setattr(bar, "_refresh_progress", lambda: (calls.append(1), orig())[1])

    bar.set_running(True, done=1, total=5, remaking=True, avg_sec=1.5, eta_sec=6.0)
    assert len(calls) == 1
    bar.set_running(True, done=1, total=5, remaking=True, avg_sec=1.5, eta_sec=6.0)
    assert len(calls) == 1
    bar.set_running(True, done=2, total=5, remaking=True, avg_sec=1.5, eta_sec=4.5)
    assert len(calls) == 2
    bar.apply_palette(LIGHT_PALETTE)
    assert len(calls) == 3
    bar.set_running(True, done=2, total=5, remaking=True, avg_sec=1.5, eta_sec=4.5)
    assert len(calls) == 4


def test_window_save_persists_path_cache_off_thread(window: Window, tmp_path: Path):
    new_raw = tmp_path / "new_raw"
    new_raw.mkdir()
    window.paths[0].setText(str(new_raw))
    window.save()
    assert window.path_cache.get("raw_dir") == str(new_raw)
    wait_for(lambda: window._settings_write is None)
    assert window._finish_settings_write()
    assert PathCache(window.path_cache.path).get("raw_dir") == str(new_raw)


def test_path_cache_stale_snapshot_cannot_overwrite_newer_folder(tmp_path: Path):
    dir_a = tmp_path / "book_a"
    dir_b = tmp_path / "book_b"
    dir_a.mkdir()
    dir_b.mkdir()
    cache_path = tmp_path / "last_paths.json"
    cache = PathCache(cache_path)
    cache.remember_folders({"raw_dir": str(dir_a)}, persist=False)
    rev1, text1 = cache.snapshot()

    cache.remember_folder("raw_dir", str(dir_b))
    assert cache.persist_snapshot(text1, rev=rev1) is False
    assert PathCache(cache_path).get("raw_dir") == str(dir_b)


def _click_destructive_box(monkeypatch):
    def fake_exec(box):
        for btn in box.buttons():
            if box.buttonRole(btn) == QMessageBox.ButtonRole.DestructiveRole:
                btn.click()
                return 0
        raise AssertionError("No destructive button found in QMessageBox")

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)


def test_leave_discards_multiple_failed_saves_and_closes(window: Window, tmp_path: Path, monkeypatch):
    from weakref import ref
    from manga_remake.editor import Document
    from manga_remake.editor.saves import Save

    p0, p1 = window.pairs.rows[0], window.pairs.rows[1]
    doc0 = Document(_fake_outcome(p0).layers, p0.raw, p0.top)
    doc1 = Document(_fake_outcome(p1).layers, p1.raw, p1.top)
    doc0.paint((10, 20), (30, 20), 4, 255)
    doc0.finish()
    doc1.paint((10, 20), (30, 20), 4, 255)
    doc1.finish()
    window.canvas.attach(doc0)
    k0 = (doc0.id, doc0.version, tmp_path / "f0.mrp")
    k1 = (doc1.id, doc1.version, tmp_path / "f1.mrp")
    window.saves.failed[k0] = Save(ref(doc0), doc0.freeze(), p0.raw, p0.top, {}, k0[2])
    window.saves.failed[k1] = Save(ref(doc1), doc1.freeze(), p1.raw, p1.top, {}, k1[2])
    window.sync_editor_chrome()
    assert not window.ed_failed_pill.isHidden()

    _click_destructive_box(monkeypatch)
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.StandardButton.Yes)
    try:
        assert window.leave() is True
        assert not window.saves.failed
        assert window.canvas.doc is None
        assert window.ed_failed_pill.isHidden() is True
    finally:
        window.saves.failed.clear()


def test_leave_cancels_when_user_declines_discard_all_failed_saves(window: Window, tmp_path: Path, monkeypatch):
    from weakref import ref
    from manga_remake.editor import Document
    from manga_remake.editor.saves import Save

    p0, p1 = window.pairs.rows[0], window.pairs.rows[1]
    doc0 = Document(_fake_outcome(p0).layers, p0.raw, p0.top)
    doc1 = Document(_fake_outcome(p1).layers, p1.raw, p1.top)
    doc0.paint((10, 20), (30, 20), 4, 255)
    doc0.finish()
    doc1.paint((10, 20), (30, 20), 4, 255)
    doc1.finish()
    k0 = (doc0.id, doc0.version, tmp_path / "f0.mrp")
    k1 = (doc1.id, doc1.version, tmp_path / "f1.mrp")
    window.saves.failed[k0] = Save(ref(doc0), doc0.freeze(), p0.raw, p0.top, {}, k0[2])
    window.saves.failed[k1] = Save(ref(doc1), doc1.freeze(), p1.raw, p1.top, {}, k1[2])

    _click_destructive_box(monkeypatch)
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.StandardButton.No)
    try:
        assert window.leave() is False
        assert set(window.saves.failed) == {k0, k1}
    finally:
        window.saves.failed.clear()


def test_leave_resolves_autosave_permission_error_in_same_close(window: Window, monkeypatch):
    from manga_remake.editor import Document
    from manga_remake.ui.window import _ReplaceSave

    pair = window.pairs.rows[0]
    doc = Document(_fake_outcome(pair).layers, pair.raw, pair.top)
    doc.paint((10, 20), (30, 20), 4, 255)
    doc.finish()
    window.canvas.attach(doc)
    window.controls.desktop["auto_save"].setChecked(True)

    def fail_write(_self, _token):
        raise PermissionError("read-only target")

    monkeypatch.setattr(_ReplaceSave, "write", fail_write)
    calls = []
    orig_resolve = window.resolve_failed_save
    monkeypatch.setattr(window, "resolve_failed_save", lambda: (calls.append(1), orig_resolve())[1])
    _click_destructive_box(monkeypatch)
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.StandardButton.Yes)
    try:
        assert window.leave() is True
        assert calls == [1]
        assert not window.saves.failed
        assert window.canvas.doc is None
    finally:
        window.saves.failed.clear()


def test_single_page_remake_survives_browsing_other_page_and_resumes_spinner(window: Window, monkeypatch):
    p0, p1 = window.pairs.rows[0].raw.page_id, window.pairs.rows[1].raw.page_id
    remake_started, remake_release = Event(), Event()

    def gated_render(pair, _token):
        if pair.raw.page_id == p0:
            remake_started.set()
            assert remake_release.wait(8)
        return _fake_outcome(pair, mask_val=128)

    monkeypatch.setattr(window.tasks.work, "render", gated_render)
    try:
        window.table.selectRow(0)
        window.preview()
        wait_for(remake_started.is_set)
        token = window.tasks.current[2]
        assert window._is_page_remaking() and window._remaking_page_id == p0

        window._browse_row(1)
        wait_for(lambda: not window.files.pending)
        assert not token.is_cancelled()
        assert window._is_page_remaking() and window._remaking_page_id == p0
        assert window.identity == p1
        assert window.ed_loading_spinner.isHidden()

        window._browse_row(0)
        assert window.identity == p0
        assert not window.ed_loading_spinner.isHidden()
        assert "重嵌中" in window.ed_empty_label.text()

        remake_release.set()
        wait_for(lambda: not window.tasks.current)
        assert window.canvas.doc is not None and window.canvas.doc.raw.page_id == p0
        assert window.canvas.doc.mask[0, 0] == 128
        assert not window._is_page_remaking()
        assert window.ed_loading_spinner.isHidden()
    finally:
        remake_release.set()
        wait_for(lambda: not window.tasks.current and not window.files.pending)


def test_single_page_remake_finishes_while_away_caches_result(window: Window, monkeypatch):
    p0, p1 = window.pairs.rows[0].raw.page_id, window.pairs.rows[1].raw.page_id
    remake_started, remake_release = Event(), Event()

    def gated_render(pair, _token):
        if pair.raw.page_id == p0:
            remake_started.set()
            assert remake_release.wait(8)
        return _fake_outcome(pair, mask_val=200)

    monkeypatch.setattr(window.tasks.work, "render", gated_render)
    try:
        window.table.selectRow(0)
        window.preview()
        wait_for(remake_started.is_set)

        window._browse_row(1)
        wait_for(lambda: not window.files.pending)
        assert window.identity == p1

        remake_release.set()
        wait_for(lambda: not window.tasks.current)
        assert window.identity == p1
        cached = window.pages.get(p0)
        assert cached is not None and cached.doc.mask[0, 0] == 200

        window._browse_row(0)
        wait_for(lambda: not window.tasks.current and not window.files.pending)
        assert window.canvas.doc is not None and window.canvas.doc.raw.page_id == p0
        assert window.canvas.doc.mask[0, 0] == 200
    finally:
        remake_release.set()
        wait_for(lambda: not window.tasks.current and not window.files.pending)


def test_single_page_remake_survives_tab_switch_and_selection_change(window: Window, monkeypatch):
    p0 = window.pairs.rows[0].raw.page_id
    remake_started, remake_release = Event(), Event()

    def gated_render(pair, _token):
        if pair.raw.page_id == p0:
            remake_started.set()
            assert remake_release.wait(8)
        return _fake_outcome(pair, mask_val=160)

    monkeypatch.setattr(window.tasks.work, "render", gated_render)
    try:
        window.table.selectRow(0)
        window.preview()
        wait_for(remake_started.is_set)
        token = window.tasks.current[2]

        window.stack.setCurrentIndex(0)
        window.table.selectRow(1)
        assert window.identity is None
        assert window._is_page_remaking() and not token.is_cancelled()

        window.stack.setCurrentIndex(1)
        assert window.identity == p0
        assert not window.ed_loading_spinner.isHidden()
        assert "重嵌中" in window.ed_empty_label.text()

        remake_release.set()
        wait_for(lambda: not window.tasks.current)
        assert window.canvas.doc is not None and window.canvas.doc.raw.page_id == p0
        assert window.canvas.doc.mask[0, 0] == 160
    finally:
        remake_release.set()
        wait_for(lambda: not window.tasks.current and not window.files.pending)


def test_single_page_remake_finishes_while_on_tab0_other_row_caches_result(window: Window, monkeypatch):
    p0 = window.pairs.rows[0].raw.page_id
    remake_started, remake_release = Event(), Event()

    def gated_render(pair, _token):
        if pair.raw.page_id == p0:
            remake_started.set()
            assert remake_release.wait(8)
        return _fake_outcome(pair, mask_val=190)

    monkeypatch.setattr(window.tasks.work, "render", gated_render)
    try:
        window.table.selectRow(0)
        window.preview()
        wait_for(remake_started.is_set)

        window.stack.setCurrentIndex(0)
        window.table.selectRow(1)
        assert window.identity is None

        remake_release.set()
        wait_for(lambda: not window.tasks.current)
        cached = window.pages.get(p0)
        assert cached is not None and cached.doc.mask[0, 0] == 190

        window._browse_row(0)
        wait_for(lambda: not window.tasks.current and not window.files.pending)
        assert window.canvas.doc is not None and window.canvas.doc.raw.page_id == p0
        assert window.canvas.doc.mask[0, 0] == 190
    finally:
        remake_release.set()
        wait_for(lambda: not window.tasks.current and not window.files.pending)


def test_consecutive_remakes_run_in_fifo_queue_with_loading_statuses(window: Window, monkeypatch):
    pids = [window.pairs.rows[i].raw.page_id for i in range(3)]
    events = {pid: (Event(), Event()) for pid in pids}
    masks = {pids[0]: 111, pids[1]: 122, pids[2]: 133}

    def gated_render(pair, _token):
        pid = pair.raw.page_id
        events[pid][0].set()
        assert events[pid][1].wait(8)
        return _fake_outcome(pair, mask_val=masks[pid])

    monkeypatch.setattr(window.tasks.work, "render", gated_render)
    try:
        window.table.selectRow(0)
        window.preview()
        wait_for(events[pids[0]][0].is_set)
        token0 = window.tasks.current[2]
        for row in (1, 2):
            window._browse_row(row)
            wait_for(lambda: not window.files.pending)
            window.preview()

        assert not token0.is_cancelled()
        assert [window._remake_queue_position(p) for p in pids] == [0, 1, 2]
        assert [window.editor_queue_model._queue_status(window.pairs.rows[i])[1] for i in range(3)] == [
            "loading", "loading", "loading",
        ]
        assert not window.ed_loading_spinner.isHidden() and "排队重嵌中" in window.ed_empty_label.text()

        window._browse_row(1)
        assert window.identity == pids[1]
        assert not window.ed_loading_spinner.isHidden() and "排队重嵌中" in window.ed_empty_label.text()

        events[pids[0]][1].set()
        wait_for(events[pids[1]][0].is_set)
        assert window.pages.get(pids[0]).doc.mask[0, 0] == 111
        assert (window._remake_queue_position(pids[1]), window._remake_queue_position(pids[2])) == (0, 1)
        assert "重嵌中" in window.ed_empty_label.text()

        events[pids[1]][1].set()
        wait_for(events[pids[2]][0].is_set)
        assert window.canvas.doc is not None and window.canvas.doc.raw.page_id == pids[1]
        assert window.canvas.doc.mask[0, 0] == 122
        assert window._remake_queue_position(pids[2]) == 0

        events[pids[2]][1].set()
        wait_for(lambda: not window.tasks.current and not window._remake_queue)
        assert window.pages.get(pids[2]).doc.mask[0, 0] == 133
        assert all(window.editor_queue_model._queue_status(window.pairs.rows[i])[1] != "loading" for i in range(3))
    finally:
        for _, rel in events.values():
            rel.set()
        wait_for(lambda: not window.tasks.current and not window.files.pending)


def test_duplicate_remake_click_does_not_enqueue_duplicate(window: Window, monkeypatch):
    p0, p1 = window.pairs.rows[0].raw.page_id, window.pairs.rows[1].raw.page_id
    events = {p0: (Event(), Event()), p1: (Event(), Event())}

    def gated_render(pair, _token):
        pid = pair.raw.page_id
        events[pid][0].set()
        assert events[pid][1].wait(8)
        return _fake_outcome(pair, mask_val=77)

    monkeypatch.setattr(window.tasks.work, "render", gated_render)
    try:
        window.table.selectRow(0)
        window.preview()
        wait_for(events[p0][0].is_set)
        window._browse_row(1)
        wait_for(lambda: not window.files.pending)
        window.preview()
        window.preview()
        assert len(window._remake_queue) == 1
        assert window._remake_queue_position(p1) == 1
    finally:
        for _, rel in events.values():
            rel.set()
        wait_for(lambda: not window.tasks.current and not window.files.pending)


def test_stop_batch_cancels_active_remake_and_clears_remake_queue(window: Window, monkeypatch):
    pids = [window.pairs.rows[i].raw.page_id for i in range(3)]
    events = {pid: (Event(), Event()) for pid in pids}

    def gated_render(pair, _token):
        pid = pair.raw.page_id
        events[pid][0].set()
        assert events[pid][1].wait(8)
        return _fake_outcome(pair, mask_val=88)

    monkeypatch.setattr(window.tasks.work, "render", gated_render)
    try:
        window.table.selectRow(0)
        window.preview()
        wait_for(events[pids[0]][0].is_set)
        for row in (1, 2):
            window._browse_row(row)
            wait_for(lambda: not window.files.pending)
            window.preview()
        assert len(window._remake_queue) == 2

        window._stop_batch()
        assert not window._remake_queue
        assert not window._is_page_remaking()
        assert window.ed_loading_spinner.isHidden()
        assert all(window.editor_queue_model._queue_status(window.pairs.rows[i])[1] != "loading" for i in range(3))

        events[pids[0]][1].set()
        wait_for(lambda: not window.tasks.current)
        assert not events[pids[1]][0].is_set() and not events[pids[2]][0].is_set()
    finally:
        for _, rel in events.values():
            rel.set()
        wait_for(lambda: not window.tasks.current and not window.files.pending)
