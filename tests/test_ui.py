import os
from threading import Event
from time import monotonic

import pytest
from PIL import Image
from PyQt6.QtCore import QEvent, QPoint, Qt
from PyQt6.QtWidgets import QApplication
from PyQt6.QtTest import QTest
from PyQt6.QtGui import QKeySequence

from manga_remake.application.workflow import Workspace
from manga_remake.domain.config import ConfigV2
from manga_remake.domain.errors import EngineError
from manga_remake.ui.model import Pairs, Preferences
from manga_remake.ui.window import Window
from manga_remake.storage.files import digest
from tools.reference.cli_checks import fixture


@pytest.fixture(scope="session")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(tmp_path,app):
    raw, top = fixture(tmp_path)
    for directory in (raw, top):
        Image.new("RGB",(90,140),"white").save(directory/"002.png")
    w = Window(tmp_path/"config"/"settings.json",tmp_path)
    for field,path in zip(w.paths,(raw,top,tmp_path/"out")):
        field.setText(str(path))
    w.show()
    w.match()
    wait(w)
    yield w
    w.close()
    w.tasks.pool.shutdown(wait=True)
    w.model.pool.shutdown(wait=True)
    w.deleteLater()
    app.sendPostedEvents(None,QEvent.Type.DeferredDelete)
    app.processEvents()


def wait(window):
    stop = monotonic()+8
    while window.tasks.current:
        assert monotonic()<stop
        QTest.qWait(20)
    assert not window.last


def test_choices(tmp_path):
    raw,top = fixture(tmp_path)
    w = Workspace(ConfigV2(),tmp_path)
    m = Pairs()
    m.install(*w.match(raw,top,"name"))
    m.choose(0,"lock")
    assert m.rows[0].decision.locked
    m.choose(0,"unlock")
    assert not m.rows[0].decision.locked
    m.choose(0,"exclude")
    assert not m.rows[0].top and m.rows[0].decision.excluded
    m.install(*w.match(raw,top,"order",manual=m.pins))
    assert m.rows[0].decision.excluded
    w.close()


def test_occupied(window):
    m = window.pairs
    other = m.rows[1].top.page_id
    with pytest.raises(ValueError):
        m.choose(0,"replace",other)
    m.choose(0,"replace",other,reuse=True)
    assert m.rows[0].top is m.rows[1].top


def test_filter_and_epoch(window):
    window.find.setText("002")
    assert window.proxy.rowCount()==1
    window.table.selectRow(0)
    assert window.current()==1
    window.choose("lock")
    window.match()
    wait(window)
    assert window.pairs.rows[1].decision.locked
    epoch = window.model.epoch
    window.paths[0].setText("changed")
    QTest.qWait(110)
    assert window.model.epoch>epoch and not window.model.cache
    assert window.proxy.rowCount()==0 and not window.pairs.pins.snapshot()["locks"]


def test_settings_restart(window):
    fields = window.controls.desktop
    for key in ("language","zoom","color"):
        fields[key].setCurrentIndex(1)
    fields["match"].setKeySequence(QKeySequence("Ctrl+K"))
    window.controls.fields["output","conflict_policy"].setCurrentIndex(1)
    window.save()
    wait(window)
    reopened = Preferences(window.prefs.path)
    assert reopened.ui["match"]=="Ctrl+K"
    assert reopened.ui["language"]=="en" and reopened.ui["zoom"]==125 and reopened.ui["color"]=="iris"
    assert reopened.cfg.output.conflict_policy.value=="SaveNewVersion"
    assert reopened.cfg.matching.raw_dir==window.paths[0].text()


def test_bad_config(window):
    window.controls.fields["mask","tile_overlap"].setValue(1000)
    with pytest.raises(EngineError):
        window.values()
    window.save()
    assert not window.tasks.current and not window.prefs.path.exists()


def test_duplicate_keys(window):
    window.controls.desktop["preview"].setKeySequence(QKeySequence("Ctrl+S"))
    with pytest.raises(ValueError):
        window.values()


def test_import_copy(window,tmp_path):
    source = tmp_path/"legacy.json"
    source.write_text('{"jpeg_quality":82,"future":54}',encoding="utf8")
    before = digest(source)
    from manga_remake.storage.files import settings,read_json
    window.imported(settings(source))
    window.save()
    wait(window)
    assert digest(source)==before
    assert read_json(window.prefs.path)["future"]==54
    assert Preferences(window.prefs.path).cfg.output.jpeg_quality==82


def test_superseded_preview_and_busy(window):
    release = Event()
    started = Event()
    seen = []
    def job(w,t,n,u,p):
        started.set()
        release.wait(2)
        return "stale"
    window.submit("preview",job,seen.append)
    assert started.wait(1)
    prior = window.tasks.current
    window.match()
    assert window.tasks.current is prior
    window.submit("preview",lambda *a:"new",seen.append)
    release.set()
    wait(window)
    assert prior[2].is_cancelled() and seen==["new"]


def test_header_strategy_and_transport(window, monkeypatch):
    view = window.remake_view
    calls = []
    monkeypatch.setattr(window, 'match', lambda: calls.append(window.strategy.currentData()))
    assert window.strategy.isVisible()
    combo = window.strategy
    arrow = QPoint(combo.width() - 16, combo.height() // 2)
    assert combo.childAt(arrow) is None and combo.childAt(combo.rect().center()) is view.match_btn
    QTest.mouseClick(combo, Qt.MouseButton.LeftButton, pos=arrow)
    assert combo.view().isVisible() and not calls
    combo.hidePopup()
    for count, i in enumerate((0, 1, 2, 2)):
        window.strategy.setCurrentIndex(i)
        window.strategy.activated.emit(i)
        assert len(calls) == count
        QTest.mouseClick(view.match_btn, Qt.MouseButton.LeftButton)
        assert not combo.view().isVisible()
    assert calls == ['model', 'name', 'order', 'order']
    monkeypatch.setattr(window, 'export', calls.append)
    view.batch_btn.click()
    assert calls[-1] is True and view.stop_btn.isHidden()
    release = Event()
    window.submit('export', lambda *_: release.wait(3), lambda _: None)
    try:
        QApplication.processEvents()
        assert view.batch_btn.kind == 'pause' and view.stop_btn.isVisible()
        assert not view.strategy.isEnabled() and not view.rename_btn.isEnabled()
        assert view.stop_btn.parentWidget().width() >= 78
        view.batch_btn.click()
        assert window.flow.paused.is_set() and view.batch_btn.kind == 'play'
        view.batch_btn.click()
        assert not window.flow.paused.is_set() and view.batch_btn.kind == 'pause'
        view.stop_btn.click()
        assert window.tasks.current[2].is_cancelled()
    finally:
        release.set()
        wait(window)
    assert view.batch_btn.kind == 'play' and view.stop_btn.isHidden() and view.strategy.isEnabled()


def test_match_progress_cancel_restores_table(window):
    view = window.remake_view
    panel = view.match_progress
    assert window.tasks.match_progress == ('名字匹配', 2, 2, '002.png')
    started, release = Event(), Event()
    rows = window.pairs.rows

    def job(w, t, notify, ui, paths):
        notify('match:名字匹配:第003页.png', 3, 9)
        started.set()
        release.wait(3)

    window.submit('match', job, lambda _: None)
    try:
        assert started.wait(1)
        QApplication.processEvents()
        window._show_progress()
        assert panel.isVisible() and not window.table.isVisible()
        assert panel.progress.value() == 3 and panel.progress.maximum() == 9
        assert panel.detail.text() == '名字匹配 · 第003页.png'
        window.stop.click()
    finally:
        release.set()
        wait(window)
    assert not panel.isVisible() and window.table.isVisible()
    assert window.pairs.rows is rows and view.match_btn.isEnabled()


def test_header_rename(window, monkeypatch):
    from dataclasses import replace
    pair = window.pairs.rows[0]
    src = pair.top.path
    other = src.with_name('old-top' + src.suffix)
    src.rename(other)
    window.pairs.rows[0] = replace(pair, top=replace(pair.top, path=other))
    monkeypatch.setattr(window, '_confirm_top_rename', lambda plan: False)
    window.remake_view.rename_btn.click()
    assert other.exists() and not src.exists()
    monkeypatch.setattr(window, '_confirm_top_rename', lambda plan: True)
    window.remake_view.rename_btn.click()
    wait(window)
    assert src.exists() and not other.exists() and not window.pairs.rows


def test_cancel(window):
    seen = []
    window.submit("preview",lambda *a:1,seen.append)
    window.stop.click()
    wait(window)
    assert not seen and "取消" in window.message


def test_drawer_tracks_selection(window):
    window.show_choices()
    assert window.choices.rowCount()==2
    window.table.selectRow(1)
    assert window.listing.currentIndex().row()==1
    window.choose("replace")
    assert window.pairs.rows[1].decision.locked and window.candidate.isHidden()


def test_error_and_retry(window,tmp_path):
    window.reopen(tmp_path/"missing.mrp")
    with pytest.raises(AssertionError):
        wait(window)
    assert isinstance(window.last,FileNotFoundError)
    window.match()
    wait(window)
    assert len(window.pairs.rows)==2


@pytest.mark.parametrize("change", ["selection", "pair", "mask"])
def test_preview_cannot_export_other_selection_or_settings(window, change, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import numpy as np
    fake = SimpleNamespace(layers=SimpleNamespace(flattened=np.zeros((10,10,3),np.uint8)),
                           status=SimpleNamespace(value="completed"), reports=[])
    monkeypatch.setattr(window.tasks.work, "render", lambda *args:fake)
    confirm = Mock()
    window.confirm = confirm
    window.preview()
    wait(window)
    assert window.frame is not None
    window.export()
    wait(window)
    confirm.assert_called_once()
    window.stack.setCurrentIndex(0)
    if change == "selection":
        window.table.selectRow(1)
    elif change == "pair":
        from PyQt6.QtWidgets import QMessageBox
        monkeypatch.setattr(QMessageBox, "question", lambda *a:QMessageBox.StandardButton.Yes)
        window.show_choices()
        window.listing.setCurrentIndex(window.choices.index(1,0))
        window.choose("replace")
        assert window.pairs.rows[0].top == window.pairs.rows[1].top
    else:
        window.controls.fields["mask","mask_coverage"].setCurrentIndex(1)
    window.stack.setCurrentIndex(1)
    window.export()
    wait(window)
    assert window.frame is None and window.preview_key is None
    confirm.assert_called_once()


def test_gui_cli_modes_have_distinct_coverage(window):
    import numpy as np
    from manga_remake.__main__ import configured
    from manga_remake.domain.types import AlignResult
    from manga_remake.engines.mask import MaskEngine
    from manga_remake.pipeline import StageContext
    from tools.reference.synthetic_gen import build_synthetic_scenarios
    sample = build_synthetic_scenarios()["text_shift"]
    aligned = AlignResult(sample.top, np.ones(sample.base.shape[:2], bool),
                          "base_to_top_sampling", "identity", warped_prior=sample.prior)
    inputs = dict(base_rgb=sample.base, raw_layout=sample.raw_objs, translated=sample.top_objs,
                  align_result=aligned, detection_failure=None)
    def coverage(cfg):
        return MaskEngine().run(inputs, StageContext(cfg))["mask_result"].coverage_mask
    masks = []
    for i, name in enumerate(("text","bubble")):
        window.controls.fields["mask","mask_coverage"].setCurrentIndex(i)
        gui = coverage(window.values()[0])
        cli = coverage(configured(ConfigV2(), name, None))
        np.testing.assert_array_equal(gui, cli)
        masks.append(np.count_nonzero(gui))
    assert 0 < masks[0] < masks[1]


def _edited_preview(window):
    import numpy as np
    from types import SimpleNamespace
    from manga_remake.domain.types import PageLayers

    base = np.asarray(Image.open(window.pairs.rows[0].raw.path))
    layers = PageLayers(base, 255-base, np.zeros(base.shape[:2], np.uint8), None, base)
    result = SimpleNamespace(layers=layers, status=SimpleNamespace(value="completed"), reports=())
    window.tasks.work.render = lambda *args: result
    window.preview()
    wait(window)
    doc = window.canvas.doc
    doc.paint((10, 10), (50, 50), 4, 255)
    doc.finish()
    return doc


def test_retry_keeps_edited_mask_after_switch_and_rechecks_conflict(window):
    import numpy as np
    from pathlib import Path
    from unittest.mock import Mock
    from manga_remake.storage.files import open_project

    doc = _edited_preview(window)
    window.decide = lambda *args: "fail"
    window.export()
    wait(window)
    original = Path(window.result["rows"][0]["targets"][1])
    stamp = digest(original)
    doc.paint((50, 50), (60, 50), 4, 255)
    doc.finish()
    expected = doc.freeze()
    window.decide = lambda *args: "skip"
    window.export()
    wait(window)
    assert window.result["counts"] == {"conflict": 1}
    window.stack.setCurrentIndex(0)
    window.table.selectRow(1)
    window.tasks.work.render_inputs = Mock(side_effect=AssertionError("recomputed edited page"))
    window.decide = Mock(return_value="version")
    window.retry()
    wait(window)
    window.decide.assert_called_once()
    assert window.result["ok"] and not window.retry_batch and digest(original) == stamp
    project = Path(window.result["rows"][0]["targets"][1])
    assert project != original
    actual = open_project(project)[1]
    assert actual.edit_version and np.count_nonzero(actual.mask) > 0
    np.testing.assert_array_equal(expected.mask, actual.mask)
    np.testing.assert_array_equal(expected.flattened, actual.flattened)
    window.tasks.work.render_inputs.assert_not_called()


def test_editor_exports_current_only_even_when_list_has_multiple_selections(window):
    from PyQt6.QtCore import QItemSelectionModel
    flags = QItemSelectionModel.SelectionFlag
    window.table.selectionModel().select(window.proxy.index(1, 0), flags.Select | flags.Rows)
    assert len(window.table.selectionModel().selectedRows()) == 2
    doc = _edited_preview(window)
    seen = []
    window.decide = lambda summary, jobs, cfg: seen.append([j.pair.raw for j in jobs])
    window.export()
    wait(window)
    assert seen == [[doc.raw]]
    window.stack.setCurrentIndex(0)
    window.export()
    wait(window)
    assert len(seen[-1]) == 2
    for task, _, _ in list(window.saves.pending.values()):
        task.result(timeout=5)
    window.saves.poll(window.say)


def test_force_cpu_reaches_onnx_and_layout_options(tmp_path, monkeypatch):
    monkeypatch.setenv("MANGA_LAYOUT_FORCE_CPU", "1")
    work = Workspace(ConfigV2(), tmp_path)
    try:
        assert work.options["requested_device"] == "cpu"
        assert work.sessions().requested_device == "cpu"
    finally:
        work.close()


def test_live_theme_switch_and_palette(window, app):
    from manga_remake.ui.theme import DARK_PALETTE, LIGHT_PALETTE, get_palette

    assert window.palette.bg_app == DARK_PALETTE.bg_app
    window.controls.desktop["theme"].setCurrentIndex(1)
    window.controls.desktop["color"].setCurrentIndex(1)
    expected = get_palette("light", "iris")
    assert window.palette == expected
    assert window.palette.bg_app == LIGHT_PALETTE.bg_app
    assert window.sidebar._palette == expected
    assert window.remake_view._palette == expected
    assert window.controls._palette == expected

    window.save()
    wait(window)

    reopened = Window(window.prefs.path, window.tasks.models)
    try:
        reopened.show()
        assert reopened.palette == expected
        assert reopened.controls.desktop["theme"].currentData() == "light"
        assert reopened.controls.desktop["color"].currentData() == "iris"
    finally:
        reopened.close()
        reopened.tasks.pool.shutdown(wait=True)
        reopened.model.pool.shutdown(wait=True)
        reopened.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()


def test_remake_five_cols_sort_modes_and_thumb_sizes(window):
    from dataclasses import replace
    from pathlib import Path
    from manga_remake.ui.delegates import MatchRowDelegate

    assert window.model.columnCount() == 5

    raw_dir, top_dir = Path(window.paths[0].text()), Path(window.paths[1].text())
    for folder in (raw_dir, top_dir):
        Image.new("RGB", (90, 140), (180, 180, 180)).save(folder / "003.png")
    Image.new("RGB", (90, 140), (120, 120, 120)).save(raw_dir / "004.png")
    window.match()
    wait(window)
    assert len(window.pairs.rows) == 4

    def proxy_rows():
        return [window.proxy.mapToSource(window.proxy.index(r, 0)).row() for r in range(window.proxy.rowCount())]

    window.pairs.choose(2, "lock")
    for idx, score in ((0, 0.92), (1, 0.55)):
        pid = window.pairs.rows[idx].raw.page_id
        updated = replace(window.pairs.rows[idx], decision=replace(window.pairs.rows[idx].decision, score=score))
        window.pairs.auto[pid] = updated
        window.pairs.rows[idx] = updated
    window.refresh(0)

    sort_combo = window.remake_view.sort_combo
    sort_combo.setCurrentIndex(sort_combo.findData("page"))
    assert proxy_rows() == [0, 1, 2, 3]
    window.remake_view.sort_dir_btn.click()
    assert proxy_rows() == [3, 2, 1, 0]
    window.remake_view.sort_dir_btn.click()
    assert proxy_rows() == [0, 1, 2, 3]

    sort_combo.setCurrentIndex(sort_combo.findData("anomaly"))
    assert proxy_rows()[0] == 3

    sort_combo.setCurrentIndex(sort_combo.findData("locked"))
    assert proxy_rows()[0] == 2

    sort_combo.setCurrentIndex(sort_combo.findData("score"))
    assert proxy_rows() == [2, 3, 1, 0]
    window.remake_view.sort_dir_btn.click()
    assert proxy_rows()[:2] == [0, 1]

    assert window.table.verticalHeader().defaultSectionSize() == MatchRowDelegate.ROW_STD
    window.remake_view.thumb_size_btn.click()
    assert window.table.verticalHeader().defaultSectionSize() == MatchRowDelegate.ROW_LARGE
    window.remake_view.thumb_size_btn.click()
    assert window.table.verticalHeader().defaultSectionSize() == MatchRowDelegate.ROW_STD


def test_match_row_delegate_checkbox_and_actions(window):
    from PyQt6.QtCore import Qt
    from manga_remake.ui.delegates import MatchRowDelegate

    window.table.clearSelection()
    QTest.qWait(20)

    for view_row in (0, 1):
        cell_rect = window.table.visualRect(window.proxy.index(view_row, 0))
        chk_pt = MatchRowDelegate.checkbox_rect(cell_rect).center()
        QTest.mouseClick(window.table.viewport(), Qt.MouseButton.LeftButton, pos=chk_pt)
    assert len(window.table.selectionModel().selectedRows()) == 2
    assert window.remake_view.bulk_bar.isVisible()

    def click_row_action(src_row: int, target_key: str):
        p_idx = window.proxy.mapFromSource(window.model.index(src_row, 4))
        cell_rect = window.table.visualRect(p_idx)
        pair = window.pairs.rows[src_row]
        actions = MatchRowDelegate.action_buttons(pair, window.trx)
        btn_rect = next(rect for key, _label, rect in MatchRowDelegate.action_button_rects(cell_rect, actions) if key == target_key)
        QTest.mouseClick(window.table.viewport(), Qt.MouseButton.LeftButton, pos=btn_rect.center())

    click_row_action(0, "lock")
    assert window.pairs.rows[0].decision.locked

    click_row_action(0, "unlock")
    assert not window.pairs.rows[0].decision.locked

    click_row_action(0, "unpair")
    assert window.pairs.rows[0].top is None and not window.pairs.rows[0].decision.excluded

    click_row_action(0, "pair")
    assert window.candidate.isVisible()
    window.candidate.hide()

    click_row_action(0, "exclude")
    assert window.pairs.rows[0].decision.excluded

    click_row_action(0, "restore")
    assert not window.pairs.rows[0].decision.excluded and window.pairs.rows[0].top is not None


def test_candidate_drawer_swap_and_transfer(window):
    from PyQt6.QtCore import Qt

    top0 = window.pairs.rows[0].top.page_id
    top1 = window.pairs.rows[1].top.page_id

    def click_candidate_for(target_id):
        for row_idx in range(window.choices.rowCount()):
            idx = window.choices.index(row_idx, 0)
            if idx.data(Qt.ItemDataRole.UserRole) == target_id:
                rect = window.listing.visualRect(idx)
                QTest.mouseClick(window.listing.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
                return
        raise AssertionError(f"Candidate {target_id} not found")

    window.table.selectRow(0)
    window.show_choices()
    QTest.qWait(20)
    click_candidate_for(top1)
    assert window.candidate._conflict_banner.isVisible()
    assert window.candidate._swap_btn.isVisible()
    window.candidate._swap_btn.click()

    assert window.pairs.rows[0].top.page_id == top1
    assert window.pairs.rows[1].top.page_id == top0
    assert window.pairs.rows[0].decision.locked and window.pairs.rows[1].decision.locked
    assert window.candidate.isHidden()

    window.table.selectRow(0)
    window.show_choices()
    QTest.qWait(20)
    click_candidate_for(top0)
    assert window.candidate._conflict_banner.isVisible()
    window.candidate._transfer_btn.click()

    assert window.pairs.rows[0].top.page_id == top0
    assert window.pairs.rows[1].top is None
    assert window.candidate.isHidden()


def test_editor_dual_canvas_overlay_hardness_and_queue(window):
    from types import SimpleNamespace
    import numpy as np
    from PyQt6.QtCore import QPointF, Qt
    from manga_remake.domain.types import PageLayers

    def fake_render(pair, _token):
        base = np.asarray(Image.open(pair.raw.path))
        layers = PageLayers(base, 255 - base, np.zeros(base.shape[:2], np.uint8), None, base)
        return SimpleNamespace(layers=layers, status=SimpleNamespace(value="completed"), reports=())

    window.tasks.work.render = fake_render
    window.table.selectRow(0)
    window.preview()
    wait(window)

    assert window.ed_ref_pane.isVisible()
    assert window.ed_dual_btn.property("active") != "true"
    assert window.ed_brush_btn.property("active") != "true"

    window.ed_dual_btn.click()
    assert not window.ed_ref_pane.isVisible()
    window.ed_dual_btn.click()
    assert window.ed_ref_pane.isVisible()

    assert window.ref_canvas.mode == "base"
    window.ed_ref_toggle_btn.click()
    assert window.ref_canvas.mode == "top"
    window.ed_ref_toggle_btn.click()
    assert window.ref_canvas.mode == "base"

    center = QPointF(window.canvas.rect().center())
    window.canvas.magnify(center, 1.5, low=0.25, high=16.0)
    assert window.ref_canvas.zoom == pytest.approx(window.canvas.zoom)
    assert window.ref_canvas.offset == window.canvas.offset

    ref_start = window.ref_canvas.rect().center()
    ref_end = ref_start + QPointF(18, -12).toPoint()
    QTest.mousePress(window.ref_canvas, Qt.MouseButton.LeftButton, pos=ref_start)
    QTest.mouseMove(window.ref_canvas, ref_end)
    QTest.mouseRelease(window.ref_canvas, Qt.MouseButton.LeftButton, pos=ref_end)
    assert window.canvas.offset == window.ref_canvas.offset

    assert not window.canvas.mask_overlay
    window.ed_mask_btn.click()
    assert window.canvas.mask_overlay and window.ed_mask_btn.property("active") == "true"

    window.ed_hardness_slider.setValue(50)
    assert window.canvas.hardness == 50
    doc = window.canvas.doc
    doc.paint((45, 70), (45, 70), 12, 255, hardness=window.canvas.hardness)
    doc.finish()
    assert doc.mask[70, 45] == 255
    assert np.any((doc.mask > 0) & (doc.mask < 255))

    q_idx = window.editor_queue_model.index(1, 0)
    q_rect = window.editor_queue_view.visualRect(q_idx)
    QTest.mouseClick(window.editor_queue_view.viewport(), Qt.MouseButton.LeftButton, pos=q_rect.center())
    wait(window)
    assert window.identity == window.pairs.rows[1].raw.page_id
    assert window.canvas.doc.raw.page_id == window.pairs.rows[1].raw.page_id

    for task, _, _ in list(window.saves.pending.values()):
        task.result(timeout=5)
    window.saves.poll(window.say)


def test_settings_five_tabs_and_controls_roundtrip(window):
    window.stack.setCurrentIndex(2)
    assert window.controls.stack.count() == 5
    for idx in range(5):
        window.controls.tab_bar._tabs[idx].click()
        assert window.controls.tab_bar.current_index() == idx
        assert window.controls.stack.currentIndex() == idx
    assert window.controls.stack.currentWidget() is window.pipeline_panel
    assert window.pipeline_panel.isVisibleTo(window.controls)

    tiled = window.controls.fields["mask", "tiled_inference"]
    before_tiled = tiled.isChecked()
    tiled.setChecked(not before_tiled)
    assert window.values()[0].mask.tiled_inference is (not before_tiled)

    window.split.setChecked(True)
    assert window.values()[1]["split"] is True

    jpeg_stepper = window.controls.fields["output", "jpeg_quality"]
    jpeg_stepper.setValue(88)
    assert window.values()[0].output.jpeg_quality == 88

    window.remake_view.threshold_stepper.setValue(0.60)
    assert window.controls.fields["matching", "similar_threshold"].value() == pytest.approx(0.60)
    window.controls.fields["matching", "similar_threshold"].setValue(0.85)
    assert window.remake_view.threshold_stepper.value() == pytest.approx(0.85)

    window.resize(690, 540)
    QTest.qWait(30)
    assert window.width() <= 690



def test_int_enum_labels_do_not_alias_each_other(window):
    fields = window.controls.fields
    assert fields["align", "top_tone_match"].itemText(0) == "关闭"
    assert fields["align", "top_sharpen"].itemText(2) == "中度"
    assert fields["align", "align_resample_filter"].itemText(0).startswith("Lanczos4")
    assert fields["align", "roma_warp_mode"].itemText(0) == "自动选择"
    assert fields["mask", "mask_coverage"].itemText(0) == "仅文字区域"
    assert fields["mask", "mask_expand"].itemText(0) == "紧凑"


def test_narrow_window_controls_stay_accessible(window):
    from PyQt6.QtCore import QPoint, QRect

    def visible(widget):
        bounds = QRect(widget.mapTo(window, QPoint()), widget.size())
        assert widget.isVisible() and window.rect().contains(bounds)
        assert widget.visibleRegion().boundingRect() == widget.rect()

    window.resize(690, 540)
    window.show_choices()
    QTest.qWait(30)
    visible(window.candidate._close_btn)
    window.candidate._close_btn.click()
    assert window.table.isVisible()
    window.stack.setCurrentIndex(1)
    QTest.qWait(30)
    for item in (window.ed_save_btn, window.ed_mask_btn, window.ed_layer_btn, window.ed_zoom_reset_btn,
                 window.ed_queue_order_btn, window.ed_brush_btn, window.ed_brush_reset_btn):
        visible(item)
    for slider in window.ed_toolbar.sliders:
        visible(slider.track)
        assert slider.track.width() >= 28
        assert not slider.track.geometry().intersects(slider._readout.geometry())
    window.stack.setCurrentIndex(2)
    for i in range(4):
        window.controls.tab_bar.set_current_index(i)
        QTest.qWait(30)
        visible(window.controls.save_btn)
        assert window.controls.stack.currentWidget().horizontalScrollBar().maximum() == 0


def test_space_tap_and_drag_preserve_edited_preview(window):
    from PyQt6.QtCore import Qt, QPoint
    from PyQt6.QtWidgets import QMessageBox
    from unittest.mock import patch

    doc = _edited_preview(window)
    c = window.canvas
    c.setFocus()
    QTest.keyClick(c, Qt.Key.Key_Space)
    assert c.layer == 1 and c.doc is doc and not window.tasks.current
    start = c.rect().center()
    end = start + QPoint(17, 8)
    QTest.keyPress(c, Qt.Key.Key_Space)
    QTest.mousePress(c, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(c, end)
    QTest.mouseRelease(c, Qt.MouseButton.LeftButton, pos=end)
    QTest.keyRelease(c, Qt.Key.Key_Space)
    assert c.offset == window.ref_canvas.offset == QPoint(17, 8)
    assert c.layer == 1 and c.doc is doc
    window.controls.desktop["auto_save"].setChecked(False)
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel):
        window.step(1)
    assert c.doc is doc and window.current() == 0
    window.stash()
    for task, _, _ in list(window.saves.pending.values()):
        task.result(timeout=5)
    window.tick()
    assert window.ed_saving_pill.isHidden() and window.ed_unsaved_pill.isHidden()


def test_shortcut_validation_rebinding_and_invalid_settings(window):
    from PyQt6.QtCore import Qt
    controls = window.controls
    window.stack.setCurrentIndex(2)
    controls.desktop["overlay"].setKeySequence(QKeySequence("Ctrl+Z"))
    assert controls.validation.isVisible()
    window.save()
    assert not window.tasks.current and not window.prefs.path.exists()
    controls.desktop["overlay"].setKeySequence(QKeySequence("Ctrl+L"))
    assert not controls.validation.isVisible()
    controls.fields["mask", "tile_overlap"].setValue(1000)
    window.save()
    assert controls.validation.isVisible()
    assert controls.fields["mask", "tile_overlap"].value() == 1000
    controls.fields["mask", "tile_overlap"].setValue(32)
    window.save()
    wait(window)
    window.stack.setCurrentIndex(1)
    QTest.keyClick(window, Qt.Key.Key_L, Qt.KeyboardModifier.ControlModifier)
    assert window.canvas.mask_overlay
    assert Preferences(window.prefs.path).ui["overlay"] == "Ctrl+L"


def test_candidate_reuse_and_cancel(window):
    window.show_choices()
    target = window.pairs.rows[1].top
    idx = window.choices.index(1, 0)
    drawer = window.candidate
    drawer._on_item_clicked(idx)
    drawer._cancel_conflict_btn.click()
    assert window.pairs.rows[0].top != target
    assert drawer._conflict_banner.isHidden()
    drawer._on_item_clicked(idx)
    drawer._reuse_btn.click()
    assert window.pairs.rows[0].top == window.pairs.rows[1].top == target
    assert drawer.isHidden()


def test_palette_contrast_and_assets(app):
    from manga_remake.ui.theme import ACCENT_PRESETS, app_icon, build_stylesheet, get_palette

    def luminance(rgb):
        channels = [int(rgb[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        linear = [x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in channels]
        return .05 + sum(k * v for k, v in zip((.2126, .7152, .0722), linear))

    def contrast(a, b):
        low, high = sorted((luminance(a), luminance(b)))
        return high / low

    assert not app_icon().pixmap(32, 32).isNull()
    for mode in ("dark", "light"):
        for name in ACCENT_PRESETS:
            p = get_palette(mode, name)
            assert p.primary in build_stylesheet(p)
            pairs = [(p.primary, p.accent_text), (p.accent_hover, p.accent_text),
                     (p.accent_text_fg, p.bg_hover), (p.text_muted, p.bg_input),
                     (p.heat_high_text, p.heat_high_bg), (p.heat_mid_text, p.heat_mid_bg),
                     (p.heat_low_text, p.heat_low_bg), (p.danger_text, p.danger)]
            assert all(contrast(a, b) >= 4.5 for a, b in pairs)
            assert contrast(p.accent, p.bg_input) >= 3
            assert contrast(p.checkbox_border, p.bg_hover) >= 3


def test_load_preset_keeps_pair_paths_and_rekeys_preview(window, monkeypatch):
    from pathlib import Path
    from PyQt6.QtWidgets import QFileDialog
    path = Path(__file__).resolve().parents[1] / "presets" / "bubble.json"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    cfg, _, paths = window.values()
    pair = window.pairs.rows[0]
    before = window.preview_signature(pair, cfg)
    window.import_file()
    wait(window)
    updated, _, new_paths = window.values()
    assert paths == new_paths and window.pairs.rows[0] == pair
    assert updated.mask.mask_coverage == 1 and updated.align.top_sharpen == 0
    assert window.preview_signature(pair, updated) != before
    window.save()
    wait(window)
    assert Preferences(window.prefs.path).cfg.mask == updated.mask
