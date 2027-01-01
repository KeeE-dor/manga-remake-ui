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
def window(tmp_path, app, monkeypatch):
    from PyQt6 import QtCore

    settings = QtCore.QSettings
    def isolated_settings(*args, **kwargs):
        if args == ("MangaRemake", "MatchingView"):
            return settings(str(tmp_path / "matching.ini"), settings.Format.IniFormat)
        return settings(*args, **kwargs)

    monkeypatch.setattr(QtCore, "QSettings", isolated_settings)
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
    while window.tasks.current or window._settings_write is not None:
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
    for key, value in (("language", "en"), ("color", "iris")):
        index = fields[key].findData(value)
        assert index >= 0, key
        fields[key].setCurrentIndex(index)
    fields["fit"].setKeySequence(QKeySequence("Ctrl+K"))
    window.controls.fields["output","conflict_policy"].setCurrentIndex(1)
    window.save()
    wait(window)
    assert window._finish_settings_write()
    reopened = Preferences(window.prefs.path)
    assert reopened.ui["fit"]=="Ctrl+K"
    assert reopened.ui["language"]=="en" and reopened.ui["color"]=="iris"
    assert reopened.cfg.output.conflict_policy.value=="SaveNewVersion"
    assert reopened.cfg.matching.raw_dir==window.paths[0].text()


def test_overlap_clamped_before_save(window):
    field = window.controls.fields["mask","tile_overlap"]
    field.setValue(1000)
    assert field.value() == window.values()[0].mask.tile_size // 2 - 1
    assert window.values()[0].mask.tile_overlap == field.value()


def test_duplicate_keys(window):
    window.controls.desktop["fit"].setKeySequence(QKeySequence("Ctrl+Z"))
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
    assert window._finish_settings_write()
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
    assert view.match_btn.isVisible() and not combo.isAncestorOf(view.match_btn)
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
    window.model.pair_scores.scores.update({0: 0.9, 1: 0.9})
    monkeypatch.setattr(window, 'export', lambda all_pages, *, targets: calls.append(all_pages))
    view.batch_btn.click()
    assert calls[-1] is True and view.stop_btn.isHidden()
    release = Event()
    window.submit('export', lambda *_: release.wait(3), lambda _: None)
    try:
        QApplication.processEvents()
        assert view.batch_btn.kind == 'pause' and view.stop_btn.isVisible()
        assert not view.strategy.isEnabled() and not view.rename_btn.isEnabled()
        QTest.qWait(200)  # Allow the stop button to finish expanding.
        for button in (view.batch_btn, view.stop_btn):
            assert button.width() == 36 and button.height() == view.rename_btn.height()
        assert view.batch_btn.geometry().right() < view.stop_btn.geometry().left()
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
    assert not window.pairs.rows[1].decision.locked and window.candidate.isHidden()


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


def test_retry_keeps_edited_mask_after_switch_and_rechecks_conflict(window, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox

    # Keep the original file intact while retrying the failed export snapshot.
    window.controls.desktop["auto_save"].setChecked(False)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Discard)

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
    selection = window.table.selectionModel()
    assert not selection.selectedRows()
    for row in (0, 1):
        selection.select(window.proxy.index(row, 0), flags.Select | flags.Rows)
    assert len(selection.selectedRows()) == 2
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


def test_regular_ui_typography(window):
    for theme in ("dark", "light"):
        window.apply_theme(theme=theme)
        title = window.remake_view.candidate._title
        setting = window.controls._cards[0]._rows[0]._title
        for widget in (title, setting, window.controls.reset_btn, window.controls.tab_bar._tabs[0],
                       window.controls._section_labels[0], window.remake_view._page_title):
            widget.ensurePolished()
            assert widget.font().weight() == 400
        assert title.font().pixelSize() == setting.font().pixelSize() == 13


def test_live_theme_switch_and_palette(window, app):
    from manga_remake.ui.theme import DARK_PALETTE, LIGHT_PALETTE, get_palette

    assert window.palette.bg_app == DARK_PALETTE.bg_app
    for key, value in (("theme", "light"), ("color", "iris")):
        combo = window.controls.desktop[key]
        index = combo.findData(value)
        assert index >= 0, key
        combo.setCurrentIndex(index)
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
    slider = window.remake_view._size_slider
    slider.setValue(280)
    QTest.qWait(50)
    assert window.table.verticalHeader().defaultSectionSize() == MatchRowDelegate.ROW_LARGE
    assert window.remake_view.thumb_size_btn._style_key[0] == "maximize-2"
    slider.setValue(122)
    QTest.qWait(50)
    assert window.table.verticalHeader().defaultSectionSize() == 176
    slider.setValue(160)
    QTest.qWait(50)
    window.remake_view._size_popup.hide()
    assert window.table.verticalHeader().defaultSectionSize() == MatchRowDelegate.ROW_STD
    assert window.remake_view.thumb_size_btn._style_key[0] == "maximize-2"
    assert not window.find.placeholderText()


def test_toolbar_selection_scope(window, monkeypatch):
    view = window.remake_view
    tools = view._bulk_buttons
    assert not window._selected_rows() and view.bulk_bar.isVisible()
    assert not tools["trash"].isEnabled()
    view.sort_dir_btn.click()
    window.table.selectRow(0)
    assert window._selected_rows() == [1]
    assert all(b.isVisible() and b.isEnabled() for b in tools.values())
    lock_style = tools["lock"]._style_key
    assert lock_style[0] == "lock"
    tools["lock"].click()
    assert window.pairs.rows[1].decision.locked
    assert tools["lock"]._style_key == lock_style
    tools["lock"].click()
    assert not window.pairs.rows[1].decision.locked
    assert tools["lock"]._style_key == lock_style
    plans = []
    monkeypatch.setattr(window, "confirm", lambda planned, *, retry=False: plans.append([j.pair for j in planned[0]]))
    tools["selected"].click()
    assert not tools["selected"].isEnabled()
    assert "部分重嵌 1/2" in view.stats_label.toolTip()
    wait(window)
    assert plans[-1] == [window.pairs.rows[1]]
    assert tools["selected"].isEnabled()
    view.threshold_stepper.setValue(0.75)
    window.model.pair_scores.scores.update({0: 0.9, 1: 0.74})
    view.batch_btn.click()
    wait(window)
    assert plans[-1] == [window.pairs.rows[0]]
    tools["clear"].click()
    assert not window._selected_rows() and view._bulk_badge.isHidden()
    assert not tools["selected"].isEnabled()
    window.model.pair_scores.scores[1] = 0.75  # Equality meets the threshold.
    view.batch_btn.click()
    wait(window)
    assert plans[-1] == window.pairs.rows
    window.table.selectAll()
    tools["lock"].click()
    assert window._selected_rows() == [0, 1]
    assert all(pair.decision.locked for pair in window.pairs.rows)
    tools["lock"].click()
    assert not any(pair.decision.locked for pair in window.pairs.rows)
    tools["unpair"].click()
    assert all(pair.top is None for pair in window.pairs.rows)


def test_session_trash(window):
    view = window.remake_view
    pages = list(window.pairs.pages)
    window.table.selectRow(0)
    view._bulk_buttons["lock"].click()
    view._bulk_buttons["trash"].click()
    assert window.pairs.pages == pages[1:] and not window._selected_rows()
    assert not window.pairs.pins.snapshot()["locks"]
    assert window.editor_queue_model.by_id == {pages[1].page_id: 0}
    window.invalidate()
    window.match()
    wait(window)
    assert window.pairs.pages == pages[1:]
    window.table.selectRow(0)
    view._bulk_buttons["trash"].click()
    window.match()
    wait(window)
    assert not window.pairs.rows and all(page.path.is_file() for page in pages)
    work = Workspace(ConfigV2(), window.tasks.models)
    try:
        assert len(work.match(window.paths[0].text(), window.paths[1].text(), "name")[0]) == 2
    finally:
        work.close()


def test_repair_score_uses_actual_top_and_ignores_stale_reply(window):
    from dataclasses import replace
    from manga_remake.domain.types import MatchCandidate

    pair, other = window.pairs.rows
    candidates = (MatchCandidate(pair.top.page_id, 0.91), MatchCandidate(other.top.page_id, 0.72))
    window.pairs.auto[pair.raw.page_id] = replace(pair, decision=replace(pair.decision, candidates=candidates))
    scores = window.model.pair_scores
    previous = scores.token
    window.pairs.choose(0, "unpair")
    window.refresh(0)
    assert window.model.index(0, 2).data() == ""
    window.pairs.choose(0, "replace", other.top.page_id, reuse=True)
    window.refresh(0)
    scores.messages.put((previous, [(0, None, pair)], [0.91]))
    scores.receive()
    assert window.model.index(0, 2).data() == "72.0%"
    assert window.pairs.rows[0].decision.score is None
    window.pairs.choose(0, "replace", pair.top.page_id)
    window.refresh(0)
    assert window.model.index(0, 2).data() == "91.0%"


def test_background_scores_publish_after_pairing(window, monkeypatch):
    import numpy as np
    from threading import get_ident
    from manga_remake.engines.match import MatchEngine

    release = Event()
    threads = []

    def similarity(self, raw, tops, *args, **kwargs):
        threads.append(get_ident())
        assert release.wait(3)
        return np.diag([0.81, 0.93])

    monkeypatch.setattr(MatchEngine, "similarity", similarity)
    window.strategy.setCurrentIndex(window.strategy.findData("order"))
    try:
        window.match()
        wait(window)
        assert all(pair.top for pair in window.pairs.rows)
        assert window.model.index(0, 2).data() == ""
    finally:
        release.set()
    stop = monotonic() + 3
    while not window.model.index(1, 2).data() and monotonic() < stop:
        QTest.qWait(10)
    assert threads and get_ident() not in threads
    assert [window.model.index(i, 2).data() for i in range(2)] == ["81.0%", "93.0%"]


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

    removed = window.pairs.rows[0].raw
    click_row_action(0, "trash")
    assert removed not in window.pairs.pages and removed.path.is_file()


def test_checkbox_shape_and_selection_background_stay_fixed(window, monkeypatch):
    from PyQt6.QtGui import QColor, QImage, QPainter
    from PyQt6.QtWidgets import QStyle, QStyleOptionViewItem
    from manga_remake.ui import motion

    monkeypatch.setattr(motion, "_should_animate", lambda widget: True)
    table = window.table
    delegate = table.delegate
    delegate.hovered_row = -1
    view = QStyleOptionViewItem()
    view.widget = table
    view.rect = table.visualRect(window.proxy.index(0, 0))
    view.rect.moveTo(0, 0)
    view.state = QStyle.StateFlag.State_Selected
    box = delegate.checkbox_rect(view.rect)

    def render(row):
        image = QImage(view.rect.size(), QImage.Format.Format_ARGB32)
        with QPainter(image) as painter:
            delegate.paint(painter, view, window.proxy.index(row, 0))
        assert image.pixelColor(2, 2) == QColor(delegate.palette.bg_panel)
        assert image.pixelColor(box.left() + 1, box.center().y()) == QColor(delegate.palette.accent)
        return image.copy(box)

    first = render(0)
    QTest.qWait(200)
    assert first == render(0) == render(1)


def test_pair_button_keeps_checks_and_closes_on_second_click(window, monkeypatch):
    from manga_remake.ui import motion

    monkeypatch.setattr(motion, "_should_animate", lambda widget: True)
    window.resize(1440, 900)
    QApplication.processEvents()
    view = window.remake_view
    view._resize_candidate(365)
    window.table.selectRow(0)
    sm = window.table.selectionModel()
    checked = [idx.row() for idx in sm.selectedRows()]
    window._handle_row_action(1, "swap")
    assert not window.candidate.isHidden()
    assert window.candidate.width() == 365
    assert window.table.delegate.pairing_row == window.choices.current_row == 1
    assert [idx.row() for idx in sm.selectedRows()] == checked
    window._handle_row_action(1, "swap")
    assert window.candidate.isHidden()
    assert window.table.delegate.pairing_row == -1
    assert window.model.pair_scores.candidate_token is None
    window._handle_row_action(1, "swap")
    assert window.candidate.width() == 365
    window.candidate.widthRequested.emit(400)
    QTest.qWait(210)
    assert window.candidate.width() == 400
    window.candidate._close_btn.click()
    assert window.candidate.isHidden()
    assert [idx.row() for idx in sm.selectedRows()] == checked


def test_candidate_keyboard_change_dismisses_old_conflict(window):
    window._handle_row_action(0, "swap")
    current = window.listing.currentIndex()
    other = window.choices.index(1 - current.row(), 0)
    window.listing.setCurrentIndex(other)
    window.candidate._on_item_clicked(other)
    assert not window.candidate._conflict_banner.isHidden()
    # Navigating across columns on the same base page keeps the chosen top.
    sm = window.table.selectionModel()
    sm.setCurrentIndex(sm.currentIndex().siblingAtColumn(2), sm.SelectionFlag.NoUpdate)
    assert window.listing.currentIndex() == other
    assert not window.candidate._conflict_banner.isHidden()
    window.listing.setCurrentIndex(current)
    assert window.candidate._conflict_banner.isHidden()
    assert window.candidate._conflict_target is None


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
    assert not any(pair.decision.locked for pair in window.pairs.rows[:2])
    assert window.candidate.isHidden()

    window.table.selectRow(0)
    window.show_choices()
    QTest.qWait(20)
    click_candidate_for(top0)
    assert window.candidate._conflict_banner.isVisible()
    window.candidate._transfer_btn.click()

    assert window.pairs.rows[0].top.page_id == top0
    assert window.pairs.rows[1].top is None
    assert not any(pair.decision.locked for pair in window.pairs.rows[:2])
    assert window.candidate.isHidden()


def test_editor_dual_canvas_overlay_hardness_and_queue(window):
    from types import SimpleNamespace
    import numpy as np
    from PyQt6.QtCore import QPointF, Qt
    from manga_remake.domain.types import PageLayers

    def fake_render(pair, _token):
        base = np.asarray(Image.open(pair.raw.path))
        layers = PageLayers(base, 255 - base, np.zeros(base.shape[:2], np.uint8), None, base)
        from manga_remake.domain.types import PageBusinessStatus
        return SimpleNamespace(layers=layers, status=PageBusinessStatus.COMPLETED, reports=(), warnings=())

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

    from manga_remake.application import batch
    work = window.tasks.work
    work.runner.config = window.values()[0]
    job, = batch.preflight(work, [window.pairs.rows[1]], window.paths[2].text())
    assert batch.execute(work, [job])["ok"]
    q_idx = window.editor_queue_model.index(1, 0)
    q_rect = window.editor_queue_view.visualRect(q_idx)
    QTest.mouseClick(window.editor_queue_view.viewport(), Qt.MouseButton.LeftButton, pos=q_rect.center())
    wait(window)
    assert window.identity == window.pairs.rows[1].raw.page_id
    assert window.canvas.doc.raw.page_id == window.pairs.rows[1].raw.page_id

    for task, _, _ in list(window.saves.pending.values()):
        task.result(timeout=5)
    window.saves.poll(window.say)


def test_settings_six_tabs_and_controls_roundtrip(window):
    window.stack.setCurrentIndex(2)
    assert window.controls.stack.count() == 6
    for idx in range(6):
        window.controls.tab_bar._tabs[idx].click()
        assert window.controls.tab_bar.current_index() == idx
        assert window.controls.stack.currentIndex() == idx

    window.controls.desktop["auto_save"].setChecked(False)
    assert window.values()[1]["auto_save"] is False

    jpeg_stepper = window.controls.fields["output", "jpeg_quality"]
    jpeg_stepper.setValue(88)
    assert window.values()[0].output.jpeg_quality == 88

    window.remake_view.threshold_stepper.setValue(0.60)
    assert window.values()[0].matching.similar_threshold == pytest.approx(0.60)

    window.resize(690, 540)
    QTest.qWait(30)
    assert window.width() <= 690



def test_int_enum_labels_do_not_alias_each_other(window):
    fields = window.controls.fields
    assert fields["align", "top_tone_match"].itemText(0) == "关闭"
    assert fields["align", "top_sharpen"].itemText(2) == "中度"
    assert fields["align", "align_resample_filter"].itemText(0).startswith("Lanczos4")
    assert fields["align", "roma_warp_mode"].itemText(0) == "自动"
    assert fields["mask", "mask_coverage"].itemText(0) == "仅覆盖文字"
    fields["mask", "mask_expand_px"].setValue(-3)
    assert window.values()[0].mask.mask_expand_px == -3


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
                 window.ed_queue_order_btn, window.ed_brush_btn, window.ed_brush_tune_btn):
        visible(item)
    for button, sliders in ((window.ed_brush_tune_btn, window.ed_toolbar.sliders[:2]),
                            (window.ed_opacity_btn, window.ed_toolbar.sliders[2:])):
        button.click()
        QTest.qWait(100)
        for slider in sliders:
            assert slider.track.isVisible() and slider.track.width() >= 28
            assert not slider.track.geometry().intersects(slider._readout.geometry())
        button.click()
    window.stack.setCurrentIndex(2)
    for i in range(6):
        window.controls.tab_bar.set_current_index(i)
        QTest.qWait(30)
        visible(window.controls.reset_btn)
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
    assert window._auto_save_on_page_switch(doc)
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
    assert controls.fields["mask", "tile_overlap"].value() < window.values()[0].mask.tile_size // 2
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
    window.show_choices()
    drawer._replace_btn.click()
    assert drawer.isHidden()
    assert window.pairs.rows[0].top == window.pairs.rows[1].top == target
    assert not window.pairs.rows[0].decision.locked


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
