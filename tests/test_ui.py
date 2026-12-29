import os
from threading import Event
from time import monotonic

import pytest
from PIL import Image
from PyQt6.QtCore import QEvent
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
