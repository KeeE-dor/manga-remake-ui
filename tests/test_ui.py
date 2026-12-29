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


@pytest.fixture(scope="module")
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
