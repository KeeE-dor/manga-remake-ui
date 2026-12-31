"""Windows desktop acceptance. Isolated config, synthetic inputs, no screenshots."""
import json
from pathlib import Path
import os
import sys
import subprocess
import time

import numpy as np
from PIL import Image
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QApplication, QMessageBox
from PyQt6.QtTest import QTest

from manga_remake.ui.window import Window, qimage
from manga_remake.storage.files import digest, open_project
from tools.reference.cli_checks import integration


def wait(w):
    start = time.monotonic()
    turns = 0
    while w.tasks.current:
        if time.monotonic()-start > 210:
            raise TimeoutError(w.message)
        QTest.qWait(15)
        turns += 1
    if w.last:
        raise w.last
    return turns


def accept(text):
    def choose():
        dlg = QApplication.activeModalWidget()
        if not isinstance(dlg, QMessageBox):
            QTimer.singleShot(30,choose)
            return
        for btn in dlg.buttons():
            if text in btn.text():
                btn.click()
                return
        dlg.reject()
    QTimer.singleShot(25,choose)


def walk(w, root):
    for field, name in zip(w.paths,("base","translation","desktop")):
        field.setText(str(root/name))
    w.strategy.activated.emit(w.strategy.currentIndex())
    wait(w)
    w.show_choices()
    QTest.qWait(120)
    assert len(w.pairs.rows)==2 and w.choices.rowCount()==2 and w.candidate.isVisible()
    w.candidate.hide()
    w.choose("lock")
    first = w.pairs.rows[0].raw.page_id
    w.table.sortByColumn(0,Qt.SortOrder.DescendingOrder)
    w.strategy.setCurrentIndex(w.strategy.findData('order'))
    w.controls.fields["matching","matcher_id"].setCurrentIndex(1)
    w.strategy.activated.emit(w.strategy.currentIndex())
    wait(w)
    assert w.pairs.rows[0].decision.locked and w.pairs.rows[0].raw.page_id==first
    assert w.pairs.rows[1].decision.status.value=="needs_review"
    w.table.sortByColumn(0,Qt.SortOrder.AscendingOrder)
    w.table.selectRow(0)
    w.preview()
    w.step(1)
    ticks = wait(w)
    assert w.identity==w.pairs.rows[1].raw.page_id and w.frame is not None
    assert w.frame.width()==400
    w.step(-1)
    wait(w)
    assert w.identity==first
    return ticks


def export_check(w, root, i, mode):
    w.controls.fields["mask","mask_coverage"].setCurrentIndex(i)
    w.stack.setCurrentIndex(0)
    w.paths[2].setText(str(root/("ui_"+mode)))
    w.result = None
    accept("继续")
    w.export(False)
    wait(w)
    assert w.result and w.result["ok"],w.message
    row = w.result["rows"][0]
    image, project = map(Path,row["targets"][:2])
    ref = root/mode/"remake"/"remake_output"/"001.png"
    np.testing.assert_array_equal(np.asarray(Image.open(image)),np.asarray(Image.open(ref)))
    expected = json.loads((root/f"{mode}.json").read_text(encoding="utf8"))
    def stages(items):
        return [(r["stage"],r["algorithm"],r["device"]) for r in items]
    assert stages(row["stages"]) == stages(expected),row["stages"]
    w.reopen(project)
    wait(w)
    assert w.frame == qimage(open_project(project)[1].flattened)
    assert w.frame == qimage(np.asarray(Image.open(ref)))
    w.stack.setCurrentIndex(0)
    preserved = image.with_suffix(".original.png")
    image.rename(preserved)
    image.write_bytes(b"external modification")
    stamp = digest(image)
    accept("跳过冲突")
    w.export(False)
    wait(w)
    assert w.result["counts"]=={"conflict":1} and digest(image)==stamp
    return dict(mode=mode,pixel_difference=0,stages=stages(expected),conflicts=1,exit_code=0)


def main(root, models, scale):
    app = QApplication([])
    if app.platformName() in ("offscreen","minimal"):
        raise OSError("Desktop unavailable")
    cfg = root/f"settings_{scale}.json"
    w = Window(cfg,models)
    w.resize(690,540)
    w.show()
    QTest.qWait(180)
    result = dict(platform=app.platformName(),scale=w.devicePixelRatioF(),exit_code=0)
    try:
        assert abs(result["scale"]-float(scale)) < 0.02, result
        assert w.windowHandle().isExposed() and w.width() <= 690
        for i in (0,1,2):
            w.stack.setCurrentIndex(i)
            QTest.qWait(70)
            assert w.stack.currentWidget().isVisible() and w.info.isVisible()
        w.stack.setCurrentIndex(0)
        for btn in (w.remake_view.rename_btn, w.strategy, w.remake_view.batch_btn):
            QTest.qWait(40)
            assert btn.isVisible() and not btn.visibleRegion().isEmpty()
        if scale=="1":
            w.resize(1150,800)
            result["event_ticks"] = walk(w,root)
            assert result["event_ticks"] > 2
            result["exports"] = [export_check(w,root,i,m) for i,m in enumerate(("text","bubble"))]
            if os.environ.get("MANGA_CHECK_EDITOR")=="1":
                from tools.reference.editor_checks import check
                result["editor"] = check(w,root,wait,accept)
                w.controls.fields["mask","mask_coverage"].setCurrentIndex(1)
            w.controls.desktop["language"].setCurrentIndex(1)
            w.save()
            wait(w)
    finally:
        w.close()
    if scale=="1":
        win = Window(cfg,models)
        win.show()
        QTest.qWait(100)
        assert win.remake_view.rename_btn.text()=="Rename" and not win.pairs.rows
        assert win.controls.fields["mask","mask_coverage"].currentIndex()==1
        win.close()
        result["restart"] = True
    (root/f"desktop_{scale}.json").write_text(json.dumps(result),encoding="utf8")


def verify_desktop(run,models,editor=False):
    evidence = dict(cli=integration(run, models), desktop=[])
    for folder in ("base","translation"):
        Image.new("RGB",(400,510),"white").save(run/folder/"002.png")
    app = QApplication.instance() or QApplication([])
    baseline = app.primaryScreen().devicePixelRatio()
    for scale in ("1","1.5","2"):
        start = time.monotonic()
        project = Path(__file__).resolve().parents[2]
        env = dict(os.environ, MANGA_CHECK_EDITOR=str(int(editor)), QT_SCALE_FACTOR=str(float(scale)/baseline), PYTHONPATH=os.pathsep.join(map(str,[project/"src",project])))
        proc = subprocess.run([sys.executable,"-m","tools.reference.desktop_checks",str(run),str(models),scale],
                              env=env,cwd=run,capture_output=True,timeout=480,encoding="utf8",errors="replace")
        if proc.returncode:
            raise RuntimeError((scale,proc.returncode,proc.stderr[-1500:]))
        record = json.loads((run/f"desktop_{scale}.json").read_text(encoding="utf8"))
        record["elapsed_s"] = round(time.monotonic()-start,3)
        evidence["desktop"].append(record)
    return evidence


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
