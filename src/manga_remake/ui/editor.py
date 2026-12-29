"""Editing controls. Unconfirmed edits always have their own recovery destination."""
from pathlib import Path
from PyQt6.QtWidgets import (QFileDialog, QComboBox, QSpinBox, QMessageBox,
                             QWidget, QVBoxLayout, QLabel)
from PyQt6.QtGui import QShortcut, QKeySequence

from ..domain.types import PageRef
from ..storage.files import REGION, digest, open_project
from ..editor import Document
from ..editor.canvas import Canvas
from ..editor.saves import Saves


def read_document(path):
    meta,layers = open_project(path)
    raw = Path(meta["raw_path"])
    if not raw.is_absolute():
        raw = (path.parent/raw).resolve()
    region = next(k for k,v in REGION.items() if v==meta.get("raw_region","full"))
    page = PageRef("raw",raw.name,raw.stem,meta.get("raw_sha256") or digest(raw),region,raw)
    return Document(layers,page,meta=meta)


class Editor:
    def editor(self):
        from .window import button,row,scroll
        self.saves = Saves(self.prefs.path.parent/"recovery")
        ed = QWidget()
        box = QVBoxLayout(ed)
        self.canvas = c = Canvas(ed)
        self.title = QLabel(self.trx("选择配对页预览，或打开工程","Preview a pair or open a project"))
        box.addWidget(self.title)
        layers = QComboBox()
        layers.addItems(self.trx(["成图","底图","顶图","蒙版","原始蒙版"],["Result","Base","Top","Mask","Original mask"]))
        layers.currentIndexChanged.connect(self.layer)
        ink = QComboBox()
        ink.addItems(self.trx(["添加","擦除","还原"],["Add","Erase","Reset"]))
        ink.currentIndexChanged.connect(lambda i:setattr(c,"value",(255,0,None)[i]))
        radius = QSpinBox()
        radius.setRange(1,256)
        radius.setValue(c.radius)
        radius.valueChanged.connect(lambda r:setattr(c,"radius",r))
        row(box,layers,ink,radius,button("↶",c.history),button("↷",lambda:c.history(True)),button("Fit",c.fit))
        box.addWidget(c,1)
        row(box,button("‹",lambda:self.step(-1)),button("›",lambda:self.step(1)),
            button(self.trx("预览","Preview"),self.preview),
            button(self.trx("另存工程","Save MRP"),self.save_as),
            button(self.trx("恢复","Recover"),self.recover),
            button(self.trx("重试保存","Retry save"),self.saves.retry),
            button(self.trx("导出","Export"),self.export,True))
        for key,fn in (("Ctrl+Z",c.history),("Ctrl+Y",lambda:c.history(True)),("Ctrl+Shift+S",self.save_as)):
            QShortcut(QKeySequence(key),ed).activated.connect(lambda f=fn:f() if self.stack.currentIndex()==1 else None)
        self.stack.addWidget(scroll(ed))

    def layer(self,index):
        self.canvas.layer = index
        self.canvas.update()

    def save_as(self):
        doc = self.canvas.doc
        if doc:
            name = QFileDialog.getSaveFileName(self,"New MRP",doc.raw.display_name+".mrp","MRP (*.mrp)")[0]
            if name:
                target = Path(name).with_suffix(".mrp")
                if target.exists():
                    return self.say("请选择新文件名 / Choose a new name")
                self.saves.submit(doc,target)

    def recover(self):
        name = QFileDialog.getOpenFileName(self,"Recovery",str(self.saves.folder),"MRP (*.mrp)")[0]
        if name:
            self.reopen(Path(name))

    def stash(self):
        doc = self.canvas.doc
        if doc and doc.dirty:
            self.saves.submit(doc)
            self.say("编辑已排队保存 · 从恢复打开副本 / Recovery queued")

    def leave(self):
        self.saves.poll(self.say)
        if self.saves.failed:
            if QMessageBox.question(self,"MRP","保存失败，重试？ / Retry failed saves?")==QMessageBox.StandardButton.Yes:
                self.saves.retry()
            return False
        if self.saves.pending or self.canvas.doc and self.canvas.doc.dirty:
            self.stash()
            self.say("正在保存，完成后请再次关闭 / Saving · close again when complete")
            return False
        if self.tasks.current or self.queue:
            if QMessageBox.question(self,"Manga Remake","取消剩余任务并退出？ / Cancel remaining tasks?")!=QMessageBox.StandardButton.Yes:
                return False
            self.queue.clear()
            self.tasks.cancel()
        self.saves.pool.shutdown(wait=False)
        return True
