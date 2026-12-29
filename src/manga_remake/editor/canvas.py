"""Qt canvas with cursor anchored zoom and dirty tile invalidation."""
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QImage, QPainter, QTransform
from PyQt6.QtWidgets import QWidget

from . import TILE


class Canvas(QWidget):
    def __init__(self,parent):
        super().__init__(parent)
        self.setMinimumSize(260,220)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.doc = self.drag = self.pen = None
        self.layer = 0
        self.radius = 16
        self.value = 255
        self.settle = QTimer(self)
        self.settle.setSingleShot(True)
        self.settle.timeout.connect(self.update)

    def attach(self,doc):
        self.doc = doc
        self.pen = self.drag = None
        self.fit()

    def fit(self):
        self.zoom = 1.
        self.offset = QPointF()
        self.update()

    def transform(self):
        h,w = self.doc.mask.shape
        scale = self.zoom*min(self.width()/w,self.height()/h)
        center = QPointF(self.rect().center())+self.offset
        return QTransform().translate(center.x(),center.y()).scale(scale,scale).translate(-w/2,-h/2)

    def position(self,p):
        point = self.transform().inverted()[0].map(p)
        return int(point.x()),int(point.y())

    def magnify(self,p,factor):
        point = self.transform().inverted()[0].map(p)
        self.zoom = min(64.,max(.1,self.zoom*factor))
        self.offset += p-self.transform().map(point)
        self.update()

    def wheelEvent(self,e):
        if self.doc:
            self.magnify(e.position(),1.25 if e.angleDelta().y()>0 else .8)
            e.accept()

    def paintEvent(self,event):
        if not self.doc:
            return
        d = self.doc
        a = (d.composite,d.layers.base,d.layers.top,d.mask,d.auto)[self.layer]
        fmt = QImage.Format.Format_RGB888 if a.ndim==3 else QImage.Format.Format_Grayscale8
        image = QImage(a.data,a.shape[1],a.shape[0],a.strides[0],fmt)
        painter = QPainter(self)
        painter.setTransform(self.transform())
        painter.drawImage(0,0,image)
        painter.end()

    def segment(self,p):
        end = self.position(p)
        for x,y in self.doc.paint(self.pen,end,self.radius,self.value):
            box = self.transform().mapRect(QRectF(x,y,TILE,TILE)).toAlignedRect()
            self.update(box.adjusted(-2,-2,2,2))
        self.pen = end

    def mousePressEvent(self,e):
        if not self.doc:
            return
        if e.button()!=Qt.MouseButton.LeftButton:
            self.drag = e.position()
        elif self.layer in (0,3):
            self.pen = self.position(e.position())
            self.segment(e.position())

    def mouseMoveEvent(self,e):
        if self.drag is not None:
            self.offset += e.position()-self.drag
            self.drag = e.position()
            self.update()
        elif self.pen is not None:
            self.segment(e.position())

    def mouseReleaseEvent(self,e):
        if self.pen is not None:
            self.segment(e.position())
            self.doc.finish()
            self.settle.start(90)
        self.pen = self.drag = None

    def history(self,redo=False):
        if self.doc:
            self.doc.change(redo)
            self.update()
