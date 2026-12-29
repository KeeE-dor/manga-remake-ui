"""Qt canvas with cursor anchored zoom, soft brush cursor and reference sync."""
import numpy as np
from PyQt6.QtCore import QEvent, QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QTransform
from PyQt6.QtWidgets import QWidget

from . import TILE


def _image_scale(widget, doc, zoom):
    h, w = doc.mask.shape
    return zoom * min(widget.width() / w, widget.height() / h)


def _image_transform(widget, doc, zoom, offset):
    h, w = doc.mask.shape
    scale = _image_scale(widget, doc, zoom)
    center = QPointF(widget.rect().center()) + offset
    return QTransform().translate(center.x(), center.y()).scale(scale, scale).translate(-w / 2, -h / 2)


def _qimage(arr):
    fmt = QImage.Format.Format_RGB888 if arr.ndim == 3 else QImage.Format.Format_Grayscale8
    return QImage(arr.data, arr.shape[1], arr.shape[0], arr.strides[0], fmt)


class Canvas(QWidget):
    viewportChanged = pyqtSignal(float, QPointF)
    edited = pyqtSignal()
    previewTapped = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(80, 100)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.doc = self.drag = self.pen = None
        self.layer = 0
        self.radius = 16
        self.value = 255
        self.hardness = 100
        self.top_opacity = 100
        self.mask_overlay = False
        self.bg_color = QColor("#222225")
        self.zoom = 1.0
        self.offset = QPointF()
        self._cursor_pos = None
        self.preview_on_space = True
        self._space_pan = self._panned = False
        self._stroke_button = None
        self._overlay_key = self._overlay_rgba = self._overlay_img = None
        self.settle = QTimer(self)
        self.settle.setSingleShot(True)
        self.settle.timeout.connect(self.update)

    def attach(self, doc):
        self.doc = doc
        self.pen = self.drag = self._stroke_button = None
        self._overlay_key = self._overlay_img = self._overlay_rgba = None
        self.fit()

    def fit(self):
        self.zoom = 1.0
        self.offset = QPointF()
        self.viewportChanged.emit(self.zoom, QPointF(self.offset))
        self.update()

    def set_viewport(self, zoom: float, offset: QPointF):
        self.zoom = float(zoom)
        self.offset = QPointF(offset)
        self.update()

    def set_bg_color(self, color: QColor):
        self.bg_color = QColor(color)
        self.update()

    def transform(self):
        return _image_transform(self, self.doc, self.zoom, self.offset)

    def position(self, p):
        point = self.transform().inverted()[0].map(p)
        return int(point.x()), int(point.y())

    def magnify(self, p, factor, low=0.1, high=64.0):
        point = self.transform().inverted()[0].map(p)
        self.zoom = min(high, max(low, self.zoom * factor))
        self.offset += p - self.transform().map(point)
        self.viewportChanged.emit(self.zoom, QPointF(self.offset))
        self.update()

    def wheelEvent(self, e):
        if self.doc:
            factor = 1.18 if e.angleDelta().y() > 0 else 1.0 / 1.18
            self.magnify(e.position(), factor, low=0.25, high=16.0)
            e.accept()

    def _ensure_overlay(self):
        d = self.doc
        key = (d.id, d.version)
        if self._overlay_key == key and self._overlay_img is not None:
            return self._overlay_img
        h, w = d.mask.shape
        rgba = np.empty((h, w, 4), np.uint8)
        rgba[..., :3] = (239, 68, 68)
        rgba[..., 3] = (d.mask.astype(np.uint16) * 115 // 255).astype(np.uint8)
        self._overlay_rgba = rgba
        self._overlay_img = QImage(rgba.data, w, h, rgba.strides[0], QImage.Format.Format_RGBA8888)
        self._overlay_key = key
        return self._overlay_img

    def _refresh_overlay_tiles(self, dirty):
        d = self.doc
        if not dirty or self._overlay_rgba is None or self._overlay_key != (d.id, d.version):
            return
        for x, y in dirty:
            roi = d.region(x, y)
            self._overlay_rgba[roi][..., 3] = (d.mask[roi].astype(np.uint16) * 115 // 255).astype(np.uint8)

    def _active_value(self, button):
        if button == Qt.MouseButton.RightButton:
            return 255 if self.value == 0 else 0
        return self.value

    def _cursor_color(self):
        if self._stroke_button is None:
            return "#ffffff"
        val = self._active_value(self._stroke_button)
        if val == 255:
            return "#4ade80"
        if val == 0:
            return "#f87171"
        return "#ffffff"

    def _cursor_rect(self):
        if self._cursor_pos is None or not self.doc:
            return None
        r = max(1.0, self.radius * _image_scale(self, self.doc, self.zoom))
        m = int(r) + 4
        return QRect(int(self._cursor_pos.x()) - m, int(self._cursor_pos.y()) - m, 2 * m + 1, 2 * m + 1)

    def _update_cursor_region(self, old_rect):
        if old_rect is not None:
            self.update(old_rect)
        new_rect = self._cursor_rect()
        if new_rect is not None:
            self.update(new_rect)

    def _draw_cursor(self, painter):
        if self._cursor_pos is None or self.layer not in (0, 3) or self._space_pan or self.drag is not None:
            return
        r = max(1.0, self.radius * _image_scale(self, self.doc, self.zoom))
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#000000"), 1))
        painter.drawEllipse(self._cursor_pos, r + 0.5, r + 0.5)
        painter.setPen(QPen(QColor(self._cursor_color()), 1))
        painter.drawEllipse(self._cursor_pos, max(0.5, r - 0.5), max(0.5, r - 0.5))
        painter.restore()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.bg_color)
        if not self.doc:
            painter.end()
            return
        d = self.doc
        if self.layer == 0:
            a = d.composite
        else:
            a = (d.composite, d.layers.base, d.layers.top, d.mask, d.auto)[self.layer]
        image = _qimage(a)
        painter.setTransform(self.transform())
        if self.layer == 0 and self.top_opacity < 100:
            painter.drawImage(0, 0, _qimage(d.layers.base))
            painter.setOpacity(self.top_opacity / 100)
        painter.drawImage(0, 0, image)
        painter.setOpacity(1.0)
        if self.mask_overlay:
            painter.drawImage(0, 0, self._ensure_overlay())
        self._draw_cursor(painter)
        painter.end()

    def segment(self, p):
        end = self.position(p)
        val = self._active_value(self._stroke_button)
        dirty = self.doc.paint(self.pen, end, self.radius, val, self.hardness)
        self._refresh_overlay_tiles(dirty)
        for x, y in dirty:
            box = self.transform().mapRect(QRectF(x, y, TILE, TILE)).toAlignedRect()
            self.update(box.adjusted(-2, -2, 2, 2))
        self.pen = end

    def enterEvent(self, e):
        self._cursor_pos = e.position()
        self._update_cursor_region(None)

    def leaveEvent(self, e):
        old_rect = self._cursor_rect()
        self._cursor_pos = None
        self._update_cursor_region(old_rect)

    def event(self, event):
        if (event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Space
                and not event.modifiers() and self.doc and self.preview_on_space):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Space and not e.isAutoRepeat():
            self._space_pan = True
            self._panned = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            self._update_cursor_region(self._cursor_rect())
            e.accept()
            return
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key.Key_Space and not e.isAutoRepeat():
            if self._space_pan and not self._panned and self.preview_on_space:
                self.previewTapped.emit()
            self._space_pan = False
            self.unsetCursor()
            self._update_cursor_region(self._cursor_rect())
            e.accept()
            return
        super().keyReleaseEvent(e)

    def focusOutEvent(self, e):
        self._space_pan = False
        self.unsetCursor()
        super().focusOutEvent(e)

    def mousePressEvent(self, e):
        if not self.doc:
            return
        self._cursor_pos = e.position()
        btn = e.button()
        can_draw = self.layer in (0, 3) and not self._space_pan
        if btn == Qt.MouseButton.MiddleButton or (btn == Qt.MouseButton.LeftButton and self._space_pan) or (
            btn == Qt.MouseButton.RightButton and not can_draw
        ):
            self._panned = True
            self.drag = e.position()
            return
        if btn in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton) and can_draw:
            self._stroke_button = btn
            self.pen = self.position(e.position())
            self.segment(e.position())

    def mouseMoveEvent(self, e):
        old_rect = self._cursor_rect()
        self._cursor_pos = e.position()
        if self.drag is not None:
            self.offset += e.position() - self.drag
            self.drag = e.position()
            self.viewportChanged.emit(self.zoom, QPointF(self.offset))
            self.update()
            return
        if self.pen is not None:
            self.segment(e.position())
        self._update_cursor_region(old_rect)

    def mouseReleaseEvent(self, e):
        old_rect = self._cursor_rect()
        if self.pen is not None:
            self.segment(e.position())
            self.doc.finish()
            if self._overlay_rgba is not None:
                self._overlay_key = (self.doc.id, self.doc.version)
            self.edited.emit()
            self.settle.start(90)
        self.pen = self.drag = self._stroke_button = None
        self._update_cursor_region(old_rect)

    def history(self, redo=False):
        if self.doc:
            self.doc.change(redo)
            self._overlay_key = self._overlay_img = self._overlay_rgba = None
            self.edited.emit()
            self.update()


class ReferenceCanvas(QWidget):
    viewportChanged = pyqtSignal(float, QPointF)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(80, 100)
        self.doc = None
        self.mode = "base"
        self.zoom = 1.0
        self.offset = QPointF()
        self.drag = None
        self.bg_color = QColor("#222225")

    def attach(self, doc):
        self.doc = doc
        self.drag = None
        self.zoom = 1.0
        self.offset = QPointF()
        self.update()

    def set_mode(self, mode: str):
        if mode not in ("base", "top"):
            raise ValueError(f"Unsupported reference mode: {mode}")
        self.mode = mode
        self.update()

    def toggle_mode(self) -> str:
        self.mode = "top" if self.mode == "base" else "base"
        self.update()
        return self.mode

    def set_viewport(self, zoom: float, offset: QPointF):
        self.zoom = float(zoom)
        self.offset = QPointF(offset)
        self.update()

    def set_bg_color(self, color: QColor):
        self.bg_color = QColor(color)
        self.update()

    def transform(self):
        return _image_transform(self, self.doc, self.zoom, self.offset)

    def wheelEvent(self, e):
        if not self.doc:
            return
        factor = 1.18 if e.angleDelta().y() > 0 else 1.0 / 1.18
        point = self.transform().inverted()[0].map(e.position())
        self.zoom = min(16.0, max(0.25, self.zoom * factor))
        self.offset += e.position() - self.transform().map(point)
        self.viewportChanged.emit(self.zoom, QPointF(self.offset))
        self.update()
        e.accept()

    def mousePressEvent(self, e):
        if self.doc and e.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self.drag = e.position()

    def mouseMoveEvent(self, e):
        if self.drag is None:
            return
        self.offset += e.position() - self.drag
        self.drag = e.position()
        self.viewportChanged.emit(self.zoom, QPointF(self.offset))
        self.update()

    def mouseReleaseEvent(self, e):
        self.drag = None

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.bg_color)
        if not self.doc:
            painter.end()
            return
        a = self.doc.layers.base if self.mode == "base" else self.doc.layers.top
        if a is not None:
            image = _qimage(a)
            painter.setTransform(self.transform())
            painter.drawImage(0, 0, image)
        painter.end()
