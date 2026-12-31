"""Native batch controls; play and pause gestures inspired by lucide-animated.com."""
from __future__ import annotations

import math

from PyQt6.QtCore import QPointF, QRectF, Qt, QVariantAnimation
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QPushButton, QWidget

from .anim import driver_for
from .theme import Palette


class TransportButton(QPushButton):
    """Fixed-size play, pause or stop button with one gesture per hover."""

    def __init__(self, kind: str, palette: Palette, parent: QWidget | None = None):
        super().__init__(parent)
        self._palette = palette
        self.kind = ""
        self.setFixedSize(36, 36)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._gesture = QVariantAnimation(self)
        self._gesture.setDuration(500)
        self._gesture.setStartValue(0.0)
        self._gesture.setEndValue(1.0)
        self._gesture.valueChanged.connect(lambda _: self.update())
        self.set_kind(kind)

    def set_kind(self, kind: str) -> None:
        if kind not in ("play", "pause", "stop"):
            raise ValueError(f"Invalid transport icon: {kind}")
        if kind == self.kind:
            return
        self.kind = kind
        self._gesture.stop()
        self.setProperty("variant", "primary" if kind != "stop" else "neutral")
        self.style().unpolish(self)
        self.style().polish(self)
        self.update()

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.update()

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        driver = driver_for(self)
        if self.isEnabled() and not (driver and driver.anim.reduce_motion):
            self._gesture.start()

    def leaveEvent(self, event) -> None:
        self._gesture.stop()
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        color = self._palette.text_main if self.kind == "stop" else self._palette.accent_text
        if not self.isEnabled():
            color = self._palette.text_subtle
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(color), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.translate(self.width() / 2, self.height() / 2)
        if self.isDown():
            p.scale(0.9, 0.9)
        active = self._gesture.state() == self._gesture.State.Running and self.isEnabled()
        t = self._gesture.currentValue() if active else 0.0
        if self.kind == "play":
            p.translate(-1.8 * math.sin(2 * math.pi * t), 0)
            p.rotate(-10 * max(0, math.sin(2 * math.pi * t)))
            p.drawPolygon(QPolygonF([QPointF(-5, -7.5), QPointF(7, 0), QPointF(-5, 7.5)]))
        elif self.kind == "pause":
            for x, delay in ((-6, 0), (2.5, 0.32)):
                phase = min(1.0, max(0.0, (t - delay) / 0.68))
                y = -7 + 2.2 * math.sin(math.pi * phase) ** 2
                p.drawRoundedRect(QRectF(x, y, 3.5, 14), 1, 1)
        else:
            side = 14 - 3 * math.sin(math.pi * t) ** 2
            p.drawRoundedRect(QRectF(-side / 2, -side / 2, side, side), 2, 2)
