"""Modal match-image lightbox overlay with smooth zoom, pan, and row navigation."""
from __future__ import annotations

from PyQt6.QtCore import QEvent, QPointF, QRect, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPixmap
from PyQt6.QtWidgets import QLabel, QPushButton, QWidget

from .motion import tween


class MatchLightbox(QLabel):
    """Fullscreen-over-window image preview anchored to a match table cell."""

    def __init__(
        self,
        parent: QWidget,
        origin: QRect,
        *,
        initial_pixmap: QPixmap | None = None,
        close_label: str = "Close preview",
        on_step=None,
        on_closed=None,
    ) -> None:
        super().__init__("…", parent)
        self._origin = QRect(origin)
        self._on_step = on_step
        self._on_closed = on_closed
        self.original: QPixmap | None = initial_pixmap
        self.amount = 0.0
        self.zoom = 1.0
        self.pan = QPointF()
        self.drag: tuple[QPointF, QPointF] | None = None
        self.closing = False

        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setObjectName("matchImageOverlay")
        self.setStyleSheet(
            "QLabel#matchImageOverlay { background: transparent; color: white; border: none; padding: 0; }"
        )
        self.dismiss = QPushButton("×", self)
        self.dismiss.setAccessibleName(close_label)
        self.dismiss.setCursor(Qt.CursorShape.PointingHandCursor)
        self.dismiss.setFixedSize(36, 36)
        self.dismiss.setStyleSheet(
            "QPushButton { color: white; background: transparent; font-size: 26px;"
            " border: none; border-radius: 8px; padding: 0; }"
            "QPushButton:hover { background: rgba(255,255,255,38); }"
        )
        self.dismiss.clicked.connect(self.dismiss_image)
        self.dismiss.hide()
        self.setGeometry(parent.rect())
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        parent.installEventFilter(self)
        self.show()
        self.raise_()
        self.setFocus()
        tween(self, "open", 0.0, 1.0, 240, self.frame)

    def frame(self, t: float) -> None:
        self.amount = t
        self.dismiss.setVisible(t > 0.75)
        self.update()

    def set_image(self, pixmap: QPixmap | None, error_text: str = "") -> None:
        if pixmap is None:
            self.setText(error_text)
            return
        self.original = pixmap
        self.fit()

    def fit(self) -> None:
        self.update()

    def dismiss_image(self) -> None:
        if not self.closing:
            self.closing = True
            tween(self, "open", self.amount, 0.0, 210, self.frame, self.close)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        t = self.amount
        painter.fillRect(self.rect(), QColor(0, 0, 0, round(158 * t)))
        if self.original is None or self.original.isNull():
            painter.setPen(QColor("white"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.text())
        else:
            pix = self.original
            w, h = pix.width(), pix.height()
            small = min(self._origin.width() / w, max(1, self._origin.height() - 54) / h)
            big = min(self.width() * 0.8 / w, self.height() * 0.9 / h) * self.zoom
            scale = small + (big - small) * t
            dest = QRectF(0, 0, w * scale, h * scale)
            anchor = QPointF(self._origin.center()) - QPointF(0, 17)
            dest.moveCenter(anchor + (QPointF(self.rect().center()) + self.pan - anchor) * t)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(dest, pix, QRectF(pix.rect()))
        painter.end()

    def wheelEvent(self, event) -> None:  # noqa: N802
        target = getattr(self, "goal", self.zoom) * 1.15 ** (event.angleDelta().y() / 120)
        self.goal = max(1.0, min(6.0, target))

        def scale(z: float) -> None:
            self.zoom = z
            if z <= 1.001:
                self.pan = QPointF()
            self.update()

        tween(self, "zoom", self.zoom, self.goal, 120, scale)
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.drag = (event.position(), self.pan)
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self.drag is not None and self.zoom > 1.0:
            self.pan = self.drag[1] + event.position() - self.drag[0]
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self.drag and (event.position() - self.drag[0]).manhattanLength() < 5:
            self.dismiss_image()
        self.drag = None

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if hasattr(self, "dismiss"):
            self.dismiss.move(max(0, self.width() - 52), 16)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self.setGeometry(obj.rect())
            self.fit()
        return False

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.dismiss_image()
        elif event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right) and not self.closing:
            if self._on_step is not None:
                direction = 1 if event.key() == Qt.Key.Key_Right else -1
                self._on_step(self, direction)
        event.accept()

    def closeEvent(self, event) -> None:  # noqa: N802
        parent = self.parentWidget()
        if parent is not None:
            parent.removeEventFilter(self)
        if self._on_closed is not None:
            self._on_closed(self)
        super().closeEvent(event)
