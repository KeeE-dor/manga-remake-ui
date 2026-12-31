"""Reusable Rust-parity UI primitives with live Palette switching."""
from __future__ import annotations

import math
from pathlib import Path

from PyQt6.QtCore import (
    QEasingCurve,
    QEvent,
    QPoint,
    QRect,
    QRectF,
    QSize,
    Qt,
    QVariantAnimation,
    pyqtSignal,
)
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .anim import (
    AnimationDriver,
    apply_dropdown_frame,
    clamp_popup_rect,
    driver_for,
)
from .rail_icons import draw_rail_item
from .theme import DARK_PALETTE, MONO_FONT, Palette


def _should_animate(widget: QWidget) -> bool:
    from PyQt6.QtGui import QGuiApplication

    drv = driver_for(widget)
    if drv is not None and drv.anim.reduce_motion:
        return False
    return widget.isVisible() and QGuiApplication.platformName() != "offscreen"


def _set_dimmed(widget: QWidget, enabled: bool) -> None:
    if enabled:
        widget.setGraphicsEffect(None)
        return
    effect = QGraphicsOpacityEffect(widget)
    effect.setOpacity(0.45)
    widget.setGraphicsEffect(effect)


class ToggleSwitch(QCheckBox):
    """40x22 pill toggle switch with 18x18 white thumb and 120ms transition."""

    def __init__(self, palette: Palette | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self._palette = palette or DARK_PALETTE
        self._pos = 0.0
        self.setFixedSize(40, 22)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(120)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_value)
        self.toggled.connect(self._on_toggled)

    def _on_anim_value(self, value: object) -> None:
        self._pos = float(value)
        self.update()

    def _on_toggled(self, checked: bool) -> None:
        target = 1.0 if checked else 0.0
        self._anim.stop()
        if not _should_animate(self):
            self._pos = target
            self.update()
            return
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(target)
        self._anim.start()

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(40, 22)

    def hitButton(self, pos) -> bool:  # noqa: N802
        return self.rect().contains(pos)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            painter.setOpacity(0.45)
        p = self._palette
        track_rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        if self.isChecked():
            painter.setBrush(QColor(p.accent))
            painter.setPen(Qt.PenStyle.NoPen)
        else:
            painter.setBrush(QColor(p.checkbox_border))
            painter.setPen(QPen(QColor(p.checkbox_border), 1.0))
        painter.drawRoundedRect(track_rect, 11.0, 11.0)
        thumb_x = 2.0 + self._pos * 18.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(QRectF(thumb_x, 2.0, 18.0, 18.0))


class StepperControl(QFrame):
    """Bordered +/- numeric stepper wrapping an arrowless spinbox."""

    valueChanged = pyqtSignal(object)

    def __init__(
        self,
        palette: Palette | None = None,
        *,
        float_mode: bool = False,
        prefix: str = "",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._palette = palette or DARK_PALETTE
        self._float_mode = float_mode
        self.setObjectName("stepperControl")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 3, 6, 3)
        layout.setSpacing(6)
        self._prefix = QLabel(prefix)
        self._prefix.setVisible(bool(prefix))
        self._dec_btn = QPushButton("−")
        self._dec_btn.setFixedSize(24, 22)
        self._dec_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._inc_btn = QPushButton("+")
        self._inc_btn.setFixedSize(24, 22)
        self._inc_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._spin = self._make_spinbox(float_mode)
        layout.addWidget(self._prefix)
        layout.addWidget(self._dec_btn)
        layout.addWidget(self._spin, 1)
        layout.addWidget(self._inc_btn)
        self._dec_btn.clicked.connect(self._spin.stepDown)
        self._inc_btn.clicked.connect(self._spin.stepUp)
        self.apply_palette(self._palette)

    def _make_spinbox(self, float_mode: bool) -> QAbstractSpinBox:
        spin = QDoubleSpinBox() if float_mode else QSpinBox()
        spin.setProperty("stepper", "true")
        spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        spin.setMinimumWidth(44)
        spin.valueChanged.connect(self.valueChanged.emit)
        return spin

    def value(self) -> int | float:
        return self._spin.value()

    def setValue(self, value: int | float) -> None:  # noqa: N802
        self._spin.setValue(float(value) if self._float_mode else int(round(value)))

    def setRange(self, lo: int | float, hi: int | float) -> None:  # noqa: N802
        if self._float_mode:
            self._spin.setRange(float(lo), float(hi))
        else:
            self._spin.setRange(int(lo), int(hi))

    def setSingleStep(self, step: int | float) -> None:  # noqa: N802
        self._spin.setSingleStep(float(step) if self._float_mode else int(step))

    def setDecimals(self, decimals: int) -> None:  # noqa: N802
        if self._float_mode:
            self._spin.setDecimals(decimals)
            return
        if decimals <= 0:
            return
        cur = float(self._spin.value())
        lo, hi = float(self._spin.minimum()), float(self._spin.maximum())
        step = float(self._spin.singleStep())
        new_spin = self._make_spinbox(True)
        new_spin.setDecimals(decimals)
        new_spin.setRange(lo, hi)
        new_spin.setSingleStep(step)
        new_spin.setValue(cur)
        self._dec_btn.clicked.disconnect()
        self._inc_btn.clicked.disconnect()
        self.layout().replaceWidget(self._spin, new_spin)
        self._spin.deleteLater()
        self._spin = new_spin
        self._float_mode = True
        self._dec_btn.clicked.connect(self._spin.stepDown)
        self._inc_btn.clicked.connect(self._spin.stepUp)
        self.apply_palette(self._palette)

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.setStyleSheet(
            f"QFrame#stepperControl {{ background-color: {palette.bg_panel}; "
            f"border: 1px solid {palette.border}; border-radius: 8px; }}"
        )
        self._prefix.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        btn_qss = (
            f"QPushButton {{ background-color: {palette.bg_hover}; color: {palette.text_main}; "
            f"border: none; border-radius: 4px; padding: 0px; }}"
            f"QPushButton:hover {{ border: 1px solid {palette.border}; }}"
            f"QPushButton:disabled {{ color: {palette.text_subtle}; }}"
        )
        self._dec_btn.setStyleSheet(btn_qss)
        self._inc_btn.setStyleSheet(btn_qss)
        self._spin.setStyleSheet(
            f"background: transparent; border: none; padding: 1px 4px; "
            f"color: {palette.text_main}; font-family: {MONO_FONT}; font-weight: 600;"
        )


class SliderTrack(QSlider):
    """6px track with accent fill and 12x12 white thumb with 2px accent ring."""

    def __init__(self, palette: Palette | None = None, parent: QWidget | None = None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._palette = palette or DARK_PALETTE
        self.setFixedHeight(20)
        self.setMinimumWidth(96)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.update()

    def _value_from_x(self, x: float) -> int:
        span = max(1, self.maximum() - self.minimum())
        usable = max(1.0, self.width() - 12.0)
        ratio = max(0.0, min(1.0, (x - 6.0) / usable))
        return round(self.minimum() + ratio * span)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self.setValue(self._value_from_x(event.position().x()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if event.buttons() & Qt.MouseButton.LeftButton and self.isEnabled():
            self.setValue(self._value_from_x(event.position().x()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        p = self._palette
        span = max(1, self.maximum() - self.minimum())
        ratio = max(0.0, min(1.0, (self.value() - self.minimum()) / span))
        track_y = (self.height() - 6.0) / 2.0
        track_rect = QRectF(0.5, track_y, self.width() - 1.0, 6.0)
        painter.setBrush(QColor(p.bg_hover))
        painter.setPen(QPen(QColor(p.checkbox_border), 1.0))
        painter.drawRoundedRect(track_rect, 3.0, 3.0)
        fill_w = max(0.0, ratio * (self.width() - 12.0) + 6.0)
        if ratio > 0.0:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(p.accent))
            painter.drawRoundedRect(QRectF(0.0, track_y, fill_w, 6.0), 3.0, 3.0)
        thumb_x = ratio * (self.width() - 12.0)
        thumb_y = (self.height() - 12.0) / 2.0
        painter.setBrush(QColor("#ffffff"))
        painter.setPen(QPen(QColor(p.accent), 2.0))
        painter.drawEllipse(QRectF(thumb_x + 1.0, thumb_y + 1.0, 10.0, 10.0))


class BrushSlider(QWidget):
    """Labeled toolbar slider with -/+ buttons and fixed-width mono readout."""

    valueChanged = pyqtSignal(int)

    def __init__(
        self,
        label: str = "",
        minimum: int = 0,
        maximum: int = 100,
        value: int = 0,
        step: int = 1,
        unit: str = "",
        palette: Palette | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._palette = palette or DARK_PALETTE
        self._step = max(1, step)
        self._unit = unit
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._label = QLabel(label)
        self._label.setVisible(bool(label))
        self._dec_btn = QPushButton("−")
        self._dec_btn.setFixedSize(24, 24)
        self._dec_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.track = SliderTrack(self._palette)
        self.track.setRange(minimum, maximum)
        self._inc_btn = QPushButton("+")
        self._inc_btn.setFixedSize(24, 24)
        self._inc_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._readout = QLabel()
        self._readout.setFixedWidth(40)
        self._readout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self._label)
        layout.addWidget(self._dec_btn)
        layout.addWidget(self.track, 1)
        layout.addWidget(self._inc_btn)
        layout.addWidget(self._readout)
        self._dec_btn.clicked.connect(lambda: self.setValue(self.value() - self._step))
        self._inc_btn.clicked.connect(lambda: self.setValue(self.value() + self._step))
        self.track.valueChanged.connect(self._on_track_changed)
        self.setValue(value)
        self.apply_palette(self._palette)

    def set_compact(self, compact: bool):
        self._dec_btn.setVisible(not compact)
        self._inc_btn.setVisible(not compact)
        self.track.setMinimumWidth(28 if compact else 52)
        self.layout().setSpacing(3 if compact else 6)

    def _on_track_changed(self, value: int) -> None:
        self._readout.setText(f"{value}{self._unit}")
        self.valueChanged.emit(value)

    def value(self) -> int:
        return self.track.value()

    def setValue(self, value: int) -> None:  # noqa: N802
        clamped = max(self.track.minimum(), min(self.track.maximum(), int(value)))
        self.track.setValue(clamped)
        self._readout.setText(f"{clamped}{self._unit}")

    def setRange(self, minimum: int, maximum: int) -> None:  # noqa: N802
        self.track.setRange(minimum, maximum)
        self._readout.setText(f"{self.track.value()}{self._unit}")

    def setEnabled(self, enabled: bool) -> None:  # noqa: N802
        super().setEnabled(enabled)
        _set_dimmed(self, enabled)

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self._label.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        self._readout.setStyleSheet(
            f"color: {palette.text_main}; font-family: {MONO_FONT}; background: transparent;"
        )
        btn_qss = (
            f"QPushButton {{ background-color: {palette.bg_card}; color: {palette.text_main}; "
            f"border: 1px solid {palette.border}; border-radius: 5px; padding: 0px; }}"
            f"QPushButton:hover {{ background-color: {palette.bg_hover}; }}"
        )
        self._dec_btn.setStyleSheet(btn_qss)
        self._inc_btn.setStyleSheet(btn_qss)
        self.track.apply_palette(palette)


class StatusPill(QLabel):
    """Semantic status capsule supporting high/mid/low/accent/neutral tones."""

    def __init__(
        self,
        text: str = "",
        tone: str = "neutral",
        palette: Palette | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(text, parent)
        self._palette = palette or DARK_PALETTE
        self._tone = tone
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set_tone(tone, self._palette)

    def set_tone(self, tone: str, palette: Palette | None = None) -> None:
        if palette is not None:
            self._palette = palette
        self._tone = tone
        p = self._palette
        mapping = {
            "high": (p.heat_high_bg, p.heat_high_text, "none"),
            "mid": (p.heat_mid_bg, p.heat_mid_text, "none"),
            "low": (p.heat_low_bg, p.heat_low_text, "none"),
            "accent": (p.primary, p.accent_text, "none"),
            "neutral": (p.bg_panel, p.text_muted, f"1px solid {p.border}"),
        }
        bg, fg, border = mapping.get(tone, mapping["neutral"])
        self.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: {border}; "
            f"border-radius: 6px; padding: 2px 8px; font-weight: 600;"
        )

    def apply_palette(self, palette: Palette) -> None:
        self.set_tone(self._tone, palette)


class _RailHover(QVariantAnimation):
    """Play one gesture per pointer entry, returning to the resting glyph."""

    def __init__(self, widget):
        super().__init__(widget)
        self.setDuration(420)
        self.setStartValue(0.0)
        self.setEndValue(1.0)
        self.valueChanged.connect(lambda _: widget.update())
        widget.installEventFilter(self)

    def eventFilter(self, widget, event):
        if event.type() == QEvent.Type.Enter and widget.isEnabled():
            driver = driver_for(widget)
            if not (driver and driver.anim.reduce_motion):
                self.stop()
                self.start()
        elif event.type() in (QEvent.Type.Leave, QEvent.Type.Hide):
            self.stop()
            widget.update()
        return False

    def phase(self):
        return self.currentValue() if self.state() == self.State.Running else 0.0


class FolderCard(QFrame):
    """Sidebar footer directory card with click-to-pick and drag-drop folder support."""

    clicked = pyqtSignal()
    folderDropped = pyqtSignal(str)

    def __init__(self, palette: Palette | None = None, parent: QWidget | None = None, *, glyph: str):
        super().__init__(parent)
        self._palette = palette or DARK_PALETTE
        self._prefix = ""
        self._path = ""
        self.glyph = glyph
        self.reveal = 1.0
        self._gesture = _RailHover(self)
        self._drag_active = False
        self.setObjectName("folderCard")
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(40)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.apply_palette(self._palette)

    def set_path(self, prefix: str, path: str) -> None:
        self._prefix = prefix
        self._path = path.strip()
        self.setAccessibleName(prefix)
        self.setToolTip(f"{prefix}: {self._path}" if self._path else prefix)
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        fg = self._palette.text_main if self._path or self.underMouse() else self._palette.text_muted
        label = self._prefix
        if self._path:
            label += ': ' + (Path(self._path).name or self._path)
        draw_rail_item(painter, self.rect(), self.glyph, label, QColor(fg), self.reveal, self._gesture.phase())

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
            return
        super().keyPressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if urls and urls[0].isLocalFile():
            self._drag_active = True
            self.apply_palette(self._palette)
            event.acceptProposedAction()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self._drag_active = False
        self.apply_palette(self._palette)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        self._drag_active = False
        self.apply_palette(self._palette)
        urls = event.mimeData().urls()
        if not urls or not urls[0].isLocalFile():
            return
        self.folderDropped.emit(urls[0].toLocalFile())
        event.acceptProposedAction()

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        border = palette.accent if self._drag_active else "transparent"
        self.setStyleSheet(
            f"QFrame#folderCard {{ background-color: {palette.bg_hover}; "
            f"border: 1px solid {border}; border-radius: 8px; }}"
            f"QFrame#folderCard:hover {{ border: 1px solid {palette.accent if self._drag_active else palette.border}; }}"
            f"QFrame#folderCard:focus {{ border: 1px solid {palette.accent}; }}"
        )


class NavButton(QPushButton):
    """36px sidebar navigation button with 3x16px accent bar when checked."""

    def __init__(
        self,
        text: str = "",
        palette: Palette | None = None,
        parent: QWidget | None = None,
        *,
        managed_indicator: bool = False,
        glyph: str,
    ):
        super().__init__(text, parent)
        self.glyph = glyph
        self._gesture = None if glyph == 'menu' else _RailHover(self)
        self.reveal = 1.0
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._palette = palette or DARK_PALETTE
        self._hovered = False
        self._managed_indicator = bool(managed_indicator)
        self.setCheckable(True)
        self.setFixedHeight(36)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.update()

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        p = self._palette
        checked = self.isChecked()
        if self._managed_indicator:
            if self._hovered and not checked:
                bg = QColor(p.bg_hover)
                bg.setAlpha(140)
                painter.setBrush(bg)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(QRectF(self.rect()), 8.0, 8.0)
        else:
            if checked or self._hovered:
                bg = QColor(p.bg_hover)
                if not checked:
                    bg.setAlpha(140)
                painter.setBrush(bg)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(QRectF(self.rect()), 8.0, 8.0)
            if checked:
                painter.setBrush(QColor(p.accent))
                painter.setPen(Qt.PenStyle.NoPen)
                bar_y = (self.height() - 16.0) / 2.0
                painter.drawRoundedRect(QRectF(8.0, bar_y, 3.0, 16.0), 2.0, 2.0)
        font = QFont(self.font())
        font.setWeight(QFont.Weight.DemiBold if checked else QFont.Weight.Normal)
        painter.setFont(font)
        fg = p.accent_text_fg if checked else (p.text_main if self._hovered or self.hasFocus() else p.text_muted)
        phase = self._gesture.phase() if self._gesture else 0.0
        draw_rail_item(painter, self.rect(), self.glyph, self.text(), QColor(fg), self.reveal, phase)


class SettingRow(QWidget):
    """Single horizontal settings row (18x12px padding) with optional divider."""

    def __init__(
        self,
        title: str,
        widget: QWidget,
        tooltip: str = "",
        palette: Palette | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._palette = palette or DARK_PALETTE
        self._has_divider = False
        self.widget = widget
        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 12, 18, 12)
        layout.setSpacing(16)
        self._title = QLabel(title)
        self._title.setObjectName("subTitle")
        self._title.setWordWrap(True)
        if tooltip:
            self._title.setToolTip(tooltip)
        layout.addWidget(self._title)
        if widget.sizePolicy().horizontalPolicy() != QSizePolicy.Policy.Expanding:
            layout.addStretch(1)
        layout.addWidget(widget)
        self.apply_palette(self._palette)

    def set_divider(self, visible: bool) -> None:
        self._has_divider = visible
        self.update()

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self._title.setStyleSheet(f"color: {palette.text_main}; background: transparent;")
        if hasattr(self.widget, "apply_palette"):
            self.widget.apply_palette(palette)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if not self._has_divider:
            return
        painter = QPainter(self)
        painter.setPen(QPen(QColor(self._palette.border), 1.0))
        y = self.height() - 1
        painter.drawLine(0, y, self.width(), y)


class SettingCard(QFrame):
    """12px-radius grouped settings card that manages row dividers automatically."""

    def __init__(self, palette: Palette | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self._palette = palette or DARK_PALETTE
        self._rows: list[SettingRow] = []
        self.setObjectName("settingCard")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)
        self.apply_palette(self._palette)

    def add_row(self, title: str, widget: QWidget, tooltip: str = "") -> SettingRow:
        if self._rows:
            self._rows[-1].set_divider(True)
        row = SettingRow(title, widget, tooltip, self._palette, self)
        row.set_divider(False)
        self._rows.append(row)
        self._layout.addWidget(row)
        return row

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.setStyleSheet(
            f"QFrame#settingCard {{ background-color: {palette.bg_card}; "
            f"border: 1px solid {palette.border}; border-radius: 12px; }}"
        )
        for row in self._rows:
            row.apply_palette(palette)


class SubTabBar(QWidget):
    """Horizontal settings tab bar with spring-animated 28x2.5px accent underline."""

    currentChanged = pyqtSignal(int)

    def __init__(self, palette: Palette | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self._palette = palette or DARK_PALETTE
        self._tabs: list[QPushButton] = []
        self._current = -1
        self._driver: AnimationDriver | None = None
        self._anim_pos = 0.0
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 10)
        self._layout.setSpacing(12)
        self._layout.addStretch(1)
        self.apply_palette(self._palette)

    def bind_driver(self, driver: AnimationDriver | None) -> None:
        if self._driver is driver:
            return
        if self._driver is not None:
            try:
                self._driver.frameAdvanced.disconnect(self._on_anim_frame)
            except TypeError:
                pass
        self._driver = driver
        if driver is not None:
            if self._current >= 0:
                driver.anim.settings_tab.snap(float(self._current))
                self._anim_pos = float(self._current)
            driver.frameAdvanced.connect(self._on_anim_frame)
            self.update()

    def _on_anim_frame(self) -> None:
        if self._driver is None:
            return
        pos = self._driver.anim.settings_tab.pos
        if abs(pos - self._anim_pos) > 1e-4:
            self._anim_pos = pos
            self.update()

    def add_tab(self, label: str) -> int:
        idx = len(self._tabs)
        btn = QPushButton(label, self)
        btn.setCheckable(True)
        btn.setMinimumWidth(60)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(lambda: self.set_current_index(idx))
        self._layout.insertWidget(idx, btn)
        self._tabs.append(btn)
        if self._current < 0:
            self.set_current_index(0)
        else:
            self._refresh_tab_styles()
        return idx

    def current_index(self) -> int:
        return self._current

    def set_current_index(self, index: int) -> None:
        if not (0 <= index < len(self._tabs)):
            return
        if index == self._current:
            self._tabs[index].setChecked(True)
            if self._driver is not None:
                self._driver.set_settings_target(index)
            return
        first_init = self._current < 0
        self._current = index
        for idx, btn in enumerate(self._tabs):
            btn.setChecked(idx == index)
        self._refresh_tab_styles()
        if self._driver is not None:
            if first_init:
                self._driver.anim.settings_tab.snap(float(index))
                self._anim_pos = float(index)
            else:
                self._driver.set_settings_target(index)
                self._anim_pos = self._driver.anim.settings_tab.pos
        else:
            self._anim_pos = float(index)
        self.update()
        self.currentChanged.emit(index)

    def _refresh_tab_styles(self) -> None:
        p = self._palette
        for idx, btn in enumerate(self._tabs):
            active = idx == self._current
            weight = 600 if active else 400
            fg = p.text_main if active else p.text_muted
            btn.setStyleSheet(
                f"QPushButton {{ background: transparent; border: none; padding: 2px 6px; "
                f"color: {fg}; font-weight: {weight}; }}"
                f"QPushButton:hover {{ color: {p.text_main}; }}"
            )

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self._refresh_tab_styles()
        self.update()

    def _indicator_x(self) -> float | None:
        if not self._tabs:
            return None
        last = len(self._tabs) - 1
        pos = max(0.0, min(float(last), self._anim_pos))
        lo = int(math.floor(pos))
        hi = min(last, lo + 1)
        frac = pos - lo
        cx_lo = self._tabs[lo].geometry().center().x()
        cx_hi = self._tabs[hi].geometry().center().x()
        return (cx_lo + (cx_hi - cx_lo) * frac) - 14.0

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        p = self._palette
        y = self.height() - 1
        painter.setPen(QPen(QColor(p.border), 1.0))
        painter.drawLine(0, y, self.width(), y)
        ind_x = self._indicator_x()
        if ind_x is not None:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(p.accent))
            painter.drawRoundedRect(QRectF(ind_x, self.height() - 3.0, 28.0, 2.5), 1.25, 1.25)


class AnimatedComboBox(QComboBox):
    """QComboBox with crisp chevron and 160 ms ease-out pull-out popup animation."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._dropdown_id = f"combo_{id(self)}"
        self._popup_open = False
        self._popup_target = QRect()
        self._popup_upward = False
        self._popup_watched = False
        self._connected_driver: AnimationDriver | None = None

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(self.palette().buttonText().color(), 1.3))
        x, y = self.width() - 16, self.height() // 2
        if self._popup_open:
            painter.drawLine(x - 3, y + 1, x, y - 2)
            painter.drawLine(x, y - 2, x + 3, y + 1)
        else:
            painter.drawLine(x - 3, y - 1, x, y + 2)
            painter.drawLine(x, y + 2, x + 3, y - 1)

    def _connect_driver(self, driver: AnimationDriver | None) -> None:
        if self._connected_driver is driver:
            return
        if self._connected_driver is not None:
            try:
                self._connected_driver.frameAdvanced.disconnect(self._sync_popup_frame)
            except TypeError:
                pass
        self._connected_driver = driver
        if driver is not None:
            driver.frameAdvanced.connect(self._sync_popup_frame)

    def showPopup(self) -> None:  # noqa: N802
        drv = driver_for(self)
        pre_popup = self.view().window() if self.view() is not None else None
        if (
            drv is not None
            and not drv.anim.reduce_motion
            and pre_popup is not None
            and pre_popup is not self.window()
        ):
            pre_popup.setWindowOpacity(0.0)
        super().showPopup()
        popup = self.view().window() if self.view() is not None else None
        if popup is None:
            return
        if not self._popup_watched:
            popup.installEventFilter(self)
            self._popup_watched = True
        anchor = QRect(self.mapToGlobal(QPoint(0, 0)), self.size())
        target, upward = clamp_popup_rect(popup.geometry(), anchor, prefer_above=False)
        popup.setGeometry(target)
        self._popup_target = target
        self._popup_upward = upward
        self._popup_open = True
        self.update()
        self._connect_driver(drv)
        if drv is None:
            popup.clearMask()
            popup.setWindowOpacity(1.0)
            return
        drv.open_dropdown(self._dropdown_id, self.hidePopup)
        self._sync_popup_frame()

    def _sync_popup_frame(self) -> None:
        if not self._popup_open or self._connected_driver is None:
            return
        popup = self.view().window() if self.view() is not None else None
        if popup is None or not popup.isVisible():
            self._finish_popup_close()
            return
        drv = self._connected_driver
        progress = drv.anim.dropdown_progress(self._dropdown_id)
        opacity, slide_px, height_ratio = drv.anim.dropdown_visual(self._dropdown_id)
        apply_dropdown_frame(
            popup, self._popup_target, self._popup_upward, opacity, slide_px, height_ratio, progress
        )

    def _finish_popup_close(self) -> None:
        was_open = self._popup_open
        self._popup_open = False
        popup = self.view().window() if self.view() is not None else None
        if popup is not None:
            popup.clearMask()
            popup.setWindowOpacity(1.0)
        if self._connected_driver is not None:
            self._connected_driver.close_dropdown(self._dropdown_id)
        if was_open:
            self.update()

    def hidePopup(self) -> None:  # noqa: N802
        self._finish_popup_close()
        super().hidePopup()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() in (QEvent.Type.Hide, QEvent.Type.Close):
            self._finish_popup_close()
        return super().eventFilter(obj, event)


class AnimatedMenu(QMenu):
    """QMenu with 160 ms ease-out pull-out animation and cross-screen clamping."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        anchor: QWidget | None = None,
        driver: AnimationDriver | None = None,
    ):
        super().__init__(parent)
        self._anchor = anchor
        self._dropdown_id = f"menu_{id(self)}"
        self._driver = driver
        self._connected_driver: AnimationDriver | None = None
        self._target_rect = QRect()
        self._upward = False
        self._animating = False

    def _connect_driver(self, driver: AnimationDriver | None) -> None:
        if self._connected_driver is driver:
            return
        if self._connected_driver is not None:
            try:
                self._connected_driver.frameAdvanced.disconnect(self._sync_frame)
            except TypeError:
                pass
        self._connected_driver = driver
        if driver is not None:
            driver.frameAdvanced.connect(self._sync_frame)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._anchor is not None:
            anchor_rect = QRect(self._anchor.mapToGlobal(QPoint(0, 0)), self._anchor.size())
        else:
            anchor_rect = QRect(self.pos(), QSize(1, 1))
        target, upward = clamp_popup_rect(self.geometry(), anchor_rect, prefer_above=False)
        self.setGeometry(target)
        self._target_rect = target
        self._upward = upward
        drv = self._driver or driver_for(self._anchor or self.parentWidget())
        self._connect_driver(drv)
        if drv is None:
            self.clearMask()
            self.setWindowOpacity(1.0)
            return
        self._animating = True
        drv.open_dropdown(self._dropdown_id, self.close)
        self._sync_frame()

    def _sync_frame(self) -> None:
        if not self._animating or self._connected_driver is None or not self.isVisible():
            return
        drv = self._connected_driver
        progress = drv.anim.dropdown_progress(self._dropdown_id)
        opacity, slide_px, height_ratio = drv.anim.dropdown_visual(self._dropdown_id)
        apply_dropdown_frame(
            self, self._target_rect, self._upward, opacity, slide_px, height_ratio, progress
        )

    def hideEvent(self, event) -> None:  # noqa: N802
        self._animating = False
        self.clearMask()
        self.setWindowOpacity(1.0)
        if self._connected_driver is not None:
            self._connected_driver.close_dropdown(self._dropdown_id)
            self._connect_driver(None)
        super().hideEvent(event)
