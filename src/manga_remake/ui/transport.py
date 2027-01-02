"""Batch and toolbar controls with Lucide icons (see THIRD_PARTY_NOTICES.md)."""
from __future__ import annotations

from functools import lru_cache
import math

from PyQt6.QtCore import QRectF, QSize, Qt, QVariantAnimation
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import QPushButton, QSizePolicy, QWidget

from .anim import driver_for
from .theme import Palette

# https://lucide.dev/icons/ — keep the pause bars separate for staggered motion.
_ICONS = {
    "play": ('<path d="M5 5a2 2 0 0 1 3.008-1.728l11.997 6.998a2 2 0 0 1 .003 3.458l-12 7A2 2 0 0 1 5 19z" />',),
    "pause": (
        '<rect x="5" y="3" width="5" height="18" rx="1" />',
        '<rect x="14" y="3" width="5" height="18" rx="1" />',
    ),
    "stop": ('<rect width="18" height="18" x="3" y="3" rx="2" />',),
}


_TOOLS = {
    "ellipsis": '<path d="M5 12h.1M12 12h.1M19 12h.1" stroke-width="3"/>',
    "columns": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M12 4v16"/>',
    "single": '<rect x="4" y="3" width="16" height="18" rx="2"/>',
    "collapse": '<path d="m9 6 6 6-6 6"/>',
    "expand": '<path d="m15 6-6 6 6 6"/>',
    "focus": '<path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5"/><circle cx="12" cy="12" r="3"/>',
    "filter": '<path d="M3 5h18M6 12h12M10 19h4"/>',
    "sort-up": '<path d="M8 20V4m-4 4 4-4 4 4M14 10h6m-6 5h4m-4 5h2"/>',
    "sort-down": '<path d="M8 4v16m-4-4 4 4 4-4M14 4h2m-2 5h4m-4 5h6"/>',
    "plus": '<path d="M5 12h14" /><path d="M12 5v14" />',
    "minus": '<path d="M5 12h14" />',
    "play": _ICONS["play"][0],
    "minimize-2": (
        '<path d="m14 10 7-7" /><path d="M20 10h-6V4" />'
        '<path d="m3 21 7-7" /><path d="M4 14h6v6" />'
    ),
    "square-pen": (
        '<path d="M12 3H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7" />'
        '<path d="M18.375 2.625a1 1 0 0 1 3 3l-9.013 9.014a2 2 0 0 1-.853.505l-2.873.84a.5.5 0 0 1-.62-.62l.84-2.873a2 2 0 0 1 .506-.852z" />'
    ),
    "refresh-ccw": (
        '<path d="M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8" />'
        '<path d="M3 3v5h5" />'
        '<path d="M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16" />'
        '<path d="M16 16h5v5" />'
    ),
    "lock-open": (
        '<rect width="18" height="11" x="3" y="11" rx="2" ry="2" />'
        '<path d="M7 11V7a5 5 0 0 1 9.9-1" />'
    ),
    "link": (
        '<path d="m11 6 1.5-1.5a5 5 0 0 1 8.415 3.51A5 5 0 0 1 19.5 11.5L18 13" />'
        '<path d="m13 18-1.5 1.5a5 5 0 0 1-8.415-3.51A5 5 0 0 1 4.5 12.5L6 11" />'
        '<path d="m9 15 6-6" />'
    ),
    "search": (
        '<path d="m21 21-4.34-4.34" />'
        '<circle cx="11" cy="11" r="8" />'
    ),
    "chevron-up": (
        '<path d="m18 15-6-6-6 6" />'
    ),
    "chevron-down": (
        '<path d="m6 9 6 6 6-6" />'
    ),
    "maximize-2": (
        '<path d="M15 3h6v6" />'
        '<path d="m21 3-7 7" />'
        '<path d="m3 21 7-7" />'
        '<path d="M9 21H3v-6" />'
    ),
    "fit-screen": (
        '<path d="M3 7V5a2 2 0 0 1 2-2h2" />'
        '<path d="M17 3h2a2 2 0 0 1 2 2v2" />'
        '<path d="M21 17v2a2 2 0 0 1-2 2h-2" />'
        '<path d="M7 21H5a2 2 0 0 1-2-2v-2" />'
        '<rect x="7" y="7" width="10" height="10" rx="1.5" />'
    ),
    "lock": (
        '<rect width="18" height="11" x="3" y="11" rx="2" ry="2" />'
        '<path d="M7 11V7a5 5 0 0 1 10 0v4" />'
    ),
    "link-off": (
        '<path d="M11.328 5.672 12.5 4.5a5 5 0 0 1 8.415 3.51A5 5 0 0 1 19.5 11.5l-1.172 1.172" />'
        '<path d="m13 18-1.5 1.5a5 5 0 0 1-8.415-3.51A5 5 0 0 1 4.5 12.5L6 11" />'
        '<path d="M14.828 9.172 15 9" />'
        '<path d="m2 2 20 20" />'
        '<path d="m9 15 3-3" />'
    ),
    "trash": (
        '<path d="M10 11v6" />'
        '<path d="M14 11v6" />'
        '<path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6" />'
        '<path d="M3 6h18" />'
        '<path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />'
    ),
    "list-x": (
        '<path d="M16 5H3" />'
        '<path d="M11 12H3" />'
        '<path d="M16 19H3" />'
        '<path d="m15.5 9.5 5 5" />'
        '<path d="m20.5 9.5-5 5" />'
    ),
    "save": (
        '<path d="M15.2 3a2 2 0 0 1 1.4.6l3.8 3.8a2 2 0 0 1 .6 1.4V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z" />'
        '<path d="M17 21v-7a1 1 0 0 0-1-1H8a1 1 0 0 0-1 1v7" />'
        '<path d="M7 3v4a1 1 0 0 0 1 1h7" />'
    ),
    "rename": (
        '<path d="M14.364 13.634a2 2 0 0 0-.506.854l-.837 2.87a.5.5 0 0 0 .62.62l2.87-.837a2 2 0 0 0 .854-.506l4.013-4.009a1 1 0 0 0-3.004-3.004z" />'
        '<path d="M14.123 7.858A1 1 0 0 1 14 7V2" />'
        '<path d="M20 19.645V20a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h8a2.4 2.4 0 0 1 1.704.706l2.516 2.516" />'
        '<path d="M8 18h1" />'
    ),
    "eraser": (
        '<path d="m3 12 9-9a2 2 0 0 1 3 0l6 6a2 2 0 0 1 0 3l-9 9H8l-5-5a3 3 0 0 1 0-4Z"/>'
        '<path d="m7 8 9 9M12 21h10"/>'
    ),
    "brush": (
        '<path d="m11 10 3 3" />'
        '<path d="M6.5 21A3.5 3.5 0 1 0 3 17.5a2.62 2.62 0 0 1-.708 1.792A1 1 0 0 0 3 21z" />'
        '<path d="M9.969 17.031 21.378 5.624a1 1 0 0 0-3.002-3.002L6.967 14.031" />'
    ),
    "opacity": (
        '<rect x="3" y="3" width="18" height="18" rx="3" />'
        '<rect x="4" y="4" width="8" height="16" fill="{color}" stroke="none" />'
        '<rect x="12" y="4" width="4" height="4" fill="{color}" stroke="none" />'
        '<rect x="16" y="8" width="4" height="4" fill="{color}" stroke="none" />'
        '<rect x="12" y="12" width="4" height="4" fill="{color}" stroke="none" />'
        '<rect x="16" y="16" width="4" height="4" fill="{color}" stroke="none" />'
    ),
    "loader-pinwheel": (
        '<path d="M22 12a1 1 0 0 1-10 0 1 1 0 0 0-10 0" />'
        '<path d="M7 20.7a1 1 0 1 1 5-8.7 1 1 0 1 0 5-8.6" />'
        '<path d="M7 3.3a1 1 0 1 1 5 8.6 1 1 0 1 0 5 8.6" />'
        '<circle cx="12" cy="12" r="10" />'
    ),
    "sun": (
        '<circle cx="12" cy="12" r="4" />'
        '<path d="M12 2v2" /><path d="M12 20v2" />'
        '<path d="m4.93 4.93 1.41 1.41" /><path d="m17.66 17.66 1.41 1.41" />'
        '<path d="M2 12h2" /><path d="M20 12h2" />'
        '<path d="m6.34 17.66-1.41 1.41" /><path d="m19.07 4.93-1.41 1.41" />'
    ),
    "moon": (
        '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" />'
    ),
    "monitor": (
        '<rect width="20" height="14" x="2" y="3" rx="2" />'
        '<line x1="8" x2="16" y1="21" y2="21" />'
        '<line x1="12" x2="12" y1="17" y2="21" />'
    ),
    "arrow-left-right": (
        '<path d="M8 3 4 7l4 4" />'
        '<path d="M4 7h16" />'
        '<path d="m16 21 4-4-4-4" />'
        '<path d="M20 17H4" />'
    ),
}


def _svg(part, color):
    body = part.replace("{color}", color)
    return QSvgRenderer((
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f'{body}</svg>'
    ).encode())


def icon_color(palette):
    return "#ffffff" if palette.bg_app == "#0f0f10" else palette.text_main


@lru_cache(maxsize=256)
def _cached_tool_svg(name: str, stroke: str) -> QSvgRenderer:
    return _svg(_TOOLS[name], stroke)


def tool_svg(name, palette, *, color: str | None = None):
    stroke = color or (palette.danger if name == "lock" else icon_color(palette))
    return _cached_tool_svg(name, stroke)


class LoadingSpinner(QWidget):
    """Rotating Lucide loader-pinwheel indicator (lucide-animated.com)."""

    def __init__(self, palette: Palette, size: int = 34, parent: QWidget | None = None):
        super().__init__(parent)
        self._palette = palette
        self._angle = 0.0
        self._svg = _svg(_TOOLS["loader-pinwheel"], palette.accent)
        self.setFixedSize(size, size)
        self._anim = QVariantAnimation(self)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(360.0)
        self._anim.setDuration(900)
        self._anim.setLoopCount(-1)
        self._anim.valueChanged.connect(self._on_tick)

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self._svg = _svg(_TOOLS["loader-pinwheel"], palette.accent)
        self.update()

    def _on_tick(self, value) -> None:
        self._angle = float(value)
        self.update()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        from .widgets import _should_animate
        if _should_animate(self):
            if self._anim.state() != QVariantAnimation.State.Running:
                self._anim.start()
        else:
            self._anim.stop()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._anim.stop()
        super().hideEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        half = self.width() / 2.0
        painter.translate(half, self.height() / 2.0)
        painter.rotate(self._angle)
        side = min(self.width(), self.height()) - 4.0
        self._svg.render(painter, QRectF(-side / 2.0, -side / 2.0, side, side))


class ToolbarButton(QPushButton):
    """Compact Lucide action with a persistent accent for active modes."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setFixedSize(30, 30)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._style_key = None

    def sizeHint(self):
        return QSize(30, 30)

    def configure(self, name, hint, palette, active=False, *, neutral=False):
        self.setToolTip(hint)
        self.setAccessibleName(hint)
        key = (name, palette, active, neutral)
        if self._style_key == key:
            return
        self._style_key = key
        self._normal = tool_svg(name, palette, color=icon_color(palette) if neutral else None)
        background = palette.bg_hover if active else "transparent"
        self.setStyleSheet(
            f"QPushButton, QPushButton:hover {{ background: {background}; border: none; padding: 0; border-radius: 6px; outline: none; }}"
            f"QPushButton:pressed:enabled {{ background: {palette.bg_hover}; }}"
        )
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._style_key is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            painter.setOpacity(0.35)
        ox = (self.width() - 18) / 2.0
        oy = (self.height() - 18) / 2.0 + (1.0 if self.isDown() else 0.0)
        self._normal.render(painter, QRectF(ox, oy, 18, 18))


class TransportButton(QPushButton):
    """Shared playback controls for the batch header and status bar."""

    def __init__(
        self,
        kind: str,
        palette: Palette,
        parent: QWidget | None = None,
        *,
        primary: bool = False,
        label: str = "",
        grouped: bool = False,
    ):
        super().__init__(parent)
        self._palette = palette
        self._primary = bool(primary)
        self._grouped = grouped
        self._label = label
        self.kind = ""
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setStyleSheet("background: transparent; border: none; outline: none;")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._sync_size()
        self._gesture = QVariantAnimation(self)
        self._gesture.setDuration(500)
        self._gesture.setStartValue(0.0)
        self._gesture.setEndValue(1.0)
        self._gesture.valueChanged.connect(lambda _: self.update())
        self.set_kind(kind)

    def _sync_size(self):
        if self._label:
            self.setMinimumSize(0, 32)
            self.setMaximumSize(16777215, 32)
        elif self._grouped:
            self.setFixedSize(36, 32)
        else:
            self.setFixedSize(28, 28)

    def set_label(self, label: str) -> None:
        if self._label == label:
            return
        self._label = label
        self._sync_size()
        self.apply_palette(self._palette)
        self.updateGeometry()

    def sizeHint(self) -> QSize:
        if self._label:
            text_w = self.fontMetrics().horizontalAdvance(self._label)
            return QSize(text_w + 46, max(32, self.minimumHeight()))
        return self.minimumSize()

    def reveal(self, active):
        # The header measures its children once per state change.
        self.setVisible(active)

    def set_kind(self, kind: str) -> None:
        if kind not in _ICONS:
            raise ValueError(f"Invalid transport icon: {kind}")
        if kind == self.kind:
            return
        from .motion import tween
        self._previous_kind = self.kind
        self._blend = 0.
        def mix(value):
            self._blend = value
            self.update()
        tween(self, "blend", 0., 1., 150, mix)
        self.kind = kind
        self._gesture.stop()
        self.apply_palette(self._palette)

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        color = palette.accent_text if self._primary and self._label else icon_color(palette)
        self._icons = [_svg(part, color) for part in _ICONS[self.kind]]
        self._previous = [_svg(part, color) for part in _ICONS.get(self._previous_kind, ())]
        if self._grouped:
            highlight = palette.heat_low_text if self.kind == "stop" else palette.accent_text_fg
            self._hover_icons = [_svg(part, highlight) for part in _ICONS[self.kind]]
        self._muted_icons = [_svg(part, palette.text_subtle) for part in _ICONS[self.kind]]
        self._danger_icons = [_svg(part, palette.heat_low_text) for part in _ICONS[self.kind]]
        self.update()

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        driver = driver_for(self)
        if self._grouped and not self._label:
            self.update()
            return
        if self.kind != "stop" and self.isEnabled() and not (driver and driver.anim.reduce_motion):
            self._gesture.start()
        self.update()

    def leaveEvent(self, event) -> None:
        self._gesture.stop()
        self.update()
        super().leaveEvent(event)

    def _paint_grouped(self, painter, hovered):
        if not self.isEnabled():
            painter.setOpacity(0.38)
        if not hovered:
            return self._icons
        pal = self._palette
        tint = QColor(pal.heat_low_text if self.kind == "stop" else pal.accent)
        tint.setAlpha(48 if self.isDown() else 26)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(tint)
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(2, 2, -2, -2), 6, 6)
        return self._hover_icons

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self._palette
        enabled = self.isEnabled()
        hovered = enabled and self.underMouse()
        compact = self._grouped and not self._label
        fg_color = pal.accent_text if self._primary else pal.text_main
        icons = self._icons

        if compact:
            icons = self._paint_grouped(p, hovered)
        elif self._primary:
            if not enabled:
                bg = pal.bg_hover
                p.setPen(QPen(QColor(pal.border), 1.0))
                fg_color = pal.text_subtle
                icons = self._muted_icons
            else:
                bg = pal.accent_hover if hovered else pal.primary
                p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(bg))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)
            if self.isDown() and enabled:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(0, 0, 0, 28))
                p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)
        elif self._label:
            if not enabled:
                p.setOpacity(0.45)
            if hovered and self.kind == "stop":
                bg = pal.heat_low_bg
                border = pal.heat_low_text
                fg_color = pal.heat_low_text
                icons = self._danger_icons
            else:
                bg = pal.bg_hover if not hovered else ("#2c2728" if pal.dark else "#e4e5e9")
                border = pal.border
            p.setPen(QPen(QColor(border), 1.0))
            p.setBrush(QColor(bg))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)
            if self.isDown() and enabled:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(0, 0, 0, 24))
                p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 8, 8)
        else:
            if not enabled:
                p.setOpacity(0.4)
            if enabled and self.isDown():
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(pal.bg_hover))
                p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 6, 6)

        icon_sz = 18.0 if compact else (15.0 if self._label else 20.0)
        gap = 6.0 if self._label else 0.0
        text_w = self.fontMetrics().horizontalAdvance(self._label) if self._label else 0.0
        total_w = icon_sz + gap + text_w
        icon_cx = (self.width() - total_w) / 2.0 + icon_sz / 2.0
        cy = self.height() / 2.0

        p.save()
        p.translate(icon_cx, cy)
        if compact and self.isDown() and enabled:
            p.scale(.94, .94)
        half = icon_sz / 2.0
        bounds = QRectF(-half, -half, icon_sz, icon_sz)
        opacity = p.opacity()
        if self._blend < 1 and enabled:
            p.setOpacity(opacity * (1 - self._blend))
            for icon in self._previous:
                icon.render(p, bounds)
            p.setOpacity(opacity * self._blend)
        active = self._gesture.state() == self._gesture.State.Running and enabled
        t = self._gesture.currentValue() if active else 0.0
        if self.kind == "play":
            p.translate(-1.5 * math.sin(2 * math.pi * t), 0)
            p.rotate(-10 * max(0, math.sin(2 * math.pi * t)))
        for index, icon in enumerate(icons):
            offset = 0.0
            if self.kind == "pause":
                phase = min(1.0, max(0.0, (t - index * 0.32) / 0.68))
                offset = 2.0 * math.sin(math.pi * phase) ** 2
            icon.render(p, bounds.translated(0, offset))
        p.restore()

        if self._label:
            p.setPen(QColor(fg_color))
            text_x = round(icon_cx + half + gap)
            p.drawText(QRectF(text_x, 0, self.width() - text_x, self.height()),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._label)
