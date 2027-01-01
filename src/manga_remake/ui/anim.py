"""Rust-parity UI animation primitives, scheduler, dropdown animator, and floating tooltip."""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import monotonic
from typing import Callable

from PyQt6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QGuiApplication, QRegion
from PyQt6.QtWidgets import QApplication, QFrame, QLabel, QVBoxLayout, QWidget

from ..storage.files import log
from .theme import DARK_PALETTE, Palette

TOOLTIP_DELAY = 1.000
TOOLTIP_FADE_DURATION = 0.240
DROPDOWN_OPEN_DURATION = 0.160

SPRING_STIFFNESS = 900.0
SPRING_DAMPING = 57.0
SPRING_POS_EPS = 0.004
SPRING_VEL_EPS = 0.03
SPRING_DT_MIN = 0.001
SPRING_DT_MAX = 0.05
SPRING_SUBSTEPS = 4

DROPDOWN_SLIDE_PX = 8.0
DROPDOWN_MIN_HEIGHT_RATIO = 0.2
DROPDOWN_MIN_HEIGHT_PX = 12.0
FRAME_INTERVAL_MS = 16


def ease_out_cubic(t: float) -> float:
    """Smooth cubic ease-out matching Rust `ui/anim.rs::ease_out_cubic`."""
    u = 1.0 - max(0.0, min(1.0, float(t)))
    return 1.0 - u * u * u


@dataclass
class Spring1D:
    """Near-critically damped 1D spring matching Rust `ui/anim.rs::Spring1D`."""

    pos: float
    vel: float
    target: float
    stiffness: float = SPRING_STIFFNESS
    damping: float = SPRING_DAMPING

    @classmethod
    def bouncy_tab(cls, initial: float = 0.0) -> Spring1D:
        val = float(initial)
        return cls(pos=val, vel=0.0, target=val, stiffness=SPRING_STIFFNESS, damping=SPRING_DAMPING)

    def set_target(self, target: float, *, instant: bool = False) -> None:
        self.target = float(target)
        if instant:
            self.pos = self.target
            self.vel = 0.0

    def snap(self, value: float) -> None:
        val = float(value)
        self.pos = val
        self.target = val
        self.vel = 0.0

    def is_settled(self) -> bool:
        return abs(self.target - self.pos) < SPRING_POS_EPS and abs(self.vel) < SPRING_VEL_EPS

    def step(self, dt: float) -> bool:
        """Advance using 4 Euler substeps for unconditional numerical stability."""
        if self.is_settled():
            self.pos = self.target
            self.vel = 0.0
            return False
        clamped_dt = max(SPRING_DT_MIN, min(SPRING_DT_MAX, float(dt)))
        sub_dt = clamped_dt / SPRING_SUBSTEPS
        for _ in range(SPRING_SUBSTEPS):
            accel = self.stiffness * (self.target - self.pos) - self.damping * self.vel
            self.vel += accel * sub_dt
            self.pos += self.vel * sub_dt
        if self.is_settled():
            self.pos = self.target
            self.vel = 0.0
            return False
        return True


class UiAnimations:
    """Centralized animation state matching Rust `UiAnimations` with injectable clock."""

    def __init__(
        self,
        sidebar_idx: int = 0,
        settings_idx: int = 0,
        *,
        clock: Callable[[], float] = monotonic,
        reduce_motion: bool = False,
    ) -> None:
        self._clock = clock
        self.reduce_motion = bool(reduce_motion)
        self.sidebar_tab = Spring1D.bouncy_tab(float(sidebar_idx))
        self.settings_tab = Spring1D.bouncy_tab(float(settings_idx))
        self.dropdown_id: str | None = None
        self.dropdown_opened_at: float | None = None
        self.tooltip_id: str | None = None
        self.tooltip_hover_started_at: float | None = None
        self._last_step: float | None = None

    def set_reduce_motion(self, enabled: bool) -> None:
        self.reduce_motion = bool(enabled)
        if self.reduce_motion:
            self.sidebar_tab.snap(self.sidebar_tab.target)
            self.settings_tab.snap(self.settings_tab.target)
            self._last_step = None

    def set_sidebar_target(self, idx: int) -> None:
        self.sidebar_tab.set_target(float(idx), instant=self.reduce_motion)

    def set_settings_target(self, idx: int) -> None:
        self.settings_tab.set_target(float(idx), instant=self.reduce_motion)

    def notify_dropdown_state(self, open_id: str | None) -> None:
        if self.dropdown_id == open_id:
            return
        self.dropdown_id = open_id
        self.dropdown_opened_at = self._clock() if open_id is not None else None
        if open_id is not None:
            self.clear_tooltip()

    def start_tooltip_hover(self, tooltip_id: str) -> None:
        if self.dropdown_id is not None or self.tooltip_id == tooltip_id:
            return
        self.tooltip_id = tooltip_id
        self.tooltip_hover_started_at = self._clock()

    def stop_tooltip_hover(self, tooltip_id: str) -> None:
        if self.tooltip_id == tooltip_id:
            self.clear_tooltip()

    def clear_tooltip(self) -> None:
        self.tooltip_id = None
        self.tooltip_hover_started_at = None

    def dropdown_progress(self, dropdown_id: str) -> float:
        if self.dropdown_id != dropdown_id:
            return 0.0
        if self.reduce_motion or self.dropdown_opened_at is None:
            return 1.0
        elapsed = max(0.0, self._clock() - self.dropdown_opened_at)
        return max(0.0, min(1.0, elapsed / DROPDOWN_OPEN_DURATION))

    def dropdown_visual(self, dropdown_id: str) -> tuple[float, float, float]:
        """Return `(opacity, slide_px_magnitude, height_ratio)` for an open dropdown."""
        if self.dropdown_id != dropdown_id:
            return 0.0, DROPDOWN_SLIDE_PX, DROPDOWN_MIN_HEIGHT_RATIO
        if self.reduce_motion:
            return 1.0, 0.0, 1.0
        eased = ease_out_cubic(self.dropdown_progress(dropdown_id))
        opacity = max(0.0, min(1.0, eased))
        slide = DROPDOWN_SLIDE_PX * (1.0 - eased)
        height_ratio = max(DROPDOWN_MIN_HEIGHT_RATIO, eased)
        return opacity, slide, height_ratio

    def tooltip_visual(self, tooltip_id: str) -> float | None:
        """Return opacity after a full second of uninterrupted hover."""
        if self.dropdown_id is not None or self.tooltip_id != tooltip_id:
            return None
        if self.tooltip_hover_started_at is None:
            return None
        elapsed = max(0.0, self._clock() - self.tooltip_hover_started_at)
        if elapsed < TOOLTIP_DELAY:
            return None
        if self.reduce_motion:
            return 1.0
        fade_t = max(0.0, min(1.0, (elapsed - TOOLTIP_DELAY) / TOOLTIP_FADE_DURATION))
        return ease_out_cubic(fade_t)

    def needs_frame(self) -> bool:
        """True only while a spring, dropdown pull-out, or tooltip fade is actively changing."""
        if self.reduce_motion:
            return False
        now = self._clock()
        if not self.sidebar_tab.is_settled() or not self.settings_tab.is_settled():
            return True
        if self.dropdown_opened_at is not None and (now - self.dropdown_opened_at) < DROPDOWN_OPEN_DURATION - 1e-9:
            return True
        if self.tooltip_hover_started_at is not None and self.dropdown_id is None:
            elapsed = now - self.tooltip_hover_started_at
            if TOOLTIP_DELAY - 1e-9 <= elapsed < TOOLTIP_DELAY + TOOLTIP_FADE_DURATION - 1e-9:
                return True
        return False

    def tooltip_wait_remaining(self) -> float | None:
        """Silent wait duration (seconds) before a hovered tooltip begins appearing."""
        if self.dropdown_id is not None or self.tooltip_hover_started_at is None:
            return None
        elapsed = max(0.0, self._clock() - self.tooltip_hover_started_at)
        if elapsed < TOOLTIP_DELAY:
            return TOOLTIP_DELAY - elapsed
        return None

    def step(self) -> bool:
        """Advance active animations by elapsed monotonic dt. Returns True if more frames needed."""
        if self.reduce_motion:
            self.sidebar_tab.snap(self.sidebar_tab.target)
            self.settings_tab.snap(self.settings_tab.target)
            self._last_step = None
            return False
        now = self._clock()
        dt = (1.0 / 60.0) if self._last_step is None else max(0.0, now - self._last_step)
        self._last_step = now
        active = self.sidebar_tab.step(dt)
        active = self.settings_tab.step(dt) or active
        if self.dropdown_opened_at is not None and (now - self.dropdown_opened_at) < DROPDOWN_OPEN_DURATION - 1e-9:
            active = True
        if self.tooltip_hover_started_at is not None and self.dropdown_id is None:
            elapsed = now - self.tooltip_hover_started_at
            if TOOLTIP_DELAY - 1e-9 <= elapsed < TOOLTIP_DELAY + TOOLTIP_FADE_DURATION - 1e-9:
                active = True
        if not active:
            self._last_step = None
        return active


class AnimationDriver(QObject):
    """Self-stopping Qt scheduler owning one frame timer and one one-shot tooltip timer."""

    frameAdvanced = pyqtSignal()

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        sidebar_idx: int = 0,
        settings_idx: int = 0,
        clock: Callable[[], float] = monotonic,
        reduce_motion: bool = False,
    ) -> None:
        super().__init__(parent)
        self.anim = UiAnimations(
            sidebar_idx, settings_idx, clock=clock, reduce_motion=reduce_motion
        )
        self._paused = False
        self._closed = False
        self._active_dropdown_close: Callable[[], None] | None = None
        self.frame_ticks = 0
        self.tooltip_timer_fires = 0

        self._frame_timer = QTimer(self)
        self._frame_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._frame_timer.setInterval(FRAME_INTERVAL_MS)
        self._frame_timer.timeout.connect(self._on_frame_tick)

        self._tooltip_timer = QTimer(self)
        self._tooltip_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._tooltip_timer.setSingleShot(True)
        self._tooltip_timer.timeout.connect(self._on_tooltip_ready)

    @property
    def frame_timer_active(self) -> bool:
        return self._frame_timer.isActive()

    @property
    def tooltip_timer_active(self) -> bool:
        return self._tooltip_timer.isActive()

    def set_reduce_motion(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self.anim.reduce_motion == enabled:
            return
        self.anim.set_reduce_motion(enabled)
        log("info", "ui_reduce_motion_changed", enabled=enabled)
        self.kick()
        self.frameAdvanced.emit()

    def set_sidebar_target(self, idx: int) -> None:
        self.anim.set_sidebar_target(idx)
        self.close_active_dropdown()
        self.clear_tooltip()
        self.kick()
        self.frameAdvanced.emit()

    def set_settings_target(self, idx: int) -> None:
        self.anim.set_settings_target(idx)
        self.close_active_dropdown()
        self.clear_tooltip()
        self.kick()
        self.frameAdvanced.emit()

    def open_dropdown(
        self, dropdown_id: str, close_cb: Callable[[], None] | None = None
    ) -> None:
        if self.anim.dropdown_id and self.anim.dropdown_id != dropdown_id:
            self.close_active_dropdown()
        self._active_dropdown_close = close_cb
        self.anim.notify_dropdown_state(dropdown_id)
        self._tooltip_timer.stop()
        self.kick()
        self.frameAdvanced.emit()

    def close_dropdown(self, dropdown_id: str | None = None) -> None:
        if dropdown_id is not None and self.anim.dropdown_id != dropdown_id:
            return
        self._active_dropdown_close = None
        self.anim.notify_dropdown_state(None)
        self.kick()
        self.frameAdvanced.emit()

    def close_active_dropdown(self) -> None:
        cb = self._active_dropdown_close
        self._active_dropdown_close = None
        self.anim.notify_dropdown_state(None)
        if cb is not None:
            cb()
        self.kick()

    def start_tooltip(self, tooltip_id: str) -> None:
        if self._closed or self._paused:
            return
        self.anim.start_tooltip_hover(tooltip_id)
        self.kick()

    def stop_tooltip(self, tooltip_id: str) -> None:
        if self.anim.tooltip_id != tooltip_id:
            return
        self.clear_tooltip()

    def clear_tooltip(self) -> None:
        had_tip = self.anim.tooltip_id is not None
        self.anim.clear_tooltip()
        self._tooltip_timer.stop()
        if had_tip:
            self.kick()
            self.frameAdvanced.emit()

    def kick(self) -> None:
        if self._closed or self._paused:
            self._frame_timer.stop()
            self._tooltip_timer.stop()
            return
        wait = self.anim.tooltip_wait_remaining()
        if wait is not None:
            self._tooltip_timer.start(max(1, round(wait * 1000)))
        else:
            self._tooltip_timer.stop()
        if self.anim.needs_frame():
            if not self._frame_timer.isActive():
                self._frame_timer.start()
        else:
            self._frame_timer.stop()
            self.anim._last_step = None

    def _on_frame_tick(self) -> None:
        if self._closed or self._paused:
            self._frame_timer.stop()
            return
        still_active = self.anim.step()
        self.frame_ticks += 1
        self.frameAdvanced.emit()
        if not still_active and not self.anim.needs_frame():
            self._frame_timer.stop()
            self.anim._last_step = None

    def _on_tooltip_ready(self) -> None:
        if self._closed or self._paused:
            return
        self.tooltip_timer_fires += 1
        remaining = self.anim.tooltip_wait_remaining()
        if remaining is not None:
            self._tooltip_timer.start(max(1, math.ceil(remaining * 1000)))
            return
        self.frameAdvanced.emit()
        self.kick()

    def pause(self) -> None:
        if self._paused:
            return
        self._paused = True
        self._frame_timer.stop()
        self._tooltip_timer.stop()
        self.close_active_dropdown()
        self.anim.clear_tooltip()
        self.anim._last_step = None
        self.frameAdvanced.emit()

    def resume(self) -> None:
        if self._closed or not self._paused:
            return
        self._paused = False
        self.kick()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._paused = True
        self._frame_timer.stop()
        self._tooltip_timer.stop()
        self._active_dropdown_close = None
        self.anim.notify_dropdown_state(None)
        self.anim.clear_tooltip()
        self.anim.sidebar_tab.snap(self.anim.sidebar_tab.target)
        self.anim.settings_tab.snap(self.anim.settings_tab.target)
        self.anim._last_step = None


def driver_for(widget: QWidget | None) -> AnimationDriver | None:
    """Locate the owning Window's AnimationDriver, if attached."""
    cur = widget
    while cur is not None:
        drv = getattr(cur, "anim_driver", None)
        if isinstance(drv, AnimationDriver):
            return drv
        cur = cur.parentWidget()
    return None


def clamp_popup_rect(
    rect: QRect, anchor_global: QRect, *, prefer_above: bool = False
) -> tuple[QRect, bool]:
    """Clamp a popup/tooltip rect to the anchor's screen available geometry."""
    screen = (
        QGuiApplication.screenAt(anchor_global.center())
        or QGuiApplication.primaryScreen()
    )
    if screen is None:
        return QRect(rect), prefer_above
    avail = screen.availableGeometry()
    w, h = rect.width(), rect.height()
    max_x = max(avail.left() + 4, avail.right() - w - 4)
    max_y = max(avail.top() + 4, avail.bottom() - h - 4)
    x = max(avail.left() + 4, min(rect.x(), max_x))
    above_y = anchor_global.top() - h - 4
    below_y = anchor_global.bottom() + 4
    if prefer_above:
        upward = above_y >= avail.top() + 4
        y = above_y if upward else min(below_y, max_y)
    else:
        upward = rect.bottom() <= anchor_global.top() + 2
        if not upward and below_y + h > avail.bottom() - 4 and above_y >= avail.top() + 4:
            upward = True
            y = above_y
        else:
            y = max(avail.top() + 4, min(rect.y(), max_y))
    return QRect(x, y, w, h), upward


def apply_dropdown_frame(
    popup: QWidget,
    target_rect: QRect,
    upward: bool,
    opacity: float,
    slide_px: float,
    height_ratio: float,
    progress: float,
) -> None:
    """Update only the visible clipped slice, vertical slide, and opacity of a popup."""
    if progress >= 1.0:
        had_mask = not popup.mask().isEmpty()
        if had_mask:
            popup.clearMask()
        popup.setWindowOpacity(1.0)
        if popup.pos() != target_rect.topLeft():
            popup.move(target_rect.topLeft())
        if had_mask:
            popup.update()
        return
    dy = round(slide_px) if upward else -round(slide_px)
    vis_h = max(int(DROPDOWN_MIN_HEIGHT_PX), min(target_rect.height(), round(target_rect.height() * height_ratio)))
    mask_y = target_rect.height() - vis_h if upward else 0
    popup.move(target_rect.x(), target_rect.y() + dy)
    popup.setWindowOpacity(max(0.0, min(1.0, opacity)))
    popup.setMask(QRegion(0, mask_y, target_rect.width(), vis_h))
    popup.update()


class FloatingTooltip(QFrame):
    """Dark high-contrast floating tooltip matching Rust `settings_view.rs` & DESIGN.md."""

    def __init__(
        self,
        palette: Palette | None = None,
        zoom: float = 1.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            parent,
            Qt.WindowType.ToolTip
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setObjectName("floatingTooltip")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._palette = palette or DARK_PALETTE
        self._zoom = float(zoom)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(0)
        self._label = QLabel(self)
        self._label.setWordWrap(True)
        self._label.setMaximumWidth(440)
        layout.addWidget(self._label)
        self.apply_palette(self._palette, self._zoom)

    def apply_palette(self, palette: Palette, zoom: float | None = None) -> None:
        self._palette = palette
        if zoom is not None:
            self._zoom = max(0.75, float(zoom))
        f_xs = max(11, round(12 * self._zoom))
        self.setStyleSheet(
            f"QFrame#floatingTooltip {{ background-color: {palette.tooltip_bg}; "
            f"border: 1px solid {palette.tooltip_border}; border-radius: 6px; }}"
        )
        self._label.setStyleSheet(
            f"color: {palette.tooltip_text}; background: transparent; font-size: {f_xs}px;"
        )
        self._label.setMaximumWidth(round(440 * max(1.0, self._zoom)))

    def present(self, anchor: QWidget, text: str, opacity: float, region: QRect | None = None) -> None:
        if self._label.text() != text:
            self._label.setText(text)
            self.adjustSize()
        region = region if region is not None else anchor.rect()
        top_left = anchor.mapToGlobal(region.topLeft())
        anchor_global = QRect(top_left, region.size())
        x = top_left.x() + (region.width() - self.width()) // 2
        desired = QRect(x, top_left.y() - self.height() - 6, self.width(), self.height())
        clamped, _ = clamp_popup_rect(desired, anchor_global, prefer_above=True)
        self.move(clamped.topLeft())
        self.setWindowOpacity(max(0.0, min(1.0, opacity)))
        if not self.isVisible():
            self.show()


class TooltipController(QObject):
    """Hover controller connecting registered widgets to `AnimationDriver` and `FloatingTooltip`."""

    def __init__(
        self,
        window: QWidget,
        driver: AnimationDriver,
        palette: Palette | None = None,
        zoom: float = 1.0,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._driver = driver
        self._closed = False
        self._targets: dict[str, QWidget] = {}
        self._ids: dict[int, str] = {}
        self._regions = {}
        self._hover_region = None
        self.popup = FloatingTooltip(palette, zoom, window)
        self._driver.frameAdvanced.connect(self._sync_popup)
        QApplication.instance().installEventFilter(self)

    def register(self, widget: QWidget, tooltip_id: str | None = None) -> str:
        existing = self._ids.get(id(widget))
        if existing is not None:
            if tooltip_id is None or tooltip_id == existing:
                return existing
            self._targets.pop(existing, None)
            self._targets[tooltip_id] = widget
            self._ids[id(widget)] = tooltip_id
            return tooltip_id
        key = tooltip_id or f"tip_{id(widget)}"
        old = self._targets.get(key)
        if old is not None:
            self._forget(id(old))
        self._targets[key] = widget
        self._ids[id(widget)] = key
        # A Qt-owned slot survives collection of the old Python controls during deleteLater.
        widget.setProperty("_mangaTooltipId", str(id(widget)))
        widget.destroyed.connect(self._destroyed)
        return key

    def register_view(self, view, action_at=None) -> None:
        """Use the same hover deadline for painted actions and model cell tips."""
        def hit_test(pos):
            index = view.indexAt(pos)
            if not index.isValid():
                return None
            if action_at and index.column() == 4:
                return action_at(pos)
            text = index.data(Qt.ItemDataRole.ToolTipRole)
            if not text:
                return None
            return str(text), view.visualRect(index).intersected(view.viewport().rect())

        view.setMouseTracking(True)
        view.viewport().setMouseTracking(True)
        self._regions[self.register(view.viewport())] = hit_test
        view.verticalScrollBar().valueChanged.connect(self.cancel)
        view.horizontalScrollBar().valueChanged.connect(self.cancel)
        view.model().modelAboutToBeReset.connect(self.cancel)

    @pyqtSlot()
    def _destroyed(self) -> None:
        if not self._closed:
            self._forget(int(self.sender().property("_mangaTooltipId")))

    def _forget(self, wid: int) -> None:
        key = self._ids.pop(wid, None)
        if key is None:
            return
        # Import builds the new controls before Qt delivers the old deferred deletes.
        if id(self._targets.get(key)) != wid:
            return
        self._targets.pop(key)
        self._regions.pop(key, None)
        if self._driver.anim.tooltip_id == key:
            self._driver.clear_tooltip()
            self.popup.hide()

    def apply_palette(self, palette: Palette, zoom: float | None = None) -> None:
        self.popup.apply_palette(palette, zoom)

    def cancel(self) -> None:
        if self._closed:
            return
        self._hover_region = None
        self._driver.clear_tooltip()
        self.popup.hide()

    def close(self) -> None:
        if self._closed:
            return
        self.cancel()
        # Children can still receive focus and leave events after the popup's deferred delete.
        self._closed = True
        QApplication.instance().removeEventFilter(self)
        self._driver.frameAdvanced.disconnect(self._sync_popup)
        self._targets.clear()
        self._regions.clear()
        self._ids.clear()
        self.popup.close()
        self.popup.deleteLater()

    def _sync_popup(self) -> None:
        if self._closed:
            return
        tip_id = self._driver.anim.tooltip_id
        if tip_id is None:
            if self.popup.isVisible():
                self.popup.hide()
            return
        opacity = self._driver.anim.tooltip_visual(tip_id)
        widget = self._targets.get(tip_id)
        if opacity is None or widget is None or not widget.isVisible():
            if self.popup.isVisible():
                self.popup.hide()
            return
        if tip_id in self._regions and self._hover_region:
            text, region = self._hover_region
        else:
            text, region = widget.toolTip().strip(), None
        if not text:
            self.cancel()
            return
        self.popup.present(widget, text, opacity, region)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if self._closed:
            return False
        etype = event.type()
        if obj is self._window:
            if etype in (QEvent.Type.WindowDeactivate, QEvent.Type.Hide, QEvent.Type.Close):
                self.cancel()
            return False
        tip_id = self._ids.get(id(obj))
        if tip_id is None:
            if etype not in (QEvent.Type.Enter, QEvent.Type.ToolTip):
                return False
            if not isinstance(obj, QWidget) or not self._window.isAncestorOf(obj):
                return False
            if not obj.toolTip().strip():
                return False
            tip_id = self.register(obj)
        if not isinstance(obj, QWidget):
            return False
        hit_test = self._regions.get(tip_id)
        if etype == QEvent.Type.ToolTip:
            return True
        if hit_test and etype in (QEvent.Type.Enter, QEvent.Type.MouseMove) and hasattr(event, "position"):
            region = hit_test(event.position().toPoint())
            if region != self._hover_region or self._driver.anim.tooltip_id != tip_id:
                self._driver.stop_tooltip(tip_id)
                self._hover_region = region
                if region is not None and not QApplication.mouseButtons():
                    self._driver.start_tooltip(tip_id)
            return False
        if etype == QEvent.Type.Enter:
            if not hit_test and obj.isVisible() and obj.toolTip().strip():
                self._driver.start_tooltip(tip_id)
        elif etype in (
            QEvent.Type.Leave,
            QEvent.Type.Hide,
            QEvent.Type.MouseButtonPress,
            QEvent.Type.Wheel,
            QEvent.Type.FocusOut,
        ):
            if self._driver.anim.tooltip_id != tip_id:
                return False
            self._driver.stop_tooltip(tip_id)
            if self.popup.isVisible():
                self.popup.hide()
        return False
