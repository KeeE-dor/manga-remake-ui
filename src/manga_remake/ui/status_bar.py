"""Fixed 36px bottom status bar with clean idle state and remake progress/ETA."""
from __future__ import annotations

from typing import Callable

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPainter
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from .theme import DARK_PALETTE, Palette
from .widgets import StatusPill

Translator = Callable[[str, str], str]


def format_eta(seconds: float, tr: Translator) -> str:
    """Format remaining seconds into compact Chinese or English duration."""
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return tr(f"{sec}秒", f"{sec}s")
    if sec < 3600:
        m, s = divmod(sec, 60)
        return tr(f"{m}分{s:02d}秒", f"{m}m {s:02d}s")
    h, rem = divmod(sec, 3600)
    m, _s = divmod(rem, 60)
    return tr(f"{h}小时{m:02d}分", f"{h}h {m:02d}m")


class _ElidedLabel(QLabel):
    """Single-line label that elides overflow visually without expanding layout width."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWordWrap(False)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        text = self.text()
        if not text:
            return
        elided = self.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideRight, max(0, self.width())
        )
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(
            self.rect(),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            elided,
        )


class StatusBarWidget(QFrame):
    """36px bottom chrome bar: empty when idle, progress + pace + controls while running."""

    retryRequested = pyqtSignal()
    pauseRequested = pyqtSignal()
    detailsRequested = pyqtSignal()
    stopRequested = pyqtSignal()

    def __init__(
        self,
        tr: Translator | None = None,
        palette: Palette | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._tr: Translator = tr or (lambda cn, _en: cn)
        self._palette = palette or DARK_PALETTE
        self._running = False
        self._remaking = False
        self._paused = False
        self._pausable = False
        self._done = 0
        self._total = 0
        self._avg_sec: float | None = None
        self._eta_sec: float | None = None
        self._retry_count = 0
        self._status_text = ""
        self._status_tone = "high"
        self._status_tooltip = ""

        self.setObjectName("statusBar")
        self.setFixedHeight(36)

        # Hidden compatibility widgets preserved for existing caller references.
        self.badge = StatusPill(self._tr("就绪", "Ready"), "high", self._palette, self)
        self.badge.hide()
        self.info: QLabel = _ElidedLabel(self)
        self.info.hide()
        self.retry_btn = self._make_btn(self._tr("仅重试失败页", "Retry failed"), self.retryRequested)
        self.retry_btn.hide()
        self.details_btn = self._make_btn(self._tr("详情", "Details"), self.detailsRequested)
        self.details_btn.hide()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setSpacing(12)

        self.progress = QProgressBar(self)
        self.progress.setObjectName("remakeProgress")
        self.progress.setFixedHeight(8)
        self.progress.setTextVisible(False)
        self.progress.hide()
        layout.addWidget(self.progress, 1)

        self._spacer = QWidget(self)
        self._spacer.setFixedHeight(1)
        self._spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._spacer.hide()
        layout.addWidget(self._spacer, 1)

        self.pace_label = QLabel(self)
        self.pace_label.setObjectName("remakePace")
        self.pace_label.hide()
        layout.addWidget(self.pace_label)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(6)

        self.pause_btn = self._make_btn(self._tr("暂停", "Pause"), self.pauseRequested)
        self.pause_btn.hide()

        self.stop = self._make_btn(self._tr("停止", "Cancel"), self.stopRequested)
        self.stop.setProperty("variant", "danger")
        self.stop.setEnabled(False)
        self.stop.hide()

        actions.addWidget(self.pause_btn)
        actions.addWidget(self.stop)
        layout.addLayout(actions)

        self.apply_palette(self._palette)

    def _make_btn(self, label: str, signal: pyqtSignal) -> QPushButton:
        btn = QPushButton(label, self)
        btn.setFixedHeight(24)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(signal.emit)
        return btn

    def set_status(self, text: str, tone: str = "high", tooltip: str = "") -> None:
        self._status_text = text
        self._status_tone = tone
        self._status_tooltip = tooltip
        self.badge.setText(text)
        self.badge.set_tone(tone, self._palette)
        self.badge.setToolTip(tooltip)

    def _format_pace(self) -> str:
        tr = self._tr
        if self._avg_sec is not None and self._eta_sec is not None:
            eta = format_eta(self._eta_sec, tr)
            core = tr(
                f"{self._done}/{self._total} · 平均 {self._avg_sec:.2f} 秒/页 · 预计剩余 {eta}",
                f"{self._done}/{self._total} · Avg {self._avg_sec:.2f} s/page · ETA {eta}",
            )
        elif self._total > 0:
            core = tr(
                f"{self._done}/{self._total} · 计算预计时间中…",
                f"{self._done}/{self._total} · Estimating…",
            )
        else:
            core = tr("准备重嵌…", "Preparing…")
        return f"{tr('已暂停 · ', 'Paused · ')}{core}" if self._paused else core

    def set_running(
        self,
        active: bool,
        done: int = 0,
        total: int = 0,
        pace: str = "",
        paused: bool = False,
        pausable: bool = False,
        *,
        remaking: bool = False,
        avg_sec: float | None = None,
        eta_sec: float | None = None,
    ) -> None:
        del pace
        self._running = bool(active)
        self._remaking = bool(active and remaking)
        self._paused = bool(active and paused)
        self._pausable = bool(active and pausable)
        self._done = max(0, int(done))
        self._total = max(0, int(total))
        self._avg_sec = avg_sec
        self._eta_sec = eta_sec

        self.stop.setEnabled(self._running)
        self.stop.setVisible(self._running)
        self.pause_btn.setVisible(self._remaking and self._pausable)
        self.pause_btn.setText(self._tr("继续", "Resume") if self._paused else self._tr("暂停", "Pause"))
        self._spacer.setVisible(self._running and not self._remaking)

        if self._remaking:
            if self._total > 0:
                self.progress.setRange(0, self._total)
                self.progress.setValue(max(0, min(self._done, self._total)))
            else:
                self.progress.setRange(0, 0)
            self.progress.show()
            self.pace_label.setText(self._format_pace())
            self.pace_label.show()
        else:
            self.progress.hide()
            self.pace_label.hide()
            self.pace_label.clear()

    def set_retry_count(self, count: int) -> None:
        self._retry_count = max(0, int(count))
        self.retry_btn.setText(
            self._tr(f"仅重试失败页 ({self._retry_count})", f"Retry failed ({self._retry_count})")
        )
        self.retry_btn.hide()

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.setStyleSheet(
            f"QFrame#statusBar {{ background-color: {palette.bg_chrome}; "
            f"border-top: 1px solid {palette.border}; }}"
        )
        self.badge.apply_palette(palette)
        self._spacer.setStyleSheet("background: transparent;")
        self.pace_label.setStyleSheet(
            f"QLabel#remakePace {{ color: {palette.text_main}; font-size: 12px; background: transparent; }}"
        )
        self.progress.setStyleSheet(
            f"QProgressBar#remakeProgress {{ background-color: {palette.bg_panel}; "
            f"border: 1px solid {palette.border}; border-radius: 4px; "
            f"min-height: 8px; max-height: 8px; }}"
            f"QProgressBar#remakeProgress::chunk {{ background-color: {palette.accent}; border-radius: 3px; }}"
        )
        self.pause_btn.setStyleSheet(
            f"QPushButton {{ background-color: {palette.bg_hover}; color: {palette.text_main}; "
            f"border: 1px solid {palette.border}; border-radius: 6px; padding: 2px 10px; }}"
            f"QPushButton:hover {{ background-color: {palette.bg_panel}; }}"
        )
        self.stop.setStyleSheet(
            f"QPushButton {{ background-color: {palette.danger}; color: {palette.danger_text}; "
            f"border: 1px solid {palette.danger}; border-radius: 6px; padding: 2px 10px; font-weight: 600; }}"
            f"QPushButton:hover {{ background-color: {palette.danger_hover}; border-color: {palette.danger_hover}; }}"
            f"QPushButton:disabled {{ background-color: transparent; color: {palette.text_subtle}; "
            f"border: 1px solid {palette.border}; font-weight: 400; }}"
        )

    def retranslate(self, tr: Translator) -> None:
        self._tr = tr
        self.pause_btn.setText(tr("继续", "Resume") if self._paused else tr("暂停", "Pause"))
        self.stop.setText(tr("停止", "Cancel"))
        if self._remaking:
            self.pace_label.setText(self._format_pace())
