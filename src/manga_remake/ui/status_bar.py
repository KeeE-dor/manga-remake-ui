"""Fixed 32px bottom status bar with semantic badge, progress, and action controls."""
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

from .theme import DARK_PALETTE, MONO_FONT, Palette
from .widgets import StatusPill

Translator = Callable[[str, str], str]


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
    """32px bottom chrome bar with semantic status pill, progress, and task actions."""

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
        self._paused = False
        self._retry_count = 0

        self.setObjectName("statusBar")
        self.setFixedHeight(32)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setSpacing(10)

        self.badge = StatusPill(self._tr("就绪", "Ready"), "high", self._palette, self)
        self.badge.setFixedHeight(20)
        layout.addWidget(self.badge)

        self.info: QLabel = _ElidedLabel(self)
        self.info.setObjectName("mono")
        layout.addWidget(self.info, 1)

        self.progress = QProgressBar(self)
        self.progress.setFixedSize(120, 4)
        self.progress.setTextVisible(False)
        self.progress.hide()
        layout.addWidget(self.progress)

        self.pace_label = QLabel(self)
        self.pace_label.setObjectName("subtle")
        self.pace_label.hide()
        layout.addWidget(self.pace_label)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(6)

        self.retry_btn = self._make_btn(self._tr("仅重试失败页", "Retry failed"), self.retryRequested)
        self.retry_btn.hide()

        self.pause_btn = self._make_btn(self._tr("暂停", "Pause"), self.pauseRequested)
        self.pause_btn.hide()

        self.details_btn = self._make_btn(self._tr("详情", "Details"), self.detailsRequested)
        self.details_btn.setProperty("variant", "ghost")

        self.stop = self._make_btn(self._tr("停止", "Cancel"), self.stopRequested)
        self.stop.setProperty("variant", "danger")
        self.stop.setEnabled(False)

        for btn in (self.retry_btn, self.pause_btn, self.details_btn, self.stop):
            actions.addWidget(btn)
        layout.addLayout(actions)

        self.apply_palette(self._palette)

    def _make_btn(self, label: str, signal: pyqtSignal) -> QPushButton:
        btn = QPushButton(label, self)
        btn.setFixedHeight(22)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(signal.emit)
        return btn

    def set_status(self, text: str, tone: str = "high", tooltip: str = "") -> None:
        self.badge.setText(text)
        self.badge.set_tone(tone, self._palette)
        self.badge.setToolTip(tooltip)

    def set_running(
        self,
        active: bool,
        done: int = 0,
        total: int = 0,
        pace: str = "",
        paused: bool = False,
        pausable: bool = False,
    ) -> None:
        self._running = active
        self._paused = paused
        self.stop.setEnabled(active)
        self.pause_btn.setVisible(active and pausable)
        self.pause_btn.setText(self._tr("继续", "Resume") if paused else self._tr("暂停", "Pause"))

        if active:
            if total > 0:
                self.progress.setRange(0, total)
                self.progress.setValue(max(0, min(done, total)))
            else:
                self.progress.setRange(0, 0)
            self.progress.show()
            self.pace_label.setText(pace)
            self.pace_label.setVisible(bool(pace))
            if paused:
                self.set_status(self._tr("已暂停", "Paused"), "mid")
            else:
                self.set_status(self._tr("运行", "Running"), "mid")
        else:
            self.progress.hide()
            self.pace_label.hide()
            self.pace_label.clear()
            self.set_status(self._tr("就绪", "Ready"), "high")

        self._sync_retry_visibility()

    def set_retry_count(self, count: int) -> None:
        if count == self._retry_count:
            return
        self._retry_count = max(0, int(count))
        self.retry_btn.setText(self._tr(f"仅重试失败页 ({count})", f"Retry failed ({count})"))
        self._sync_retry_visibility()

    def _sync_retry_visibility(self) -> None:
        self.retry_btn.setVisible(not self._running and self._retry_count > 0)

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.setStyleSheet(
            f"QFrame#statusBar {{ background-color: {palette.bg_chrome}; "
            f"border-top: 1px solid {palette.border}; }}"
        )
        self.badge.apply_palette(palette)
        self.info.setStyleSheet(
            f"color: {palette.text_muted}; font-family: {MONO_FONT}; background: transparent;"
        )
        self.pace_label.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        self.progress.setStyleSheet(
            f"QProgressBar {{ background-color: {palette.bg_panel}; border: none; border-radius: 2px; }}"
            f"QProgressBar::chunk {{ background-color: {palette.accent}; border-radius: 2px; }}"
        )
        self.retry_btn.setStyleSheet(
            f"QPushButton {{ background-color: {palette.heat_mid_bg}; color: {palette.heat_mid_text}; "
            f"border: none; border-radius: 6px; padding: 2px 10px; font-weight: 600; }}"
            f"QPushButton:hover {{ border: 1px solid {palette.heat_mid_text}; }}"
        )
        self.pause_btn.setStyleSheet(
            f"QPushButton {{ background-color: {palette.bg_hover}; color: {palette.text_main}; "
            f"border: 1px solid {palette.border}; border-radius: 6px; padding: 2px 10px; }}"
            f"QPushButton:hover {{ background-color: {palette.bg_panel}; }}"
        )
        self.details_btn.setStyleSheet(
            f"QPushButton {{ background-color: transparent; color: {palette.text_muted}; "
            f"border: 1px solid transparent; border-radius: 6px; padding: 2px 8px; }}"
            f"QPushButton:hover {{ background-color: {palette.bg_hover}; color: {palette.text_main}; }}"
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
        self.retry_btn.setText(tr("仅重试失败页", "Retry failed"))
        self.pause_btn.setText(tr("继续", "Resume") if self._paused else tr("暂停", "Pause"))
        self.details_btn.setText(tr("详情", "Details"))
        self.stop.setText(tr("停止", "Cancel"))
        if self._running:
            self.badge.setText(tr("已暂停", "Paused") if self._paused else tr("运行", "Running"))
        else:
            self.badge.setText(tr("就绪", "Ready"))
