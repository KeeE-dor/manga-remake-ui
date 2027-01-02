"""Compact bottom status bar with clean idle state and remake progress/ETA."""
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

from .batch_summary import BatchSummary
from .theme import CORAL, DARK_PALETTE, Palette
from .transport import TransportButton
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
    """Bottom chrome bar: always visible, progress + pace + controls while running."""

    clearResultFilter = pyqtSignal()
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
        self._environment = None
        self._cpu_reason = ""
        self._running = False
        self._remaking = False
        self._paused = False
        self._pausable = False
        self._done = 0
        self._total = 0
        self._breakdown = ""
        self._avg_sec: float | None = None
        self._eta_sec: float | None = None
        self._retry_count = 0
        self._last_running_state = None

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

        self.counter = QLabel(self)
        self.counter.hide()
        layout.addWidget(self.counter)
        self.progress = QProgressBar(self)
        self.progress.setObjectName("remakeProgress")
        self.progress.setFixedHeight(5)
        self.progress.setFixedWidth(180)
        self.progress.setTextVisible(False)
        self.progress.hide()
        layout.addWidget(self.progress)

        self.pace_label = _ElidedLabel(self)
        self.pace_label.setObjectName("remakePace")
        self.pace_label.hide()
        layout.addWidget(self.pace_label, 1)
        self.editor_info = QLabel()
        self.editor_info.setObjectName("muted")
        self.editor_info.hide()
        layout.addWidget(self.editor_info)
        self.summary = BatchSummary(self)
        layout.addWidget(self.summary, 1)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(6)

        self.pause_btn = TransportButton("pause", self._palette, self)
        self.pause_btn.clicked.connect(self.pauseRequested.emit)
        self.pause_btn.hide()

        self.stop = TransportButton("stop", self._palette, self)
        self.stop.clicked.connect(self.stopRequested.emit)
        self._sync_actions()
        self.stop.setEnabled(False)
        self.stop.hide()

        actions.addWidget(self.pause_btn)
        actions.addWidget(self.stop)
        layout.addLayout(actions)

        self.dismiss = QPushButton("×", self)
        self.dismiss.setAccessibleName(self._tr("关闭", "Dismiss"))
        self.dismiss.setFixedSize(24, 24)
        self._failure_summary = None
        self.dismiss.clicked.connect(self.dismiss_result)
        self.dismiss.hide()
        layout.addWidget(self.details_btn)
        layout.addWidget(self.retry_btn)
        layout.addWidget(self.dismiss)
        self._stopping = False
        self.apply_palette(self._palette)

    def _make_btn(self, label: str, signal: pyqtSignal) -> QPushButton:
        btn = QPushButton(label, self)
        btn.setFixedHeight(24)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(signal.emit)
        return btn

    def set_status(self, text: str, tone: str = "high", tooltip: str = "") -> None:
        self.badge.setText(text)
        self.badge.set_tone(tone, self._palette)
        self.badge.setToolTip(tooltip)

    def _times(self, model, export):
        return self._tr(f"模型加载 {model:.1f} 秒 · 导出 {export:.1f} 秒",
                        f"Model load {model:.1f}s · Export {export:.1f}s")

    def _format_pace(self) -> str:
        tr = self._tr
        if self._avg_sec is None or self._eta_sec is None:
            return tr("正在估算…", "Estimating…") if self._total else tr("准备中…", "Preparing…")
        eta = format_eta(self._eta_sec, tr)
        return tr(f"{self._avg_sec:.1f} 秒/页　剩余 {eta}", f"{self._avg_sec:.1f} s/page   {eta} left")

    def _refresh_progress(self):
        p = self._palette
        title = self._tr("已暂停", "Paused") if self._paused else self._tr("重嵌中", "Remaking")
        digits = ""
        if self._total:
            digits = (f'　<b style="color:{p.heat_mid_text if self._paused else p.accent}">{self._done}</b>'
                      f'<span style="color:{p.text_muted}"> / {self._total}</span>')
        self.counter.setText(f'<span style="color:{p.text_main}">{title}</span>{digits}')
        self.counter.show()
        self.pace_label.setText(self._format_pace())
        for widget in (self.counter, self.progress, self.pace_label):
            widget.setToolTip(self._breakdown)
        self.pace_label.show()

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
        model_sec=0.0, export_sec=0.0,
    ) -> None:
        del pace
        state = (
            bool(active),
            max(0, int(done)),
            max(0, int(total)),
            bool(active and paused),
            bool(active and pausable),
            bool(active and remaking),
            avg_sec,
            eta_sec,
            float(model_sec) if active and remaking else 0.0,
            float(export_sec) if active and remaking else 0.0,
        )
        if (
            state == self._last_running_state
            and self.summary.isHidden()
            and self.dismiss.isHidden()
            and self.details_btn.isHidden()
        ):
            return
        if not self.summary.isHidden():
            self.summary.hide()
            self.setFixedHeight(36)
            self.clearResultFilter.emit()
        self.details_btn.hide()
        self.dismiss.hide()
        self.pace_label.setToolTip("")
        self.retry_btn.hide()
        if not active or not self._running:
            self._stopping = False
            self.pause_btn.setEnabled(True)
        was_paused = self._paused
        if active and self._stopping:
            return
        self._last_running_state = state
        self._running = bool(active)
        if not active:
            self.current_page = None
        from .motion import tween
        self._remaking = bool(active and remaking)
        if not self._remaking:
            self.counter.hide()
        self.editor_metrics(self.editor_info.text())
        self._paused = bool(active and paused)
        self._pausable = bool(active and pausable)
        self._done = max(0, int(done))
        self._total = max(0, int(total))
        self._breakdown = self._times(model_sec, export_sec) if remaking else ""
        self._avg_sec = avg_sec
        if not (self._paused and was_paused):
            self._eta_sec = eta_sec
        if active:
            self._tint("#efb452" if self._paused else CORAL)

        self.stop.setEnabled(self._running)
        self.stop.reveal(self._running)
        self.pause_btn.setVisible(self._remaking and self._pausable)
        self._sync_actions()

        if self._remaking:
            style = f"color: {self._palette.text_muted}; font-size: 12px; background: transparent;"
            if self.pace_label.styleSheet() != style:
                self.pace_label.setStyleSheet(style)
            if self._total > 0:
                from .widgets import _should_animate
                units = 100 if _should_animate(self) else 1
                self.progress.setRange(0, self._total * units)
                goal = max(0, min(self._done, self._total))
                if getattr(self, "_goal", None) != (goal, self._total, units):
                    self._goal = (goal, self._total, units)
                    tween(self, "progress", max(0, self.progress.value()), goal * units, 200,
                          lambda v: self.progress.setValue(round(v)))
            else:
                self.progress.setRange(0, 0)
            self.progress.show()
            self._refresh_progress()
        else:
            tween(self, "progress", 0, 0, 0, lambda _: None)
            self.progress.hide()
            self._goal = None
            self.progress.reset()
            self._show_idle_or_busy()

    def editor_metrics(self, text=""):
        self.editor_info.setText(text)
        self.editor_info.setVisible(bool(text) and self.width() >= 850 and self.dismiss.isHidden() and not self._remaking)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "dismiss"):
            self.editor_metrics(self.editor_info.text())

    def set_environment(self, result):
        self._last_running_state = None
        self._environment = result
        if not self._running and self.dismiss.isHidden() and self.details_btn.isHidden():
            self._show_idle_or_busy()

    def set_cpu_reason(self, reason: str) -> None:
        self._last_running_state = None
        self._cpu_reason = (reason or "").strip()
        if not self._running and self.dismiss.isHidden() and self.details_btn.isHidden():
            self._show_idle_or_busy()

    def _show_idle_or_busy(self):
        tr = self._tr
        issues = []
        if self._running:
            text = tr("处理中…", "Working…")
        elif self._environment is None:
            text = tr("正在检查运行环境…", "Checking environment…")
        else:
            missing, invalid, error = self._environment
            if error:
                issues.append(tr("环境检查失败", "Environment check failed") + " · " + error)
            if missing:
                issues.append(tr("缺少依赖", "Missing packages") + " · " + ", ".join(missing))
            if invalid:
                issues.append(tr("模型缺失或大小异常", "Missing or wrong-size models") + " · " + ", ".join(invalid))
            cpu_notice = f"CPU · {self._cpu_reason}" if self._cpu_reason else ""
            if cpu_notice and cpu_notice not in issues:
                issues.append(cpu_notice)
            text = "　".join(issues) or tr("就绪", "Ready")
        color = self._palette.heat_mid_text if issues else self._palette.text_muted
        self.pace_label.setStyleSheet(f"color: {color}; background: transparent;")
        self.pace_label.setText(text)
        self.pace_label.setToolTip(text if issues else "")
        self.pace_label.show()

    def show_message(self, message, error=False):
        if self._running and not error:
            return
        self._last_running_state = None
        if not self.summary.isHidden():
            self.dismiss_result()
        color = self._palette.heat_mid_text if error else self._palette.text_muted
        self.pace_label.setStyleSheet(f"color: {color}; background: transparent;")
        self.pace_label.setText(message.replace("\n", " "))
        self.pace_label.setToolTip(message)
        self.pace_label.show()
        self.details_btn.setVisible(error or len(message) > 60)

    def set_retry_count(self, count: int) -> None:
        self._retry_count = max(0, int(count))
        self.retry_btn.setText(
            self._tr(f"仅重试失败页 ({self._retry_count})", f"Retry failed ({self._retry_count})")
        )
        if self._failure_summary and self._failure_summary[4]:
            self.retry_btn.setText(self._tr("重试并另存新版本", "Retry as new versions"))
        # Retry remains available in the result details popover.

    def stopping(self):
        if self._stopping:
            return
        from .motion import tween
        self._last_running_state = None
        self._stopping = True
        self.counter.hide()
        self.stop.setEnabled(False)
        self.pause_btn.setEnabled(False)
        self.pace_label.setText(self._tr("正在停止…", "Stopping…"))
        self.pace_label.show()
        tween(self, "progress", 0, 0, 0, lambda _: None)
        if self.progress.maximum() == 0:
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
        self._tint("transparent", 150)

    def dismiss_result(self):
        self._last_running_state = None
        self._failure_summary = None
        self.set_running(False)

    def restore_result(self):
        if self._failure_summary and not self._running:
            self.result_banner(*self._failure_summary)

    def result_banner(self, ok, bad, elapsed, cancelled, conflicts=0, skipped=0, pending=0, review=0, timing=None):
        result = (ok, bad, elapsed, cancelled, conflicts, skipped, pending, review, timing)
        self._failure_summary = result if bad or conflicts or skipped or pending or review else None
        self._last_running_state = None
        self.set_running(False)
        self.setFixedHeight(42)
        self.pace_label.hide()
        self.editor_info.hide()
        self.dismiss.show()
        self.summary.present(result)
        self.set_retry_count(self._retry_count)

    def _tint(self, target, ms=180):
        from PyQt6.QtGui import QColor
        from .motion import tween
        if getattr(self, "_target", None) == target:
            return
        self._target = target
        start = getattr(self, "_ink", QColor(self._palette.accent))
        end = QColor(target)
        def paint(t):
            self._ink = QColor(*(round(a+(b-a)*t) for a,b in zip(start.getRgb(), end.getRgb())))
            self.progress.setStyleSheet(self._track.replace("INK", self._ink.name(QColor.NameFormat.HexArgb)))
        tween(self, "ink", 0, 1, ms, paint)

    def apply_palette(self, palette: Palette) -> None:
        self._last_running_state = None
        self._palette = palette
        self.setStyleSheet(
            f"QFrame#statusBar {{ background-color: {palette.bg_chrome}; "
            f"border-top: 1px solid {palette.border}; }}"
        )
        self.badge.apply_palette(palette)
        self.summary.refresh()
        self.dismiss.setCursor(Qt.CursorShape.PointingHandCursor)
        self.dismiss.setStyleSheet(
            f"QPushButton {{ border:0; border-radius:5px; background:transparent; color:{palette.text_muted}; "
            "font-size:18px; padding:0; }"
            f"QPushButton:hover {{ background:{palette.bg_hover}; color:{palette.text_main}; }}"
        )
        self.pace_label.setStyleSheet(
            f"QLabel#remakePace {{ color: {palette.text_main}; font-size: 12px; background: transparent; }}"
        )
        self._track = (
            f"QProgressBar#remakeProgress {{ background-color: {palette.border}; "
            f"border: none; border-radius: 2px; "
            f"min-height: 5px; max-height: 5px; }}"
            f"QProgressBar#remakeProgress::chunk {{ background-color: INK; border-radius: 2px; }}"
        )
        self._target = None
        self._tint("#efb452" if self._paused else CORAL, 0)
        self.pause_btn.apply_palette(palette)
        self.stop.apply_palette(palette)
        if self._remaking and not self._stopping:
            self._refresh_progress()
        if not self._running and self.dismiss.isHidden():
            self._show_idle_or_busy()

    def _sync_actions(self):
        self.pause_btn.set_kind("play" if self._paused else "pause")
        action = self._tr("继续", "Resume") if self._paused else self._tr("暂停", "Pause")
        for button, label in ((self.pause_btn, action), (self.stop, self._tr("停止", "Stop"))):
            if button.toolTip() != label:
                button.setToolTip(label)
                button.setAccessibleName(label)

    def retranslate(self, tr: Translator) -> None:
        self._last_running_state = None
        self._tr = tr
        self.summary.refresh()
        self._sync_actions()
        if self._remaking:
            self._refresh_progress()
        elif self.dismiss.isHidden() and not self._stopping:
            self._show_idle_or_busy()
