"""Fixed 36px bottom status bar with clean idle state and remake progress/ETA."""
from __future__ import annotations

from typing import Callable

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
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
    """36px bottom chrome bar: always visible, progress + pace + controls while running."""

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
        self.progress.setFixedWidth(140)
        layout.addWidget(self.progress)

        self.pace_label = _ElidedLabel(self)
        self.pace_label.setObjectName("remakePace")
        self.pace_label.hide()
        layout.addWidget(self.pace_label, 1)
        self.editor_info = QLabel()
        self.editor_info.setObjectName("muted")
        self.editor_info.hide()
        layout.addWidget(self.editor_info)
        layout.addStretch(0)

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
        self._result_timer = QTimer(self)
        self._result_timer.setSingleShot(True)
        self._result_timer.timeout.connect(self.dismiss_result)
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
        return self._tr(f" · 模型加载 {model:.1f} 秒 · 导出 {export:.1f} 秒",
                        f" · Model load {model:.1f}s · Export {export:.1f}s")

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
                f"{self._done}/{self._total} · 正在估算…",
                f"{self._done}/{self._total} · Estimating…",
            )
        else:
            core = tr("准备重嵌…", "Preparing…")
        page = getattr(self, "current_page", None)
        if page is not None:
            core += tr(f" · 当前第 {page} 页", f" · Page {page}")
        prefix = tr("已暂停 · ", "Paused · ") if self._paused else ""
        return prefix + core + self._breakdown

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
        self._result_timer.stop()
        self.details_btn.hide()
        self.dismiss.hide()
        self.editor_metrics(self.editor_info.text())
        self.pace_label.setToolTip("")
        self.retry_btn.hide()
        if not active or not self._running:
            self._stopping = False
            self.pause_btn.setEnabled(True)
        was_paused = self._paused
        if active and self._stopping:
            return
        self._running = bool(active)
        if not active:
            self.current_page = None
        from .motion import tween
        self._remaking = bool(active and remaking)
        self._paused = bool(active and paused)
        self._pausable = bool(active and pausable)
        self._done = max(0, int(done))
        self._total = max(0, int(total))
        self._breakdown = self._times(model_sec, export_sec) if remaking else ""
        self._avg_sec = avg_sec
        if not (self._paused and was_paused):
            self._eta_sec = eta_sec
        if active:
            self._tint("#efb452" if self._paused else self._palette.accent)

        self.stop.setEnabled(self._running)
        self.stop.reveal(self._running)
        self.pause_btn.setVisible(self._remaking and self._pausable)
        self._sync_actions()

        if self._remaking:
            style = f"color: {self._palette.text_main}; background: transparent;"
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
            self.pace_label.setText(self._format_pace())
            self.pace_label.setToolTip(self._format_pace())
            self.pace_label.show()
        else:
            tween(self, "progress", 0, 0, 0, lambda _: None)
            self.progress.hide()
            self._goal = None
            self.progress.reset()
            self._show_idle_or_busy()

    def editor_metrics(self, text=""):
        self.editor_info.setText(text)
        self.editor_info.setVisible(bool(text) and self.width() >= 850 and self.dismiss.isHidden())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "dismiss"):
            self.editor_metrics(self.editor_info.text())

    def set_environment(self, result):
        self._environment = result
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
            text = "　".join(issues) or tr("就绪", "Ready")
        color = self._palette.heat_mid_text if issues else self._palette.text_muted
        self.pace_label.setStyleSheet(f"color: {color}; background: transparent;")
        self.pace_label.setText(text)
        self.pace_label.setToolTip(text if issues else "")
        self.pace_label.show()

    def show_message(self, message, error=False):
        if self._running and not error:
            return
        if self._result_timer.isActive():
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
        self.retry_btn.setVisible(self._retry_count > 0 and self._failure_summary is not None and not self.dismiss.isHidden())

    def stopping(self):
        if self._stopping:
            return
        from .motion import tween
        self._stopping = True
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
        self._failure_summary = None
        self.set_running(False)

    def restore_result(self):
        if self._failure_summary and not self._running:
            self.result_banner(*self._failure_summary)

    def result_banner(self, ok, bad, elapsed, cancelled, conflicts=0, skipped=0, pending=0, review=0, timing=None):
        warn = bad or conflicts or skipped or pending or review
        self._failure_summary = (ok, bad, elapsed, cancelled, conflicts, skipped, pending, review, timing) if warn else None
        self.set_running(True)
        self._running = False
        self.stop.hide()
        color = "#a2a2ab" if cancelled else "#efb452" if warn else "#52cf94"
        self._tint(color)
        if not cancelled:
            self.progress.setRange(0, 1)
            self.progress.setValue(1)
            self.progress.show()
        title = self._tr("已取消", "Cancelled") if cancelled else self._tr("重嵌完成", "Finished")
        note = ""
        if review:
            note += self._tr(f" · {review} 张需复核", f" · {review} need review")
        if conflicts:
            note += self._tr(f" · {conflicts} 张输出冲突，已保留原文件", f" · {conflicts} output conflicts, originals kept")
        if pending:
            note += self._tr(f" · 另有 {pending} 张待重试", f" · {pending} other pages awaiting retry")
        if skipped:
            note += self._tr(f" · {skipped} 张跳过", f" · {skipped} skipped")
        m, s = divmod(round(elapsed), 60)
        self.pace_label.setText(self._tr(
            f"{title}　{ok} 张成功 · {bad} 张失败{note} · 耗时 {m} 分 {s} 秒",
            f"{title}   {ok} succeeded · {bad} failed{note} · {m}m {s}s") + (self._times(*timing) if timing else ""))
        self.pace_label.setStyleSheet(f"color: {color}; background: transparent;")
        self.pace_label.show()
        self.pace_label.setToolTip(self.pace_label.text())
        self.details_btn.setVisible(bool(warn))
        self.dismiss.show()
        self.editor_info.hide()
        self.set_retry_count(self._retry_count)
        if not warn:
            self._result_timer.start(5000 if timing else 1200)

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
        self._palette = palette
        self.setStyleSheet(
            f"QFrame#statusBar {{ background-color: {palette.bg_chrome}; "
            f"border-top: 1px solid {palette.border}; }}"
        )
        self.badge.apply_palette(palette)
        self.pace_label.setStyleSheet(
            f"QLabel#remakePace {{ color: {palette.text_main}; font-size: 12px; background: transparent; }}"
        )
        self._track = (
            f"QProgressBar#remakeProgress {{ background-color: {palette.bg_panel}; "
            f"border: 1px solid {palette.border}; border-radius: 4px; "
            f"min-height: 8px; max-height: 8px; }}"
            f"QProgressBar#remakeProgress::chunk {{ background-color: INK; border-radius: 3px; }}"
        )
        self._target = None
        self._tint("#efb452" if self._paused else palette.accent, 0)
        self.pause_btn.apply_palette(palette)
        self.stop.apply_palette(palette)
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
        self._tr = tr
        self._sync_actions()
        if self._remaking:
            self.pace_label.setText(self._format_pace())
            self.pace_label.setToolTip(self._format_pace())
        elif self.dismiss.isHidden() and not self._stopping:
            self._show_idle_or_busy()
