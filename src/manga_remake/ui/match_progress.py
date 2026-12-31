"""Centered match progress, independent of the batch export status bar."""
from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt, QVariantAnimation
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QSizePolicy, QVBoxLayout, QWidget

from .anim import driver_for

_STAGES = {
    '扫描底图': 'Scanning base images', '扫描顶图': 'Scanning top images',
    '加载模型': 'Loading model', '提取特征': 'Extracting features',
    '计算相似度': 'Calculating similarity', '分配配对': 'Assigning pairs',
    '算法匹配': 'AI matching', '名字匹配': 'Matching by name',
    '页数匹配': 'Matching by order', '匹配': 'Matching',
}


class _LoaderCircle(QWidget):
    def __init__(self, palette, parent):
        super().__init__(parent)
        self.setFixedSize(32, 32)
        self.color = QColor(palette.accent)
        self.spin = QVariantAnimation(self)
        self.spin.setDuration(900)
        self.spin.setStartValue(0)
        self.spin.setEndValue(360)
        self.spin.setLoopCount(-1)
        self.spin.valueChanged.connect(lambda _: self.update())
        self._driver = None

    def _sync_motion(self):
        if self.isVisible() and not (self._driver and self._driver.anim.reduce_motion):
            self.spin.start()
        else:
            self.spin.stop()

    def showEvent(self, event):
        super().showEvent(event)
        if not self._driver:
            self._driver = driver_for(self)
            if self._driver:
                self._driver.frameAdvanced.connect(self._sync_motion)
        self._sync_motion()

    def hideEvent(self, event):
        self.spin.stop()
        super().hideEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(self.color, 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(QRectF(3, 3, 26, 26), (90 - self.spin.currentValue()) * 16, 282 * 16)


class MatchProgress(QWidget):
    def __init__(self, tr, palette, parent):
        super().__init__(parent)
        self._tr = tr
        self.loader = _LoaderCircle(palette, self)
        self.progress = QProgressBar(self)
        self.progress.setTextVisible(False)
        self.progress.setMaximumWidth(248)
        self.progress.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.count = QLabel(self)
        self.detail = QLabel(self)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addStretch(1)
        row.addWidget(self.progress, 8)
        row.addWidget(self.count)
        row.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setSpacing(12)
        layout.addStretch()
        layout.addWidget(self.loader, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addLayout(row)
        layout.addWidget(self.detail)
        layout.addStretch()
        self.apply_palette(palette)
        self.set_progress('', 0, 0, '')

    def apply_palette(self, palette):
        self.loader.color = QColor(palette.accent)
        self.loader.update()
        self.progress.setStyleSheet(
            f'QProgressBar {{ background: {palette.border}; border: none; border-radius: 2px; }}'
            f'QProgressBar::chunk {{ background: {palette.accent}; border-radius: 2px; }}'
        )
        self.count.setStyleSheet(f'color: {palette.text_main}; background: transparent;')
        self.detail.setStyleSheet(f'color: {palette.text_muted}; background: transparent;')

    def retranslate(self, tr):
        self._tr = tr
        self._refresh_detail()

    def set_progress(self, stage: str, current: int, total: int, filename: str):
        self._stage, self._filename = stage, filename
        current = max(0, min(current, total))
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(current)
        self.count.setText(f'{current} / {total}' if total > 0 else '— / —')
        self._refresh_detail()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_detail()

    def _refresh_detail(self):
        stage = self._stage
        label = self._tr(stage, _STAGES.get(stage, stage))
        value = self._filename or self._tr('准备中…', 'Preparing…')
        text = f'{label} · {value}' if label else value
        self.detail.setToolTip(text)
        self.detail.setText(self.detail.fontMetrics().elidedText(text, Qt.TextElideMode.ElideMiddle, self.detail.width()))
