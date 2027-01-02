"""Compact batch outcome and its timing popover."""
from PyQt6.QtCore import QPoint, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QFrame, QGraphicsOpacityEffect, QGridLayout, QHBoxLayout, QLabel,
    QMenu, QPushButton, QWidget, QWidgetAction,
)

from .motion import tween


def _chevron(color):
    pixmap = QPixmap(32, 32)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor(color), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.drawLine(4, 10, 8, 6)
    painter.drawLine(8, 6, 12, 10)
    painter.end()
    return QIcon(pixmap)


class BatchSummary(QFrame):
    filterRequested = pyqtSignal(str)

    def __init__(self, bar):
        super().__init__(bar)
        self.bar = bar
        self.result = None
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.setSpacing(6)
        self.icon = QLabel()
        self.icon.setFixedSize(18, 18)
        self.icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title = QLabel()
        self.row.addWidget(self.icon)
        self.row.addWidget(self.title)
        self.row.addSpacing(10)
        self.counts = {}
        for key in ("success", "failed", "needs_review", "conflict"):
            item = QPushButton() if key in ("needs_review", "conflict") else QLabel()
            if isinstance(item, QPushButton):
                item.clicked.connect(lambda _, k=key: self.filterRequested.emit(k))
                item.setCursor(Qt.CursorShape.PointingHandCursor)
            self.counts[key] = item
            self.row.addWidget(item)
        self.row.addStretch()
        self.elapsed = QLabel()
        self.details = QPushButton()
        self.details.setCursor(Qt.CursorShape.PointingHandCursor)
        self.details.clicked.connect(self.open_details)
        self.row.addWidget(self.elapsed)
        self.row.addWidget(self.details)
        self.fade = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self.fade)
        self.hide()

    def present(self, result):
        self.result = result
        self.refresh()
        self.show()
        tween(self, "result", 0, 1, 200, self.fade.setOpacity)

    def refresh(self):
        if self.result is None:
            return
        tr, p = self.bar._tr, self.bar._palette
        ok, bad, seconds, cancelled, conflicts, skipped, pending, review, timing = self.result
        self.setStyleSheet(f"""
            QLabel, QPushButton {{ background:transparent; border:none; color:{p.text_main}; }}
            QPushButton {{ padding: 3px 7px; border-radius:5px; min-height:18px; }}
            QPushButton:hover, QPushButton:focus {{ background:{p.bg_hover}; }}
            QPushButton[active="true"] {{ background:{p.bg_hover}; border:1px solid {p.border}; }}
        """)
        ink = p.text_muted if cancelled else p.heat_low_text if bad else p.heat_high_text
        self.icon.setStyleSheet(f"background:{ink}; color:{p.bg_chrome}; border-radius:9px; font-weight:bold;")
        self.icon.setText("–" if cancelled else "!" if bad else "✓")
        self.title.setText(tr("已取消", "Cancelled") if cancelled else tr("重嵌完成", "Finished"))
        self.title.setStyleSheet("font-weight:600;")
        self.elapsed.setStyleSheet(f"color:{p.text_muted};")
        self.elapsed.setText(tr("耗时 ", "Elapsed ") + self.duration(seconds))
        self.details.setIcon(_chevron(p.text_muted))
        self.details.setText(tr("详情", "Details"))
        self.stats = [
            (ok, tr("成功", "Succeeded"), p.heat_high_text),
            (bad, tr("失败", "Failed"), p.heat_low_text),
            (review, tr("待复核", "Review"), p.heat_mid_text),
            (conflicts, tr("输出冲突", "Conflicts"), p.text_muted),
        ]
        for item, (count, label, color) in zip(self.counts.values(), self.stats):
            item.setVisible(bool(count))
            item.setText(f"{count}  {label}")
            item.setStyleSheet(f"color:{color}; font-weight:500; padding:3px 6px;")
        self.counts["needs_review"].setToolTip(tr("成功中待复核的页面，点击筛选", "Filter successful pages needing review"))
        self.counts["conflict"].setToolTip(tr("已保留原文件，点击筛选", "Originals kept. Click to filter."))

    def duration(self, seconds):
        from .status_bar import format_eta
        return format_eta(seconds, self.bar._tr)

    def detail_rows(self):
        tr = self.bar._tr
        ok, bad, seconds, _, conflicts, skipped, pending, review, timing = self.result
        rows = [(label, str(n)) for n, label, _ in self.stats[:2]]
        rows.extend([(tr("其中待复核", "Review (included in success)"), str(review)),
                     (tr("输出冲突（已保留原文件）", "Conflicts (originals kept)"), str(conflicts))])
        if skipped:
            rows.append((tr("跳过", "Skipped"), str(skipped)))
        if pending:
            rows.append((tr("另有待重试", "Other retries"), str(pending)))
        rows.append((tr("总耗时", "Elapsed"), self.duration(seconds)))
        if timing:
            rows.extend([(tr("模型加载", "Model load"), tr(f"{timing[0]:.1f} 秒", f"{timing[0]:.1f}s")),
                         (tr("导出耗时", "Export"), tr(f"{timing[1]:.1f} 秒", f"{timing[1]:.1f}s"))])
        return rows

    def open_details(self):
        p = self.bar._palette
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.setStyleSheet(f"""
            QMenu {{ background:{p.bg_panel}; border:1px solid {p.border}; padding:5px; }}
            QMenu::item {{ padding:6px 12px; color:{p.text_main}; }}
            QMenu::item:selected {{ background:{p.bg_hover}; }}
            QLabel {{ color:{p.text_muted}; background:transparent; }}
        """)
        pane = QWidget()
        grid = QGridLayout(pane)
        grid.setContentsMargins(12, 10, 12, 10)
        grid.setHorizontalSpacing(36)
        grid.setVerticalSpacing(8)
        for i, (key, value) in enumerate(self.detail_rows()):
            grid.addWidget(QLabel(key), i, 0)
            number = QLabel(value)
            number.setStyleSheet(f"color:{p.text_main}; font-weight:600;")
            grid.addWidget(number, i, 1, Qt.AlignmentFlag.AlignRight)
        action = QWidgetAction(menu)
        action.setDefaultWidget(pane)
        menu.addAction(action)
        menu.addSeparator()
        menu.addAction(self.bar._tr("查看逐页记录", "Page records"), lambda: self.bar.detailsRequested.emit())
        if self.bar._retry_count:
            menu.addAction(self.bar.retry_btn.text(), lambda: self.bar.retryRequested.emit())
        size = menu.sizeHint()
        pos = self.details.mapToGlobal(self.details.rect().topRight())
        menu.popup(pos - QPoint(size.width(), size.height() + 6))
