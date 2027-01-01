"""Rust-parity Remake view with responsive header, match table, and inline 320px candidate drawer."""
from __future__ import annotations

from typing import Callable

from PyQt6.QtCore import (
    QItemSelectionModel,
    QEvent,
    QPoint,
    QSize,
    QSortFilterProxyModel,
    Qt,
    pyqtSignal,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListView,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from .controls import combo
from .delegates import CandidateCardDelegate, MatchRowDelegate
from .match_progress import MatchProgress
from .table import (
    ROLE_CAND_OCCUPANTS,
    ROLE_CAND_USAGE,
    ROLE_PAIR,
    ROLE_ROW_INDEX,
    MatchSortProxy,
    Role,
)
from .theme import DARK_PALETTE, Palette
from .transport import LoadingSpinner
from .transport import ToolbarButton, TransportButton, tool_svg
from .widgets import AnimatedComboBox

Translator = Callable[[str, str], str]

_HEADER_BREAKPOINT = 860
_HEADER_GAP = 8
_HEADER_ROW_GAP = 8

_SORT_OPTIONS = (
    ("page", ("按页数", "By Page")),
    ("anomaly", ("异常优先", "Anomalies First")),
    ("score", ("相似度", "Similarity")),
    ("locked", ("锁定优先", "Locked First")),
    ("unmatched", ("未匹配优先", "Unmatched First")),
)

_STRATEGY_OPTIONS = (
    ("model", ("按算法", "By AI")),
    ("name", ("按名字", "By Name")),
    ("order", ("按页数", "By Order")),
)

_RECALC_OPTIONS = (
    ("align.geometry", ("重新对齐", "Realign")),
    ("mask.coverage", ("重生成蒙版", "Remask")),
    ("blend.soft_alpha", ("重新合成", "Reblend")),
)


def _toolbar_height(widget: QWidget) -> int:
    # Qt enforces fixed heights in setGeometry even when sizeHint is smaller.
    return max(widget.minimumHeight(), min(widget.sizeHint().height(), widget.maximumHeight()))


def _flow_widgets(
    widgets: list[QWidget],
    x0: int,
    x_end: int,
    start_y: int,
    gap: int,
    row_gap: int,
    *,
    apply: bool,
    skip: set[QWidget] | None = None,
) -> int:
    x, y, line_h = x0, start_y, 0
    for w_widget in widgets:
        if skip and w_widget in skip:
            if apply:
                w_widget.setGeometry(x0, start_y, 0, 0)
            continue
        sz = w_widget.sizeHint()
        height = _toolbar_height(w_widget)
        w = min(sz.width(), w_widget.maximumWidth(), max(1, x_end - x0))
        if x > x0 and x + w > x_end:
            x, y, line_h = x0, y + line_h + row_gap, 0
        if apply:
            w_widget.setGeometry(x, y, w, height)
        x += w + gap
        line_h = max(line_h, height)
    return y + line_h


class _MatchSelector(AnimatedComboBox):
    """Leading half of the matching control."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def apply_palette(self, palette):
        self.setStyleSheet(
            f"QComboBox {{ background: {palette.bg_card}; color: {palette.text_main}; "
            f"border: 1px solid {palette.border}; border-right: none; border-radius: 0; "
            "border-top-left-radius: 8px; border-bottom-left-radius: 8px; padding: 0 26px 0 12px; outline: none; }"
            f"QComboBox:hover, QComboBox:on {{ background: {palette.bg_hover}; }}"
            f"QComboBox:disabled {{ color: {palette.text_subtle}; }}"
            "QComboBox::drop-down { border: none; background: transparent; width: 22px; "
            "subcontrol-origin: padding; subcontrol-position: center right; }"
            "QComboBox::down-arrow { image: none; border: none; }"
            f"QComboBox QAbstractItemView {{ background-color: {palette.bg_card}; color: {palette.text_main}; "
            f"border: 1px solid {palette.border}; border-radius: 8px; padding: 4px; outline: 0; "
            f"selection-background-color: {palette.selected_bg}; selection-color: {palette.accent_text_fg}; }}"
            "QComboBox QAbstractItemView::item { padding: 6px 10px; border-radius: 5px; }"
            f"QComboBox QAbstractItemView::item:hover {{ background-color: {palette.bg_hover}; }}"
        )


class _ThresholdButton(QPushButton):
    """Keep the configuration in [0, 1], including legacy fractional percentages."""
    valueChanged = pyqtSignal(float)

    def __init__(self, tr, parent):
        super().__init__(parent)
        self._value = .75
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(32)
        self.retranslate(tr)

    def retranslate(self, tr):
        self.prefix = tr("匹配阈值", "Threshold")
        self.setToolTip(tr("仅用于按算法自动配对，不影响手动配对或重嵌",
                           "For AI matching only. Manual pairs and remakes are unaffected."))
        self.display(self._value)

    def display(self, value):
        self.setText(f"{self.prefix} {round(value * 100, 2):g}%")

    def value(self):
        return self._value

    def setValue(self, value):
        value = min(1., max(0., float(value)))
        self.display(value)
        if self._value != value:
            self._value = value
            self.valueChanged.emit(value)


class _ResponsiveHeader(QWidget):
    """Single-row header >= 860px that wraps cleanly into rows at narrow widths."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._left: list[QWidget] = []
        self._right: list[QWidget] = []
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def add_left(self, widget: QWidget) -> None:
        self._left.append(widget)

    def add_right(self, widget: QWidget) -> None:
        self._right.append(widget)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(320, self._compute_height(max(320, self.width()), apply=False))

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        min_w = max((w.sizeHint().width() for w in self._left + self._right), default=120)
        return QSize(min_w, 32)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.relayout()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.relayout()

    def relayout(self) -> None:
        w = self.width() if self.width() > 0 else 860
        h = self._compute_height(w, apply=True)
        if self.minimumHeight() != h or self.maximumHeight() != h:
            self.setFixedHeight(h)

    def _item_width(self, widget: QWidget) -> int:
        return max(widget.minimumWidth(), min(widget.sizeHint().width(), widget.maximumWidth()))

    def _row_width(self, widgets: list[QWidget]) -> int:
        if not widgets:
            return 0
        return sum(self._item_width(w) for w in widgets) + _HEADER_GAP * (len(widgets) - 1)

    def _place_row(self, widgets: list[QWidget], x: int, y: int, row_h: int) -> None:
        cursor = x
        for widget in widgets:
            w = self._item_width(widget)
            height = _toolbar_height(widget)
            widget.setGeometry(cursor, y + (row_h - height) // 2, w, height)
            cursor += w + _HEADER_GAP

    def _compute_height(self, width: int, *, apply: bool) -> int:
        left_w = self._row_width(self._left)
        right_w = self._row_width(self._right)
        row_h = max((_toolbar_height(w) for w in self._left + self._right), default=32)
        if width >= _HEADER_BREAKPOINT and width >= left_w + right_w + 16:
            if apply:
                self._place_row(self._left, 0, 0, row_h)
                self._place_row(self._right, width - right_w, 0, row_h)
            return row_h
        bottom_left = _flow_widgets(self._left, 0, width, 0, _HEADER_GAP, _HEADER_ROW_GAP, apply=apply)
        return _flow_widgets(
            self._right, 0, width, bottom_left + _HEADER_ROW_GAP, _HEADER_GAP, _HEADER_ROW_GAP, apply=apply
        )


class _SubToolbar(QFrame):
    """40px secondary toolbar that right-aligns filter and wraps only when tight."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._widgets: list[QWidget] = []
        self._stretch: QWidget | None = None
        self._tail: QWidget | None = None
        self.setObjectName("subToolbar")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def add_widget(self, widget: QWidget, *, stretch: bool = False, tail: bool = False) -> None:
        self._widgets.append(widget)
        if stretch:
            self._stretch = widget
        if tail:
            self._tail = widget

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(320, self._compute_height(max(320, self.width()), apply=False))

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        vis = [w for w in self._widgets if not w.isHidden() and w is not self._stretch]
        min_w = max((w.sizeHint().width() for w in vis), default=170)
        return QSize(min_w + 24, 40)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.relayout()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.relayout()

    def relayout(self) -> None:
        w = self.width() if self.width() > 0 else 860
        h = self._compute_height(w, apply=True)
        if self.minimumHeight() != h or self.maximumHeight() != h:
            self.setFixedHeight(h)

    def _compute_height(self, width: int, *, apply: bool) -> int:
        x0, x_end, y0 = 12, max(13, width - 12), 4
        avail_w = max(1, x_end - x0)
        vis = [w for w in self._widgets if not w.isHidden()]
        fixed = [w for w in vis if w is not self._stretch]
        fixed_w = sum(w.maximumWidth() if w is self._tail else w.sizeHint().width() for w in fixed) + 6 * max(0, len(fixed) - 1)
        if fixed_w + (6 if self._stretch in vis else 0) <= avail_w:
            row_h = max(32, max((w.sizeHint().height() for w in vis), default=32))
            if apply:
                self._place_single_row(vis, x0, x_end, y0, row_h, avail_w - fixed_w)
            return max(40, row_h + 8)
        skip = {self._stretch} if self._stretch is not None else None
        bottom = _flow_widgets(vis, x0, x_end, y0, 6, 6, apply=apply, skip=skip)
        return max(40, bottom + 4)

    def _place_single_row(
        self, vis: list[QWidget], x0: int, x_end: int, y: int, row_h: int, extra_w: int
    ) -> None:
        cursor = x0
        for widget in vis:
            sz = widget.sizeHint()
            if widget is self._stretch:
                w = max(0, extra_w - 6)
                text = widget.toolTip()
                widget.setText(widget.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, w))
            elif widget is self._tail:
                w = widget.maximumWidth()
                cursor = max(cursor, x_end - w)
            else:
                w = sz.width()
            widget.setGeometry(cursor, y + (row_h - sz.height()) // 2, w, sz.height())
            cursor += w + 6


class MatchTableView(QTableView):
    """5-column virtualized match table with checkbox multi-select and inline row actions."""

    rowActionTriggered = pyqtSignal(int, str)
    selectionCountChanged = pyqtSignal(int)

    def __init__(
        self,
        tr: Translator | None = None,
        palette: Palette | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._tr: Translator = tr or (lambda cn, _en: cn)
        self._palette = palette or DARK_PALETTE
        self.delegate = MatchRowDelegate(self._palette, self)

        self.setItemDelegate(self.delegate)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setVerticalScrollMode(self.ScrollMode.ScrollPerPixel)
        def interrupt():
            anim = getattr(self, "_transition_scroll", None)
            if anim:
                anim.stop()
                anim.deleteLater()
                self._transition_scroll = None
        self.verticalScrollBar().sliderPressed.connect(interrupt)
        # Reserve the column header in the scrollbar layout, including hit testing.
        self._scroll_header = QFrame()
        self._scroll_header.setObjectName("matchScrollHeader")
        self._scroll_header.setFixedHeight(0)
        self.addScrollBarWidget(self._scroll_header, Qt.AlignmentFlag.AlignTop)
        self._style_scroll_header()
        from .motion import ScrollFade
        self._scroll_fade = ScrollFade(self)
        from PyQt6.QtCore import QVariantAnimation
        self._row_fade = QVariantAnimation(self)
        self._row_fade.setDuration(135)
        self._row_fade.setStartValue(0.0)
        self._row_fade.setEndValue(1.0)
        self._row_fade.valueChanged.connect(self._fade_actions)
        self.setShowGrid(False)
        self.setAlternatingRowColors(False)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)

        vh = self.verticalHeader()
        vh.setVisible(False)
        vh.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        vh.setDefaultSectionSize(MatchRowDelegate.ROW_STD)

    def setModel(self, model) -> None:  # noqa: N802
        old = self.model()
        if old is not None:
            old.modelReset.disconnect(self._on_selection_changed)
            old.layoutChanged.disconnect(self._clear_hover)
            old.modelReset.disconnect(self._clear_hover)
            old.rowsRemoved.disconnect(self._clear_hover)
            self.selectionModel().selectionChanged.disconnect(self._on_selection_changed)
        super().setModel(model)
        if model is None:
            return
        model.layoutChanged.connect(self._clear_hover)
        model.modelReset.connect(self._clear_hover)
        model.rowsRemoved.connect(self._clear_hover)
        self._configure_columns()
        sm = self.selectionModel()
        if sm is not None:
            sm.selectionChanged.connect(self._on_selection_changed)
            model.modelReset.connect(self._on_selection_changed)
            self._on_selection_changed()

    def updateGeometries(self) -> None:  # noqa: N802
        super().updateGeometries()
        corner = getattr(self, "_scroll_header", None)
        if corner is not None:
            height = max(0, self.viewport().geometry().top() - self.frameWidth())
            if corner.minimumHeight() != height:
                corner.setFixedHeight(height)

    def _style_scroll_header(self):
        self._scroll_header.setStyleSheet(
            f"QFrame#matchScrollHeader {{ background: {self._palette.bg_panel}; "
            f"border: none; border-bottom: 1px solid {self._palette.border}; }}"
        )

    def _configure_columns(self) -> None:
        model = self.model()
        if model is None or model.columnCount() < 5:
            return
        head = self.horizontalHeader()
        head.setMinimumSectionSize(44)
        head.show()
        head.setStretchLastSection(False)
        fixed_widths = {0: 64, 2: 108, 4: 76}
        for col in range(5):
            if col in fixed_widths:
                head.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
                head.resizeSection(col, 44 if col == 0 else fixed_widths[col])
            else:
                head.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)

    def _source_row(self, index) -> int:
        raw_idx = index.data(ROLE_ROW_INDEX)
        if isinstance(raw_idx, int):
            return raw_idx
        model = self.model()
        if hasattr(model, "mapToSource"):
            return model.mapToSource(index).row()
        return index.row()

    def _on_selection_changed(self, *_args) -> None:
        sm = self.selectionModel()
        selected = sm.selectedRows() if sm is not None else []
        self.selectionCountChanged.emit(len(selected))

    def _repaint_view_row(self, row: int) -> None:
        model = self.model()
        if model is None or not (0 <= row < model.rowCount()):
            return
        left_rect = self.visualRect(model.index(row, 0))
        right_rect = self.visualRect(model.index(row, max(0, model.columnCount() - 1)))
        self.viewport().update(left_rect.united(right_rect))

    def _fade_actions(self, value):
        self.delegate.action_alpha = float(value)
        row = self.delegate.hovered_row
        if row >= 0 and self.model() is not None:
            self._update_hover_band(row)

    def _update_hover_band(self, row):
        if self.model() is not None and 0 <= row < self.model().rowCount():
            vp = self.viewport()
            vp.update(0, self.rowViewportPosition(row), vp.width(), self.rowHeight(row))

    def _set_hover_state(self, row: int, action: str | None, pointer: bool) -> None:
        prev_row = self.delegate.hovered_row
        changed = (prev_row, self.delegate.hovered_action) != (row, action)
        self.delegate.hovered_row = row
        self.delegate.hovered_action = action
        if prev_row != row:
            self._update_hover_band(prev_row)
            self._update_hover_band(row)
            self._row_fade.stop()
            self.delegate.action_alpha = 0.0
            if row >= 0:
                from .widgets import _should_animate
                if _should_animate(self):
                    self._row_fade.start()
                else:
                    self.delegate.action_alpha = 1.
        self.viewport().setCursor(
            Qt.CursorShape.PointingHandCursor if pointer else Qt.CursorShape.ArrowCursor
        )
        if not changed:
            return
        if prev_row >= 0 and prev_row != row:
            self._repaint_view_row(prev_row)
        if row >= 0:
            self._repaint_view_row(row)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position().toPoint()
        idx = self.indexAt(pos)
        reason = self.delegate.failure_at(idx, self.visualRect(idx), pos)
        if reason:
            self._set_hover_state(idx.row(), "retry_one", True)
            pair = idx.data(ROLE_PAIR)
            hit = self.delegate._failure_hits[pair.raw.page_id][1]
            self._schedule_failure(pair, reason, self.visualRect(idx).topLeft() + hit.topLeft())
            return
        self._hide_failure()
        if idx.isValid() and idx.column() == 4:
            pair = idx.data(ROLE_PAIR)
            action = (
                MatchRowDelegate.hit_test_action(self.visualRect(idx), pos, pair, self._tr)
                if pair is not None
                else None
            )
            self._set_hover_state(idx.row(), action, action is not None)
            return
        if idx.isValid() and idx.column() == 0:
            over_chk = MatchRowDelegate.hit_test_checkbox(self.visualRect(idx), pos)
            self._set_hover_state(idx.row(), None, over_chk)
            return
        self._set_hover_state(idx.row(), None, False)
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._set_hover_state(-1, None, False)
        self._hide_failure()
        super().leaveEvent(event)

    def _clear_hover(self, *_):
        self._hide_failure()
        if hasattr(self, "_row_fade"):
            self._set_hover_state(-1, None, False)

    def hideEvent(self, event):
        self._clear_hover()
        super().hideEvent(event)

    def changeEvent(self, event):
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow():
            self._clear_hover()
        super().changeEvent(event)

    def scrollContentsBy(self, dx, dy):
        from .motion import scroll_regions
        scroll_regions(self, dx, dy)
        super().scrollContentsBy(dx, dy)
        if hasattr(self, "delegate"):
            self._clear_hover()

    def viewportEvent(self, event):
        if event.type() == QEvent.Type.ToolTip and getattr(self, "_tip_key", None):
            return True
        return super().viewportEvent(event)

    def _hide_failure(self):
        self._tip_key = None
        if hasattr(self, "_tip_timer"):
            self._tip_timer.stop()
            self._tip_label.hide()

    def _schedule_failure(self, pair, reason, anchor):
        from PyQt6.QtCore import QTimer
        from PyQt6.QtWidgets import QGraphicsOpacityEffect
        from .motion import tween
        key = (pair, reason, anchor)
        if getattr(self, "_tip_key", None) == key:
            return
        self._hide_failure()
        self._tip_key = key
        if not hasattr(self, "_tip_timer"):
            timer = self._tip_timer = QTimer(self)
            timer.setSingleShot(True)
            label = self._tip_label = QLabel(self, Qt.WindowType.ToolTip)
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            label.setMaximumWidth(360)
            label.setStyleSheet("background:#29292e;color:#fff;padding:8px;border-radius:6px")
            effect = QGraphicsOpacityEffect(label)
            label.setGraphicsEffect(effect)
            def show():
                if not self._tip_key or not self.isVisible():
                    return
                item, message, point = self._tip_key
                entry = self.delegate._failure_hits.get(item.raw.page_id)
                if not entry or entry[0] != item:
                    return
                label.setText(str(message) + self._tr("\n点击单独重试", "\nClick to retry this page"))
                label.adjustSize()
                pos = self.viewport().mapToGlobal(point)
                screen = self.screen()
                if screen is None:
                    return
                area = screen.availableGeometry()
                label.move(max(area.left(), min(area.right()-label.width(), pos.x()-label.width()//2)),
                           max(area.top(), pos.y()-label.height()-5))
                effect.setOpacity(0)
                label.show()
                tween(label, "tip", 0, 1, 150, effect.setOpacity)
            timer.timeout.connect(show)
            self.verticalScrollBar().valueChanged.connect(self._hide_failure)
            self.horizontalScrollBar().valueChanged.connect(self._hide_failure)
        self._tip_timer.start(1000)

    def contextMenuEvent(self, event):
        from PyQt6.QtCore import QPersistentModelIndex
        from PyQt6.QtWidgets import QMenu

        idx = self.indexAt(event.pos())
        pair = idx.data(ROLE_PAIR)
        if pair is None:
            return
        target = QPersistentModelIndex(idx)
        menu = QMenu(self)
        if pair.decision.locked:
            menu.addAction(self._tr("恢复自动匹配", "Restore automatic matching")).setData("restore")
        if not pair.decision.excluded:
            menu.addAction(self._tr("排除此页", "Exclude page")).setData("exclude")
        action = menu.exec(event.globalPos())
        if action and target.isValid() and target.data(ROLE_PAIR) == pair:
            self.rowActionTriggered.emit(target.data(ROLE_ROW_INDEX), action.data())
        menu.deleteLater()

    def mousePressEvent(self, event) -> None:
        self._hide_failure()  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            idx = self.indexAt(pos)
            if idx.isValid() and self._handle_cell_press(idx, pos):
                event.accept()
                return
        super().mousePressEvent(event)

    def action_tooltip(self, pos):
        idx = self.indexAt(pos)
        if idx.isValid() and idx.column() == 4:
            pair = idx.data(ROLE_PAIR)
            if pair is None:
                return None
            actions = self.delegate.action_buttons(pair, self._tr)
            for _, label, box in self.delegate.action_button_rects(self.visualRect(idx), actions):
                if box.contains(pos):
                    return label, box
        return None

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y() or event.pixelDelta().y()
            if delta:
                self.zoomRequested.emit(round(delta / 10) or (1 if delta > 0 else -1))
            event.accept()
            return
        from .motion import scroll
        if not scroll(self, event):
            super().wheelEvent(event)

    zoomRequested = pyqtSignal(int)

    def _handle_cell_press(self, idx, pos: QPoint) -> bool:
        if self.delegate.failure_at(idx, self.visualRect(idx), pos):
            self.rowActionTriggered.emit(self._source_row(idx), "retry_one")
            return True
        if idx.data(ROLE_PAIR) is None:
            return True
        if idx.column() == 3 and idx.data(ROLE_PAIR).top is None and not idx.data(ROLE_PAIR).decision.excluded:
            self.rowActionTriggered.emit(self._source_row(idx), "pair")
            return True
        sm = self.selectionModel()
        if idx.column() == 0 and MatchRowDelegate.hit_test_checkbox(self.visualRect(idx), pos):
            if sm is not None:
                sm.select(idx, QItemSelectionModel.SelectionFlag.Toggle | QItemSelectionModel.SelectionFlag.Rows)
                sm.setCurrentIndex(idx, QItemSelectionModel.SelectionFlag.NoUpdate)
            return True
        if idx.column() == 4:
            pair = idx.data(ROLE_PAIR)
            action = (
                MatchRowDelegate.hit_test_action(self.visualRect(idx), pos, pair, self._tr)
                if pair is not None
                else None
            )
            source_row = self._source_row(idx)
            if action is not None and source_row >= 0:
                self.rowActionTriggered.emit(source_row, action)
            # Gaps between tools are not row-selection targets either.
            return True
        return False

    def set_large_thumbs(self, large: bool) -> None:
        self.delegate.set_large_thumbs(large)
        self.delegate.thumb_height = self.delegate.THUMB_LARGE if large else self.delegate.THUMB_STD
        row_h = MatchRowDelegate.ROW_LARGE if large else MatchRowDelegate.ROW_STD
        self.verticalHeader().setDefaultSectionSize(row_h)
        self.doItemsLayout()
        self.viewport().update()

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.delegate.apply_palette(palette)
        self._style_scroll_header()
        self.viewport().update()

    def retranslate(self, tr: Translator) -> None:
        self._tr = tr
        self.viewport().update()


class _DrawerGrip(QWidget):
    def __init__(self, drawer):
        super().__init__(drawer)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setFixedWidth(9)
        self.origin = None

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.origin = event.globalPosition().x(), self.parentWidget().width()
            event.accept()

    def mouseMoveEvent(self, event):
        if self.origin is not None:
            x, width = self.origin
            self.parentWidget().widthRequested.emit(round(width + x - event.globalPosition().x()))

    def mouseReleaseEvent(self, event):
        self.origin = None


class _VisibilityButton(QPushButton):
    def paintEvent(self, event):
        from PyQt6.QtGui import QPainter, QPen, QColor, QPainterPath
        from PyQt6.QtCore import QRectF
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        if self.underMouse() or self.hasFocus():
            painter.setBrush(QColor(144, 144, 144, 45))
            painter.drawRoundedRect(self.rect(), 6, 6)
        painter.translate(self.width()/2, self.height()/2)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(self.parentWidget()._palette.text_main), 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        eye = QPainterPath()
        eye.moveTo(-10, 0)
        eye.cubicTo(-5, -9, 5, -9, 10, 0)
        eye.cubicTo(5, 9, -5, 9, -10, 0)
        painter.drawPath(eye)
        painter.drawEllipse(QRectF(-3,-3,6,6))
        if self.isChecked():
            painter.drawLine(-9,-9,9,9)
        painter.end()


class _ConfirmCheck(QPushButton):
    def paintEvent(self, event):
        from PyQt6.QtGui import QPainter, QPen, QColor
        from PyQt6.QtCore import QPointF
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(self.parentWidget()._palette.text_main)
        painter.setPen(QPen(color, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.translate(self.width()/2, self.height()/2 + int(self.isDown()))
        if self.underMouse() or self.hasFocus():
            painter.scale(1.12, 1.12)
        painter.drawLine(QPointF(-8, 0), QPointF(-3, 5))
        painter.drawLine(QPointF(-3, 5), QPointF(8, -6))
        painter.end()


class _CandidateList(QListView):
    def scrollContentsBy(self, dx, dy):
        from .motion import scroll_regions
        scroll_regions(self, dx, dy)
        super().scrollContentsBy(dx, dy)


class CandidateDrawer(QFrame):
    """320px inline manual pairing drawer with occupied-target conflict resolution."""

    conflictResolved = pyqtSignal(object, str)
    widthRequested = pyqtSignal(int)
    replaceRequested = pyqtSignal(object, str)
    closed = pyqtSignal()

    def __init__(
        self,
        tr: Translator | None = None,
        palette: Palette | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._tr: Translator = tr or (lambda cn, _en: cn)
        self._palette = palette or DARK_PALETTE
        self._row_idx = -1
        self._raw_name = ""
        self._conflict_target = None
        self._conflict_occupants: list[int] = []

        self.setObjectName("panel")
        self.setFixedWidth(320)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)
        root.addLayout(self._build_header())

        self._subtitle = QLabel(self)
        self._subtitle.setObjectName("muted")
        self._subtitle.setMinimumWidth(0)
        self._subtitle.hide()
        root.addWidget(self._subtitle)

        self._build_conflict_banner()
        root.addWidget(self._conflict_banner)

        self.listing = _CandidateList(self)
        self.listing.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.listing.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.listing.setMouseTracking(True)
        from .motion import ScrollFade
        self._candidate_scroll_fade = ScrollFade(self.listing)
        self._card_delegate = CandidateCardDelegate(self._palette, self.listing)
        self.listing.setItemDelegate(self._card_delegate)
        self.listing.setSpacing(4)
        self.listing.setUniformItemSizes(True)
        self.listing.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.listing.clicked.connect(self._on_item_clicked)
        self.listing.doubleClicked.connect(self._on_confirm_clicked)
        root.addWidget(self.listing, 1)

        self._replace_btn = _ConfirmCheck(self)
        self._replace_btn.setAccessibleName(self._tr("确定", "Confirm"))
        self._replace_btn.setToolTip(self._tr("确定", "Confirm"))
        self._replace_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._replace_btn.clicked.connect(self._on_confirm_clicked)
        self._replace_btn.setFixedSize(34, 34)
        self._replace_btn.setStyleSheet("background: transparent; border: none; padding: 0;")
        root.addWidget(self._replace_btn, 0, Qt.AlignmentFlag.AlignRight)
        self.grip = _DrawerGrip(self)
        self.listing.setResizeMode(QListView.ResizeMode.Adjust)

        self.apply_palette(self._palette)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "grip"):
            self.grip.setGeometry(0, 0, 9, self.height())
            self._refresh_subtitle()

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)
        self._title = QLabel(self._tr("手动配对", "Manual Pairing"), self)
        self._title.setObjectName("subTitle")
        self._close_btn = QPushButton("×", self)
        self._close_btn.setProperty("variant", "ghost")
        self._close_btn.setFixedSize(26, 26)
        self._close_btn.setStyleSheet("QPushButton { padding: 0; font-size: 18px; }")
        self._close_btn.setAccessibleName(self._tr("关闭", "Close"))
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.clicked.connect(self._on_close_clicked)
        header.addWidget(self._title, 1)
        self.visibility_btn = _VisibilityButton(self)
        self.visibility_btn.setFixedSize(30, 30)
        self.visibility_btn.setCheckable(True)
        self.visibility_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.visibility_btn.toggled.connect(self._visibility_hint)
        self._visibility_hint()
        header.addWidget(self.visibility_btn)
        header.addWidget(self._close_btn)
        return header

    def _visibility_hint(self):
        hint = (self._tr("显示已占用顶图", "Show occupied images") if self.visibility_btn.isChecked()
                else self._tr("隐藏已占用顶图", "Hide occupied images"))
        self.visibility_btn.setToolTip(hint)
        self.visibility_btn.setAccessibleName(hint)

    def _build_conflict_banner(self) -> None:
        self._conflict_banner = QFrame(self)
        self._conflict_banner.setObjectName("conflictBanner")
        box = QVBoxLayout(self._conflict_banner)
        box.setContentsMargins(10, 8, 10, 8)
        box.setSpacing(8)

        self._conflict_label = QLabel(self._conflict_banner)
        self._conflict_label.setWordWrap(True)
        box.addWidget(self._conflict_label)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        self._reuse_btn = self._make_conflict_btn(self._tr("复用", "Reuse"), "reuse")
        self._swap_btn = self._make_conflict_btn(self._tr("交换", "Swap"), "swap")
        self._transfer_btn = self._make_conflict_btn(self._tr("转移", "Transfer"), "transfer")
        self._cancel_conflict_btn = self._make_conflict_btn(self._tr("取消", "Cancel"), "cancel")
        for btn in (self._reuse_btn, self._swap_btn, self._transfer_btn, self._cancel_conflict_btn):
            btn.setFixedHeight(28)
            btn_row.addWidget(btn, 1)
        box.addLayout(btn_row)
        self._conflict_banner.hide()

    def _make_conflict_btn(self, label: str, mode: str, *, primary: bool = False) -> QPushButton:
        btn = QPushButton(label, self._conflict_banner)
        btn.setProperty("variant", "primary" if primary else "compact")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(lambda _checked=False, m=mode: self._resolve_conflict(m))
        return btn

    def _on_close_clicked(self) -> None:
        self.clear_conflict()
        self.hide()
        self.closed.emit()

    def _on_item_clicked(self, index) -> None:
        if not index.isValid():
            return
        if index.data(ROLE_CAND_USAGE) == "occupied":
            occupants = list(index.data(ROLE_CAND_OCCUPANTS) or ())
            self.show_conflict(index.data(Role.UserRole), occupants)
            return
        self.clear_conflict()

    def _on_confirm_clicked(self, index=None) -> None:
        idx = index if index is not None and hasattr(index, "isValid") and index.isValid() else self.listing.currentIndex()
        if not idx.isValid():
            return
        target_id = idx.data(Role.UserRole)
        if idx.data(ROLE_CAND_USAGE) == "occupied":
            occupants = list(idx.data(ROLE_CAND_OCCUPANTS) or ())
            self.show_conflict(target_id, occupants)
            return
        self.clear_conflict()
        self.replaceRequested.emit(target_id, "default")

    def _resolve_conflict(self, mode: str) -> None:
        target_id = self._conflict_target
        self.clear_conflict()
        if target_id is not None or mode == "cancel":
            self.conflictResolved.emit(target_id, mode)

    def _refresh_subtitle(self) -> None:
        if self._row_idx < 0:
            self._subtitle.clear()
            self._subtitle.hide()
            return
        text = self._tr(
            f"底图 #{self._row_idx + 1} · {self._raw_name}",
            f"Base #{self._row_idx + 1} · {self._raw_name}",
        )
        elided = self._subtitle.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, max(1, self.width() - 34))
        self._subtitle.setText(elided)
        self._subtitle.setToolTip(text)
        self._subtitle.show()

    def _refresh_conflict_text(self) -> None:
        tags = "、".join(f"#{o + 1}" for o in self._conflict_occupants) if self._conflict_occupants else "#?"
        self._conflict_label.setText(
            self._tr(
                f"已配给 {tags}",
                f"Assigned to {tags}",
            )
        )
        self._swap_btn.setVisible(len(self._conflict_occupants) == 1)

    def set_target_page(self, row_idx: int, raw_name: str) -> None:
        self._row_idx = row_idx
        self._raw_name = raw_name
        self.clear_conflict()
        self._refresh_subtitle()

    def show_conflict(self, target_id, occupants) -> None:
        was_visible = self._conflict_banner.isVisible()
        self._conflict_target = target_id
        self._conflict_occupants = list(occupants or ())
        self._refresh_conflict_text()
        if was_visible:
            return
        banner = self._conflict_banner
        effect = QGraphicsOpacityEffect(banner)
        effect.setOpacity(0.0)
        banner.setGraphicsEffect(effect)
        banner.show()
        from .motion import tween
        tween(
            banner,
            "fade",
            0.0,
            1.0,
            120,
            effect.setOpacity,
            lambda: banner.setGraphicsEffect(None),
        )

    def clear_conflict(self) -> None:
        self._conflict_target = None
        self._conflict_occupants = []
        anim = getattr(self._conflict_banner, "_transition_fade", None)
        if anim is not None:
            anim.stop()
            anim.deleteLater()
            self._conflict_banner._transition_fade = None
        self._conflict_banner.setGraphicsEffect(None)
        self._conflict_banner.hide()

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.setStyleSheet(
            f"CandidateDrawer#panel {{ background-color: {palette.bg_panel}; "
            f"border: 1px solid {palette.border}; border-radius: 10px; }}"
        )
        self._title.setStyleSheet(f"color: {palette.text_main}; background: transparent;")
        self._subtitle.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        self._conflict_banner.setStyleSheet(
            f"QFrame#conflictBanner {{ background: {palette.bg_chrome}; border: none; border-radius: 8px; }}"
            f"QFrame#conflictBanner QPushButton {{ background: {palette.bg_input}; color: {palette.text_main}; "
            "border: none; border-radius: 6px; padding: 0 2px; font-size: 12px; }"
            f"QFrame#conflictBanner QPushButton:hover {{ background: {palette.selected_bg}; color: {palette.accent_text_fg}; }}"
            f"QFrame#conflictBanner QPushButton:pressed {{ background: {palette.primary}; color: {palette.accent_text}; }}"
        )
        self._conflict_label.setStyleSheet(f"color: {palette.text_muted}; background: transparent; font-size: 12px;")
        self._cancel_conflict_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {palette.text_muted}; }}"
            f"QPushButton:hover {{ background: {palette.bg_hover}; color: {palette.text_main}; }}"
        )
        self._card_delegate.apply_palette(palette)
        self.listing.viewport().update()

    def retranslate(self, tr: Translator) -> None:
        self._tr = tr
        self._title.setText(tr("手动配对", "Manual Pairing"))
        self._replace_btn.setAccessibleName(tr("确定", "Confirm"))
        self._replace_btn.setToolTip(tr("确定", "Confirm"))
        self._reuse_btn.setText(tr("复用", "Reuse"))
        self._swap_btn.setText(tr("交换", "Swap"))
        self._transfer_btn.setText(tr("转移", "Transfer"))
        self._cancel_conflict_btn.setText(tr("取消", "Cancel"))
        self._refresh_subtitle()
        if self._conflict_banner.isVisible():
            self._refresh_conflict_text()
        self.listing.viewport().update()


class RemakeView(QWidget):
    """Main match & batch remake workspace with empty state, toolbar, table, and drawer."""

    matchRequested = pyqtSignal(str)
    renameRequested = pyqtSignal()
    thresholdChanged = pyqtSignal(float)
    thresholdPreview = pyqtSignal(float)
    thresholdPreviewEnded = pyqtSignal()
    rowActionRequested = pyqtSignal(int, str)
    bulkActionRequested = pyqtSignal(str)
    candidateReplaceRequested = pyqtSignal(object, str)

    def __init__(
        self,
        tr: Translator | None = None,
        palette: Palette | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._tr: Translator = tr or (lambda cn, _en: cn)
        self._palette = palette or DARK_PALETTE
        self._sort_desc = False
        self._large_thumbs = False
        self._selection_count = 0
        self._stats = (0, 0, 0, 0)
        self._batch_count = None
        self._estimated = None
        self._selection_kept = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(12)

        self._build_compat_combos()
        root.addWidget(self._build_header())
        root.addLayout(self._build_workspace(), 1)

        self.apply_palette(self._palette)
        self.set_rows_state(0, 0, 0, 0)
        self.set_selection_count(0)

    def _build_compat_combos(self) -> None:
        self.recalc = combo(
            [(self._tr(cn, en), key) for key, (cn, en) in _RECALC_OPTIONS],
            "mask.coverage",
        )
        self.recalc.hide()

    def _build_header(self) -> QWidget:
        header = _ResponsiveHeader(self)
        self._header = header

        self._page_title = QLabel(self._tr("重嵌", "Remake"), header)
        self._page_title.setObjectName("pageTitle")
        self._page_title.hide()

        self.strategy = _MatchSelector(header)
        for key, labels in _STRATEGY_OPTIONS:
            self.strategy.addItem(self._tr(*labels), key)
        self.match_btn = QPushButton(self._tr("自动匹配", "Auto Match"), header)
        self.match_btn.setObjectName("matchActionBtn")
        self.match_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.match_btn.setFixedHeight(32)
        self.match_btn.clicked.connect(lambda: self.matchRequested.emit(self.strategy.currentData()))

        match_group = QWidget(header)
        match_group.setFixedHeight(32)
        match_row = QHBoxLayout(match_group)
        match_row.setContentsMargins(0, 0, 0, 0)
        match_row.setSpacing(0)
        match_row.addWidget(self.strategy)
        self.threshold_stepper = _ThresholdButton(self._tr, match_group)
        self.threshold_stepper.clicked.connect(self._show_threshold_slider)
        self.threshold_stepper.valueChanged.connect(self._on_threshold_changed)
        match_row.addWidget(self.threshold_stepper)
        match_row.addWidget(self.match_btn)
        header.add_left(match_group)
        self.stats_label = QLabel(header)
        self.stats_label.setObjectName("subtle")
        header.add_left(self.stats_label)

        self.rename_btn = ToolbarButton(header)
        self.rename_btn.setFixedSize(32, 32)
        self.rename_btn.clicked.connect(self.renameRequested.emit)
        group = self._batch_actions = QFrame(header)
        group.setObjectName("batchActions")
        row = QHBoxLayout(group)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.batch_btn = TransportButton("play", self._palette, group, primary=True,
                                         label=self._tr("开始重嵌", "Start"), grouped=True)
        self._batch_divider = QFrame(group)
        self._batch_divider.setFixedSize(1, 14)
        self.stop_btn = TransportButton("stop", self._palette, group, grouped=True)
        row.addWidget(self.batch_btn)
        row.addWidget(self._batch_divider, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.stop_btn)
        self._batch_divider.hide()
        self.stop_btn.hide()
        self.strategy.setFixedHeight(32)
        self._task_state = (None, False, False)
        self.strategy.currentIndexChanged.connect(self._sync_threshold_enabled)
        self._sync_threshold_enabled()
        self._action_hints()
        for control in (self.rename_btn, group):
            header.add_right(control)
        return header

    def _action_hints(self):
        name, paused, stopping = self._task_state
        count = self._stats[1]
        action = self._tr(f"重嵌全部 {count} 页有效配对，不含排除页", f"Remake all {count} non-excluded pairs")
        btn_label = self._tr(f"开始重嵌（{count}）", f"Start ({count})")
        if name in ("export", "preflight"):
            action = self._tr("继续", "Resume") if paused else self._tr("暂停", "Pause")
            btn_label = ""
        self.batch_btn.set_label(btn_label)
        stop_hint = self._tr("停止", "Stop")
        if stopping:
            action = stop_hint = self._tr("正在停止…", "Stopping…")
        for button, hint in ((self.batch_btn, action), (self.stop_btn, stop_hint),
                             (self.rename_btn, self._tr("按底图文件名重命名顶图", "Rename top files to match base files"))):
            button.setToolTip(hint)
            button.setAccessibleName(hint)
        self.strategy.setToolTip(self._tr("选择匹配方式", "Choose matching method"))
        self.match_btn.setToolTip(self._tr("开始匹配", "Start matching"))

    def _sync_threshold_enabled(self):
        self.threshold_stepper.setEnabled(self._task_state[0] is None and self.strategy.currentData() == "model")

    def set_task_state(self, name=None, paused=False, stopping=False):
        state = (name, paused, stopping)
        if state == self._task_state:
            return
        if name == 'match' and self._task_state[0] != 'match':
            self.candidate.hide()
            self.match_progress.set_progress('', 0, 0, '')
            self._content_stack.setCurrentWidget(self.match_progress)
        elif name != 'match' and self._task_state[0] == 'match':
            self._content_stack.setCurrentIndex(1 if self._stats[0] else 0)
            self._early_spinner.hide()
        if name is not None:
            self.candidate.hide()
        self._task_state = state
        self._refresh_tools()
        self._refresh_stats_text()
        self._sub_toolbar.relayout()
        active = name in ("export", "preflight")
        self.strategy.setEnabled(name is None)
        self._sync_threshold_enabled()
        self.match_btn.setEnabled(name is None)
        self.rename_btn.setEnabled(name is None)
        self._batch_divider.setVisible(active)
        self.stop_btn.reveal(active)
        self.stop_btn.setEnabled(active and not stopping)
        self.batch_btn.set_kind("pause" if active and not paused else "play")
        self.batch_btn.setEnabled(name is None or (name == "export" and not stopping))
        self._action_hints()
        self._batch_actions.layout().invalidate()
        self._header.relayout()

    def _build_workspace(self) -> QHBoxLayout:
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(12)

        self._main_panel = QFrame(self)
        self._main_panel.setObjectName("panel")
        panel_layout = QVBoxLayout(self._main_panel)
        panel_layout.setContentsMargins(1, 1, 1, 1)
        panel_layout.setSpacing(0)

        self._content_stack = QStackedWidget(self._main_panel)
        self._content_stack.addWidget(self._build_empty_page())
        self._content_stack.addWidget(self._build_table_page())
        self.match_progress = MatchProgress(self._tr, self._palette, self._content_stack)
        self._content_stack.addWidget(self.match_progress)
        self._early_page = QWidget(self._content_stack)
        early_layout = QVBoxLayout(self._early_page)
        early_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        early_layout.setSpacing(10)
        self._early_spinner = LoadingSpinner(self._palette, parent=self._early_page)
        self._early_spinner.hide()
        early_layout.addWidget(self._early_spinner, 0, Qt.AlignmentFlag.AlignHCenter)
        self._early_title = QLabel(self._early_page)
        self._early_title.setObjectName("muted")
        self._early_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        early_layout.addWidget(self._early_title)
        self._content_stack.addWidget(self._early_page)
        panel_layout.addWidget(self._content_stack, 1)

        self.candidate = CandidateDrawer(self._tr, self._palette, self)
        self._drawer_width = 320
        self.candidate.widthRequested.connect(self._resize_candidate)
        self.candidate.hide()
        self.candidate.replaceRequested.connect(self.candidateReplaceRequested.emit)
        self.candidate.conflictResolved.connect(self._on_conflict_resolved)

        # The table consumes the available width up to its density limit.
        # Equal spacers centre the table and open drawer as a single unit.
        body.addStretch(0)
        body.addWidget(self._main_panel, 1)
        body.addWidget(self.candidate)
        body.addStretch(0)
        self._fit_match_panel()
        self.candidate.installEventFilter(self)
        from .motion import ButtonFeedback
        self._feedback = [ButtonFeedback(button) for button in (
            self.sort_dir_btn, self.thumb_size_btn,
            self.rename_btn, self.candidate._replace_btn, self.candidate.visibility_btn
        ) if button.graphicsEffect() is None and hasattr(button, "pressed")]
        return body

    def eventFilter(self, obj, event):
        if obj is getattr(self, "find", None):
            if event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.FocusIn):
                self._expand_find(True)
            elif event.type() == QEvent.Type.FocusOut and not self.find.text():
                self._expand_find(False)
        if obj is getattr(self, "_threshold_popup", None) and event.type() in (QEvent.Type.Show, QEvent.Type.Hide):
            from time import monotonic
            self._threshold_popup_open = event.type() == QEvent.Type.Show
            if not self._threshold_popup_open:
                self._threshold_popup_closed_at = monotonic()
                self._end_threshold_preview()
            self._style_threshold_stepper()
        if obj is getattr(self, "_size_popup", None) and event.type() in (QEvent.Type.Show, QEvent.Type.Hide):
            from time import monotonic
            self._size_popup_open = event.type() == QEvent.Type.Show
            if not self._size_popup_open:
                self._size_popup_closed_at = monotonic()
            self._refresh_tools()
        if obj is self.candidate and event.type() in (QEvent.Type.Show, QEvent.Type.Hide):
            if event.type() == QEvent.Type.Hide and self.candidate.isHidden():
                self.table.delegate.pairing_row = -1
                self.table.viewport().update()
                choices = self.candidate.listing.model()
                if hasattr(choices, "cancel_scores"):
                    choices.cancel_scores()
            self._layout_drawer()
        return super().eventFilter(obj, event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_drawer()

    def _fit_match_panel(self):
        height = getattr(self.table.delegate, "thumb_height", 280 if self._large_thumbs else 160)
        width = round(960 + (height - 160) * (3 if height < 160 else 7 / 3))
        self._main_panel.setMaximumWidth(max(width, self._main_panel.minimumSizeHint().width()))

    def _style_threshold_stepper(self):
        p = self._palette
        active = getattr(self, "_threshold_popup_open", False)
        border = p.accent if active else p.border
        self.threshold_stepper.setStyleSheet(
            f"QPushButton {{ background: {p.bg_card}; color: {p.text_main}; border: 1px solid {border}; "
            "border-right: none; border-radius: 0; padding: 0 12px; }"
            f"QPushButton:hover {{ background: {p.bg_hover}; }}"
            f"QPushButton:disabled {{ color: {p.text_subtle}; }}"
        )

    def _show_threshold_slider(self):
        from time import monotonic
        from PyQt6.QtWidgets import QSlider
        if monotonic() - getattr(self, "_threshold_popup_closed_at", 0.0) < 0.22:
            return
        button = self.threshold_stepper
        popup = self._threshold_popup = QFrame(self, Qt.WindowType.Popup)
        popup.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        popup.setObjectName("thresholdPopup")
        popup.installEventFilter(self)
        layout = QHBoxLayout(popup)
        layout.setContentsMargins(14, 10, 14, 10)
        slider = QSlider(Qt.Orientation.Horizontal, popup)
        slider.setFixedWidth(210)
        slider.setRange(0, 100)
        slider.setSingleStep(1)
        slider.setPageStep(1)
        slider.setTracking(False)
        slider.setAccessibleName(button.prefix)
        slider.setValue(round(button.value()*100))
        layout.addWidget(slider)
        slider.sliderMoved.connect(self._preview_slider)
        slider.valueChanged.connect(lambda n: button.setValue(n / 100))
        slider.sliderReleased.connect(self._end_drag)
        p = self._palette
        popup.setStyleSheet(
            f"QFrame#thresholdPopup {{ background:{p.bg_panel}; border:1px solid {p.border}; }}"
            f"QSlider::groove:horizontal {{ height:4px; background:{p.checkbox_border}; border-radius:2px; }}"
            f"QSlider::sub-page:horizontal {{ background:{p.accent}; border-radius:2px; }}"
            f"QSlider::handle:horizontal {{ width:14px; margin:-5px 0; border-radius:7px; background:{p.accent}; }}"
        )
        self._place_slider(popup, self.threshold_stepper)
        slider.setFocus()

    def _preview_slider(self, percent):
        self.threshold_stepper.display(percent / 100)
        self.thresholdPreview.emit(percent / 100)

    def _end_drag(self):
        # With tracking off Qt emits valueChanged after sliderReleased. If
        # the handle returned to its starting point there is no such signal.
        slider = self.sender()
        if slider.value() == slider.sliderPosition():
            self._end_threshold_preview()

    def _end_threshold_preview(self):
        self.threshold_stepper.display(self.threshold_stepper.value())
        self.thresholdPreviewEnded.emit()

    def _resize_candidate(self, width):
        self._drawer_width = max(320, min(width, self.width() - 530))
        self._layout_drawer()

    def _layout_drawer(self):
        compact = self.width() < 850 and not self.candidate.isHidden()
        self._main_panel.setVisible(not compact)
        self.candidate.grip.setVisible(not compact)
        self.candidate.setFixedWidth(max(320, self.width() - 32) if compact else
                                     max(320, min(self._drawer_width, self.width() - 530)))

    def show_pairing_preview(self, rows):
        self._early_title.setText(self._tr(f"已初步匹配 {len(rows)} 页，正在校验文件…",
                                           f"Matched {len(rows)} pages, verifying files…"))
        self._early_spinner.show()
        self._content_stack.setCurrentWidget(self._early_page)

    def _empty_hint(self) -> str:
        return self._tr(
            "请先选择底图、顶图和输出文件夹，再点击「自动匹配」\n确认配对后，点击「开始重嵌」",
            "Select the base, top and output folders, then click Auto Match.\nReview the pairs before starting the remake.",
        )

    def _build_empty_page(self) -> QWidget:
        self._empty_desc = QLabel(self._empty_hint(), self._content_stack)
        self._empty_desc.setObjectName("muted")
        self._empty_desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_desc.setWordWrap(True)
        return self._empty_desc

    def _build_table_page(self) -> QWidget:
        page = QWidget(self._content_stack)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._sub_toolbar = _SubToolbar(page)

        self.sort_combo = AnimatedComboBox(self._sub_toolbar)
        self.sort_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.sort_combo.setMinimumContentsLength(6)
        self.sort_combo.setMinimumWidth(104)
        for mode, (cn, en) in _SORT_OPTIONS:
            self.sort_combo.addItem(self._tr(cn, en), mode)
        self.sort_combo.currentIndexChanged.connect(self._apply_sort)

        self.sort_dir_btn = ToolbarButton(self._sub_toolbar)
        self.sort_dir_btn.clicked.connect(self._toggle_sort_dir)
        self.thumb_size_btn = ToolbarButton(self._sub_toolbar)
        self.thumb_size_btn.clicked.connect(self._show_thumb_slider)

        self.bulk_bar = self._build_bulk_bar()
        def divider():
            line = QLabel(" ", self._sub_toolbar)
            line.setFixedSize(1, 18)
            line.setStyleSheet("background:rgba(150,150,150,95); border:none;")
            return line
        self.find = QLineEdit(self._sub_toolbar)
        self.find.setMaximumWidth(170)
        self.find.setClearButtonEnabled(True)
        self.search_action = self.find.addAction(self._search_icon(), QLineEdit.ActionPosition.LeadingPosition)
        self.find.setAccessibleName(self._tr("搜索文件名或状态", "Search filename or state"))
        self.find.textChanged.connect(self._apply_filter_text)

        for widget in (self.sort_combo, self.sort_dir_btn, self.thumb_size_btn, self.bulk_bar):
            if widget is self.bulk_bar:
                self._sub_toolbar.add_widget(divider())
            self._sub_toolbar.add_widget(widget)
        self._sub_toolbar.add_widget(divider())
        self._count_buttons = {}
        for mode in ("matched", "unmatched", "selected"):
            btn = QPushButton(self._sub_toolbar)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setCheckable(True)
            btn.setStyleSheet("QPushButton {background: transparent; border:none; padding:4px;}"
                              "QPushButton:hover, QPushButton:checked {background:rgba(120,163,225,55);}")
            btn.clicked.connect(lambda checked, key=mode: self._filter_count(key if checked else None))
            self._count_buttons[mode] = btn
            self._sub_toolbar.add_widget(btn)
        self._sub_toolbar.add_widget(QLabel(self._sub_toolbar), stretch=True)
        from PyQt6.QtCore import QVariantAnimation, QEasingCurve
        self._find_anim = QVariantAnimation(self)
        self._find_anim.setDuration(160)
        self._find_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._find_anim.valueChanged.connect(self._find_width)
        self.find.setMinimumWidth(0)
        self.find.setMaximumWidth(36)
        self.find.installEventFilter(self)
        self.find.textChanged.connect(lambda value: self._expand_find(bool(value) or self.find.hasFocus()))
        self._bulk_badge = QLabel(self._sub_toolbar)
        self._bulk_badge.setMinimumHeight(30)
        self._sub_toolbar.add_widget(self._bulk_badge)
        self._sub_toolbar.add_widget(self.find, tail=True)

        self.table = MatchTableView(self._tr, self._palette, page)
        self.table.zoomRequested.connect(self._wheel_zoom)
        self.table.rowActionTriggered.connect(self.rowActionRequested.emit)
        self.table.selectionCountChanged.connect(self.set_selection_count)

        layout.addWidget(self._sub_toolbar)
        layout.addWidget(self.table, 1)
        return page

    def _search_icon(self):
        from PyQt6.QtGui import QIcon, QPainter, QPixmap

        pixmap = QPixmap(48, 48)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        tool_svg("search", self._palette).render(painter)
        painter.end()
        return QIcon(pixmap)

    def _find_width(self, width):
        self.find.setMaximumWidth(int(width))
        self._sub_toolbar.relayout()

    def _expand_find(self, opened):
        target = 170 if opened else 36
        if self._find_anim.endValue() == target:
            return
        self._find_anim.stop()
        self._find_anim.setStartValue(self.find.maximumWidth())
        self._find_anim.setEndValue(target)
        self._find_anim.start()

    def reset_filter(self):
        self.candidate.hide()
        self.find.clear()
        self._filter_count(None)

    def _filter_count(self, mode):
        self.candidate.hide()
        proxy = self.table.model()
        if proxy is None:
            return
        pages = []
        if mode == "selected":
            pages = [pair.raw.page_id for idx in self.table.selectionModel().selectedRows()
                     if (pair := idx.data(ROLE_PAIR)) is not None]
        if mode == "selected" and not pages:
            mode = None
        for key, btn in self._count_buttons.items():
            btn.setChecked(key == mode)
        proxy.filter_counts(mode, pages)

    def _update_counts(self):
        if not hasattr(self, "_count_buttons"):
            return
        for name in ("_bulk_badge", "selection_label", "selected_label"):
            badge = getattr(self, name, None)
            if isinstance(badge, QLabel):
                badge.hide()
        total, matched = self._stats[:2]
        for key, title, n in (
            ("matched", self._tr("已配对", "Paired"), matched),
            ("unmatched", self._tr("未配对", "Unpaired"), total - matched - self._stats[3]),
            ("selected", self._tr("已选", "Selected"), self._selection_count),
        ):
            self._count_buttons[key].setText(f"{title} {n}")
        self._sub_toolbar.relayout()

    def _build_bulk_bar(self) -> QWidget:
        bar = QWidget(self._sub_toolbar)
        row = QHBoxLayout(bar)
        row.setContentsMargins(4, 0, 4, 0)
        row.setSpacing(4)

        self._bulk_buttons = {}
        for action in ("lock", "unpair", "trash", "clear", "selected"):
            btn = ToolbarButton(bar)
            btn.clicked.connect(lambda _checked=False, a=action: self._on_bulk_clicked(a))
            row.addWidget(btn)
            self._bulk_buttons[action] = btn
        return bar

    def _refresh_tools(self):
        tr, p = self._tr, self._palette
        self.rename_btn.configure(
            "rename",
            tr("按底图文件名重命名顶图", "Rename top files to match base files"),
            p,
        )
        self.sort_dir_btn.configure(
            "chevron-down" if self._sort_desc else "chevron-up",
            tr("倒序，切换为正序", "Descending, switch to ascending") if self._sort_desc
            else tr("正序，切换为倒序", "Ascending, switch to descending"), p,
        )
        self.thumb_size_btn.configure(
            "maximize-2",
            tr("恢复标准图", "Standard thumbnails") if self._large_thumbs
            else tr("放大缩略图", "Enlarge thumbnails"), p, getattr(self, "_size_popup_open", False),
        )
        sm = self.table.selectionModel()
        pairs = [idx.data(ROLE_PAIR) for idx in sm.selectedRows()] if sm else []
        self._selection_kept = sum(pair.top is not None and not pair.decision.excluded for pair in pairs)
        locked = bool(pairs) and all(pair.explicit_lock for pair in pairs)
        self._lock_action = "unlock" if locked else "lock"
        buttons = self._bulk_buttons
        buttons["lock"].configure("lock", tr("解锁并恢复自动匹配", "Unlock and restore auto matching") if locked else tr("锁定", "Lock"),
                                  p, neutral=True)
        buttons["selected"].configure("play", tr("重嵌选中的有效配对", "Remake selected pairs"), p)
        buttons["unpair"].configure("link-off", tr("解除配对", "Unpair"), p)
        buttons["trash"].configure("trash", tr(
            "移出匹配，重启前忽略所选底图，不删除文件",
            "Ignore selected base pages until restart. Files are kept.",
        ), p)
        buttons["clear"].configure("list-x", tr("清空选择", "Clear selection"), p)
        for action, btn in buttons.items():
            available = self._selection_kept if action == "selected" else len(pairs)
            btn.setEnabled(bool(available) and (action == "clear" or self._task_state[0] is None))

    def _on_threshold_changed(self, value: object) -> None:
        val = float(value)
        self._header.relayout()
        self.candidate.listing.viewport().update()
        self.table.delegate.threshold = val
        self.table.viewport().update()
        self.thresholdChanged.emit(val)

    def _on_conflict_resolved(self, target_id: object, mode: str) -> None:
        if mode != "cancel":
            self.candidateReplaceRequested.emit(target_id, mode)

    def _on_bulk_clicked(self, action: str) -> None:
        if action == "clear":
            if getattr(self.table.model(), "count_mode", None) == "selected":
                self._filter_count(None)
            self.table.clearSelection()
        else:
            self.bulkActionRequested.emit(self._lock_action if action == "lock" else action)

    def _toggle_sort_dir(self) -> None:
        self._sort_desc = not self._sort_desc
        self._refresh_tools()
        self._apply_sort()

    def _apply_sort(self) -> None:
        mode = self.sort_combo.currentData() or "page"
        model = self.table.model()
        if isinstance(model, MatchSortProxy):
            model.set_sort_mode(mode, self._sort_desc)

    def _apply_filter_text(self, text: str) -> None:
        self.candidate.hide()
        model = self.table.model()
        if isinstance(model, QSortFilterProxyModel):
            model.setFilterFixedString(text)

    def show_estimate(self, count):
        self._estimated = count
        self._refresh_stats_text()

    def set_batch_count(self, count):
        self._batch_count = count

    def _refresh_stats_text(self) -> None:
        self._update_counts()
        total, matched, _, excluded = self._stats
        prefix = self._tr("已配对", "Paired")
        if self._estimated is not None:
            matched = self._estimated
            prefix = self._tr("预计配对", "Estimated")
        unpaired = total - matched - excluded
        scope = self._tr(f"未配对 {unpaired}", f"Unpaired {unpaired}")
        if excluded:
            scope += self._tr(f" · 已排除 {excluded}", f" · Excluded {excluded}")
        if self._task_state[0] in ("preflight", "export") and self._batch_count is not None:
            n = self._batch_count
            if n < total:
                scope = self._tr(f"部分重嵌 {n}/{total}", f"Partial remake {n}/{total}")
            else:
                scope = self._tr(f"全部重嵌 {total}", f"Remake all {total}")
        text = f"{prefix} {matched}/{total} · {scope}"
        self.stats_label.setText(text)
        self.stats_label.setToolTip(text)
        self._header.relayout()

    def _refresh_bulk_badge(self) -> None:
        self._bulk_badge.hide()
        self._bulk_badge.setText(
            self._tr(f"已选 {self._selection_count}", f"{self._selection_count} selected")
        )

    def ensureWidgetVisible(self, child: QWidget, _xmargin: int = 50, _ymargin: int = 50) -> None:  # noqa: N802
        """Ensure a child widget inside RemakeView is laid out and visible."""
        if child is not None and not child.isVisible():
            child.show()
        self._header.relayout()
        self._sub_toolbar.relayout()
        if self.layout() is not None:
            self.layout().activate()

    def set_rows_state(self, total: int, matched: int, kept: int, rejected: int) -> None:
        self._stats = (int(total), int(matched), int(kept), int(rejected))
        self._action_hints()
        self._batch_actions.layout().invalidate()
        if self._task_state[0] != 'match':
            self._content_stack.setCurrentIndex(1 if self._stats[0] > 0 else 0)
        self._refresh_stats_text()
        self._sub_toolbar.relayout()

    def _reset_empty_selection_filter(self):
        if not self._selection_count and getattr(self.table.model(), "count_mode", None) == "selected":
            self._filter_count(None)

    def set_selection_count(self, count: int) -> None:
        self._selection_count = max(0, int(count))
        if getattr(self.table.model(), "count_mode", None) == "selected" and not count:
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(0, self._reset_empty_selection_filter)
        self._update_counts()
        self._refresh_bulk_badge()
        self._refresh_tools()
        self._refresh_stats_text()
        self._action_hints()
        self._sub_toolbar.relayout()

    def _show_thumb_slider(self):
        from time import monotonic
        from PyQt6.QtCore import QTimer
        from PyQt6.QtWidgets import QSlider
        btn = self.thumb_size_btn
        if monotonic() - getattr(self, "_size_popup_closed_at", 0.0) < 0.22:
            return
        if not hasattr(self, "_size_popup"):
            popup = self._size_popup = QFrame(self, Qt.WindowType.Popup)
            popup.setObjectName("sizePopup")
            popup.installEventFilter(self)
            layout = QHBoxLayout(popup)
            layout.setContentsMargins(14, 8, 12, 8)
            slider = self._size_slider = QSlider(Qt.Orientation.Horizontal, popup)
            slider.setAccessibleName(self._tr("图片大小", "Image size"))
            slider.setRange(122, 360)
            slider.setFixedWidth(210)
            slider.setPageStep(10)
            slider.setValue(160)
            label = self._size_label = QLabel("160 px", popup)
            label.setMinimumWidth(58)
            layout.addWidget(slider)
            layout.addWidget(label)
            timer = QTimer(popup)
            timer.setSingleShot(True)
            timer.timeout.connect(lambda: self._resize_thumbs(slider.value()))
            def changed(value):
                label.setText(f"{value} px")
                if not timer.isActive():
                    timer.start(16)
            slider.valueChanged.connect(changed)
        popup = self._size_popup
        self._sync_size_slider(self.table.verticalHeader().defaultSectionSize() - 54)
        p = self._palette
        popup.setStyleSheet(
            f"QFrame#sizePopup {{ background:{p.bg_panel}; border:1px solid {p.border}; }}"
            f"QSlider::groove:horizontal {{ height:4px; background:{p.checkbox_border}; border-radius:2px; }}"
            f"QSlider::sub-page:horizontal {{ background:{p.accent}; border-radius:2px; }}"
            f"QSlider::handle:horizontal {{ width:14px; margin:-5px 0; border-radius:7px; background:{p.accent}; }}"
        )
        self._place_slider(popup, btn)
        self._size_slider.setFocus()

    @staticmethod
    def _place_slider(popup, btn):
        popup.adjustSize()
        pos = btn.mapToGlobal(QPoint(0, btn.height()+5))
        screen = btn.screen()
        if screen is not None:
            area = screen.availableGeometry()
            pos.setX(max(area.left(), min(pos.x(), area.right()-popup.width())))
            if pos.y()+popup.height() > area.bottom():
                pos.setY(max(area.top(), btn.mapToGlobal(QPoint()).y()-popup.height()-5))
        popup.move(pos)
        popup.show()

    def _sync_size_slider(self, height):
        from PyQt6.QtCore import QSignalBlocker
        with QSignalBlocker(self._size_slider):
            self._size_slider.setValue(height)
        self._size_label.setText(f"{height} px")

    def _wheel_zoom(self, delta):
        height = self.table.verticalHeader().defaultSectionSize() - 54
        self._resize_thumbs(max(122, min(360, height + delta)))

    def restore_thumb_size(self):
        from PyQt6.QtCore import QSettings, QTimer
        self._zoom_settings = QSettings("MangaRemake", "MatchingView")
        self._zoom_save = QTimer(self)
        self._zoom_save.setSingleShot(True)
        self._zoom_save.timeout.connect(self._save_zoom)
        value = self._zoom_settings.value("thumbnailHeight", 160, type=int)
        self._resize_thumbs(max(122, min(360, value)))

    def _save_zoom(self):
        self._zoom_settings.setValue("thumbnailHeight", self.table.delegate.thumb_height)

    def _resize_thumbs(self, height):
        table = self.table
        if hasattr(self, "_size_slider") and self._size_slider.value() != height:
            self._sync_size_slider(height)
        if hasattr(self, "_zoom_save"):
            self._zoom_save.start(250)
        row = table.rowAt(0)
        offset = -table.rowViewportPosition(row) / max(1, table.rowHeight(row)) if row >= 0 else 0
        table.delegate.thumb_height = height
        large = height > 160
        if large != self._large_thumbs:
            self._large_thumbs = large
            self._refresh_tools()
        table.verticalHeader().setDefaultSectionSize(height + 54)
        self._fit_match_panel()
        if row >= 0 and table.verticalScrollMode() == table.ScrollMode.ScrollPerPixel:
            table.verticalScrollBar().setValue(round((row + offset) * (height + 54)))
        table.viewport().update()

    def set_large_thumbs(self, large: bool) -> None:
        self._large_thumbs = bool(large)
        self._refresh_tools()
        self.table.set_large_thumbs(self._large_thumbs)
        self._fit_match_panel()
        self._sub_toolbar.relayout()

    def set_threshold_silent(self, val: float) -> None:
        # Preserve existing settings that use the full domain range or four decimals.
        clamped = float(val)
        from PyQt6.QtCore import QSignalBlocker
        with QSignalBlocker(self.threshold_stepper):
            self.threshold_stepper.setValue(clamped)
        self._header.relayout()
        self.candidate.listing.viewport().update()
        self.table.delegate.threshold = clamped
        self.table.viewport().update()

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self._batch_actions.setStyleSheet(
            f"QFrame#batchActions {{ background: {palette.bg_hover}; border: none; border-radius: 8px; }}"
        )
        divider = "rgba(255,255,255,38)" if palette.dark else "rgba(0,0,0,32)"
        self._batch_divider.setStyleSheet(f"background: {divider}; border: none;")
        self.batch_btn.apply_palette(palette)
        self.search_action.setIcon(self._search_icon())
        self.strategy.apply_palette(palette)
        self.match_btn.setStyleSheet(
            f"QPushButton#matchActionBtn {{ background-color: {palette.selected_bg}; color: {palette.accent_text_fg}; "
            f"border: 1px solid {palette.border}; border-radius: 0; border-top-right-radius: 8px; "
            "border-bottom-right-radius: 8px; padding: 0 14px; font-weight: 500; }"
            f"QPushButton#matchActionBtn:hover {{ border-color: {palette.accent}; }}"
            f"QPushButton#matchActionBtn:pressed {{ background-color: {palette.primary}; color: {palette.accent_text}; }}"
            f"QPushButton#matchActionBtn:disabled {{ color: {palette.text_subtle}; "
            f"background-color: {palette.bg_card}; border-color: {palette.border}; }}"
        )
        self.match_progress.apply_palette(palette)
        self.stop_btn.apply_palette(palette)
        self._main_panel.setStyleSheet(
            f"QFrame#panel {{ background-color: {palette.bg_panel}; "
            f"border: 1px solid {palette.border}; border-radius: 10px; }}"
        )
        self._sub_toolbar.setStyleSheet(
            f"QFrame#subToolbar {{ background-color: {palette.bg_panel}; "
            f"border-bottom: 1px solid {palette.border}; border-top-left-radius: 14px; "
            f"border-top-right-radius: 14px; }}"
        )
        self._page_title.setStyleSheet(f"color: {palette.text_main}; background: transparent;")
        self._empty_desc.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        self._early_title.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        self._early_spinner.apply_palette(palette)
        self.stats_label.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        self._style_threshold_stepper()
        self._bulk_badge.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        self._refresh_tools()
        self.table.apply_palette(palette)
        self.candidate.apply_palette(palette)
        self._header.relayout()
        self._sub_toolbar.relayout()

    def retranslate(self, tr: Translator) -> None:
        self._tr = tr
        self._page_title.setText(tr("重嵌", "Remake"))
        self.match_btn.setText(tr("自动匹配", "Auto Match"))
        self.threshold_stepper.retranslate(tr)
        self._action_hints()
        self._empty_desc.setText(self._empty_hint())
        self.match_progress.retranslate(tr)
        for idx, (_mode, (cn, en)) in enumerate(_SORT_OPTIONS):
            self.sort_combo.setItemText(idx, tr(cn, en))
        for idx, (_key, (cn, en)) in enumerate(_STRATEGY_OPTIONS):
            self.strategy.setItemText(idx, tr(cn, en))
        for idx, (_key, (cn, en)) in enumerate(_RECALC_OPTIONS):
            self.recalc.setItemText(idx, tr(cn, en))
        self._refresh_tools()
        self.find.setAccessibleName(tr("搜索文件名或状态", "Search filename or state"))
        self._refresh_stats_text()
        self._refresh_bulk_badge()
        self.table.retranslate(tr)
        self.candidate.retranslate(tr)
        self._header.relayout()
        self._sub_toolbar.relayout()
