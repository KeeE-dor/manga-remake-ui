"""Rust-parity Remake view with responsive header, match table, and inline 320px candidate drawer."""
from __future__ import annotations

from typing import Callable

from PyQt6.QtCore import (
    QItemSelectionModel,
    QEvent,
    QPoint,
    QRect,
    QSize,
    QSortFilterProxyModel,
    Qt,
    pyqtSignal,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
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
from .transport import TransportButton
from .widgets import AnimatedComboBox, StatusPill, StepperControl

Translator = Callable[[str, str], str]

_HEADER_BREAKPOINT = 860
_HEADER_GAP = 8
_HEADER_ROW_GAP = 8

_SORT_OPTIONS = (
    ("page", ("按页数", "By Page")),
    ("anomaly", ("异常优先", "Anomalies First")),
    ("score", ("相似度", "Similarity")),
    ("locked", ("锁定优先", "Locked First")),
)

_STRATEGY_OPTIONS = (
    ("model", ("算法匹配", "AI Match")),
    ("name", ("名字匹配", "By Name")),
    ("order", ("页数匹配", "By Order")),
)

_RECALC_OPTIONS = (
    ("align.geometry", ("重新对齐", "Realign")),
    ("mask.coverage", ("重生成蒙版", "Remask")),
    ("blend.soft_alpha", ("重新合成", "Reblend")),
)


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
        w = min(sz.width(), max(1, x_end - x0))
        if x > x0 and x + w > x_end:
            x, y, line_h = x0, y + line_h + row_gap, 0
        if apply:
            w_widget.setGeometry(x, y, w, sz.height())
        x += w + gap
        line_h = max(line_h, sz.height())
    return y + line_h


class _MatchSelector(AnimatedComboBox):
    """Keep the combo's popup and selection, but give its label a separate action."""

    def __init__(self, parent):
        super().__init__(parent)
        self.start = QPushButton(self)
        self.start.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start.setObjectName('matchStart')
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.currentTextChanged.connect(self.start.setAccessibleName)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.start.setGeometry(0, 0, max(0, self.width() - 32), self.height())

    def apply_palette(self, palette):
        self.start.setStyleSheet(
            'QPushButton#matchStart { background: transparent; padding: 0; border: none;'
            f' border-right: 1px solid {palette.checkbox_border}; border-radius: 0; }}'
            'QPushButton#matchStart:hover { background: rgba(128,128,128,0.12); }'
            'QPushButton#matchStart:pressed { background: rgba(128,128,128,0.24); }'
            f'QPushButton#matchStart:focus {{ border-bottom: 1px solid {palette.accent}; }}'
        )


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

    def _row_width(self, widgets: list[QWidget]) -> int:
        if not widgets:
            return 0
        return sum(w.sizeHint().width() for w in widgets) + _HEADER_GAP * (len(widgets) - 1)

    def _place_row(self, widgets: list[QWidget], x: int, y: int, row_h: int) -> None:
        cursor = x
        for widget in widgets:
            sz = widget.sizeHint()
            widget.setGeometry(cursor, y + (row_h - sz.height()) // 2, sz.width(), sz.height())
            cursor += sz.width() + _HEADER_GAP

    def _compute_height(self, width: int, *, apply: bool) -> int:
        left_w = self._row_width(self._left)
        right_w = self._row_width(self._right)
        row_h = max((w.sizeHint().height() for w in self._left + self._right), default=32)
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
        fixed_w = sum(w.sizeHint().width() for w in fixed) + 6 * max(0, len(fixed) - 1)
        if fixed_w <= avail_w:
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
                w = sz.width()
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
        super().setModel(model)
        self._configure_columns()
        sm = self.selectionModel()
        if sm is not None:
            sm.selectionChanged.connect(self._on_selection_changed)
            self._on_selection_changed()

    def _configure_columns(self) -> None:
        model = self.model()
        if model is None or model.columnCount() < 5:
            return
        head = self.horizontalHeader()
        head.setMinimumSectionSize(56)
        head.setStretchLastSection(False)
        fixed_widths = {0: 64, 2: 136, 4: 112}
        for col in range(5):
            if col in fixed_widths:
                head.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
                head.resizeSection(col, fixed_widths[col])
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
        if len(selected) > 1:
            self.delegate.checked_rows = {self._source_row(idx) for idx in selected}
        else:
            self.delegate.checked_rows.clear()
        self.viewport().update()
        self.selectionCountChanged.emit(len(selected))

    def _repaint_view_row(self, row: int) -> None:
        model = self.model()
        if model is None or not (0 <= row < model.rowCount()):
            return
        left_rect = self.visualRect(model.index(row, 0))
        right_rect = self.visualRect(model.index(row, max(0, model.columnCount() - 1)))
        self.viewport().update(left_rect.united(right_rect))

    def _set_hover_state(self, row: int, action: str | None, pointer: bool) -> None:
        prev_row = self.delegate.hovered_row
        changed = (prev_row, self.delegate.hovered_action) != (row, action)
        self.delegate.hovered_row = row
        self.delegate.hovered_action = action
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
            self._set_hover_state(idx.row() if over_chk else -1, None, over_chk)
            return
        self._set_hover_state(-1, None, False)
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._set_hover_state(-1, None, False)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            idx = self.indexAt(pos)
            if idx.isValid() and self._handle_cell_press(idx, pos):
                event.accept()
                return
        super().mousePressEvent(event)

    def _handle_cell_press(self, idx, pos: QPoint) -> bool:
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
                if sm is not None:
                    sm.setCurrentIndex(idx, QItemSelectionModel.SelectionFlag.NoUpdate)
                self.rowActionTriggered.emit(source_row, action)
                return True
        return False

    def set_large_thumbs(self, large: bool) -> None:
        self.delegate.set_large_thumbs(large)
        row_h = MatchRowDelegate.ROW_LARGE if large else MatchRowDelegate.ROW_STD
        self.verticalHeader().setDefaultSectionSize(row_h)
        self.doItemsLayout()
        self.viewport().update()

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.delegate.apply_palette(palette)
        self.viewport().update()

    def retranslate(self, tr: Translator) -> None:
        self._tr = tr
        self.viewport().update()


class CandidateDrawer(QFrame):
    """320px inline manual pairing drawer with occupied-target conflict resolution."""

    conflictResolved = pyqtSignal(object, str)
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
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)
        root.addLayout(self._build_header())

        self._subtitle = QLabel(self)
        self._subtitle.setObjectName("muted")
        self._subtitle.setMinimumWidth(0)
        self._subtitle.hide()
        root.addWidget(self._subtitle)

        self._build_conflict_banner()
        root.addWidget(self._conflict_banner)

        self.listing = QListView(self)
        self._card_delegate = CandidateCardDelegate(self._palette, self.listing)
        self.listing.setItemDelegate(self._card_delegate)
        self.listing.setSpacing(4)
        self.listing.setUniformItemSizes(True)
        self.listing.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.listing.clicked.connect(self._on_item_clicked)
        self.listing.doubleClicked.connect(self._on_confirm_clicked)
        root.addWidget(self.listing, 1)

        self._replace_btn = QPushButton(self._tr("换配并锁定", "Replace and pin"), self)
        self._replace_btn.setProperty("variant", "primary")
        self._replace_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._replace_btn.clicked.connect(self._on_confirm_clicked)
        root.addWidget(self._replace_btn)

        self.apply_palette(self._palette)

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
        header.addWidget(self._close_btn)
        return header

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
        self._reuse_btn = self._make_conflict_btn(self._tr("同时配对", "Reuse"), "reuse", primary=True)
        self._swap_btn = self._make_conflict_btn(self._tr("交换", "Swap"), "swap")
        self._transfer_btn = self._make_conflict_btn(self._tr("转移", "Transfer"), "transfer")
        self._cancel_conflict_btn = self._make_conflict_btn(self._tr("取消", "Cancel"), "cancel")
        for btn in (self._reuse_btn, self._swap_btn, self._transfer_btn, self._cancel_conflict_btn):
            btn_row.addWidget(btn)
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
        elided = self._subtitle.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, 286)
        self._subtitle.setText(elided)
        self._subtitle.setToolTip(text)
        self._subtitle.show()

    def _refresh_conflict_text(self) -> None:
        tags = "、".join(f"#{o + 1}" for o in self._conflict_occupants) if self._conflict_occupants else "#?"
        self._conflict_label.setText(
            self._tr(
                f"已配给 {tags}，可选择复用、交换或转移",
                f"Assigned to {tags}: reuse, swap, or transfer",
            )
        )
        self._swap_btn.setVisible(len(self._conflict_occupants) == 1)

    def set_target_page(self, row_idx: int, raw_name: str) -> None:
        self._row_idx = row_idx
        self._raw_name = raw_name
        self.clear_conflict()
        self._refresh_subtitle()

    def show_conflict(self, target_id, occupants) -> None:
        self._conflict_target = target_id
        self._conflict_occupants = list(occupants or ())
        self._refresh_conflict_text()
        self._conflict_banner.show()

    def clear_conflict(self) -> None:
        self._conflict_target = None
        self._conflict_occupants = []
        self._conflict_banner.hide()

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.setStyleSheet(
            f"CandidateDrawer#panel {{ background-color: {palette.bg_panel}; "
            f"border: 1px solid {palette.border}; border-radius: 14px; }}"
        )
        self._title.setStyleSheet(f"color: {palette.text_main}; background: transparent;")
        self._subtitle.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        self._conflict_banner.setStyleSheet(
            f"QFrame#conflictBanner {{ background-color: {palette.heat_mid_bg}; "
            f"border: 1px solid {palette.heat_mid_text}; border-radius: 8px; }}"
        )
        self._conflict_label.setStyleSheet(f"color: {palette.heat_mid_text}; background: transparent;")
        self._card_delegate.apply_palette(palette)
        self.listing.viewport().update()

    def retranslate(self, tr: Translator) -> None:
        self._tr = tr
        self._title.setText(tr("手动配对", "Manual Pairing"))
        self._replace_btn.setText(tr("换配并锁定", "Replace and pin"))
        self._reuse_btn.setText(tr("同时配对", "Reuse"))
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

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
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
        self.threshold_stepper = StepperControl(
            self._palette,
            float_mode=True,
            prefix=self._tr("匹配阈值", "Threshold"),
            parent=header,
        )
        self.threshold_stepper.setRange(0.10, 0.99)
        self.threshold_stepper.setSingleStep(0.05)
        self.threshold_stepper.setDecimals(2)
        self.threshold_stepper.setValue(0.75)
        self.threshold_stepper.valueChanged.connect(self._on_threshold_changed)
        header.add_left(self._page_title)
        header.add_left(self.threshold_stepper)

        self.strategy = _MatchSelector(header)
        for key, labels in _STRATEGY_OPTIONS:
            self.strategy.addItem(self._tr(*labels), key)
        self.match_btn = self.strategy.start
        self.match_btn.clicked.connect(lambda: self.matchRequested.emit(self.strategy.currentData()))
        self.rename_btn = QPushButton(self._tr("重命名", "Rename"), header)
        self.rename_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rename_btn.clicked.connect(self.renameRequested.emit)
        group = QWidget(header)
        row = QHBoxLayout(group)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.batch_btn = TransportButton("play", self._palette, group)
        self.stop_btn = TransportButton("stop", self._palette, group)
        row.addWidget(self.batch_btn)
        row.addWidget(self.stop_btn)
        self.stop_btn.hide()
        self._task_state = (None, False, False)
        self._action_hints()
        for control in (self.strategy, self.rename_btn, group):
            header.add_right(control)
        return header

    def _action_hints(self):
        name, paused, _ = self._task_state
        action = self._tr("开始重嵌", "Start remake")
        if name in ("export", "preflight"):
            action = self._tr("继续", "Resume") if paused else self._tr("暂停", "Pause")
        for button, hint in ((self.batch_btn, action), (self.stop_btn, self._tr("停止", "Stop")),
                             (self.rename_btn, self._tr("按底图文件名重命名顶图", "Rename top files to match base files"))):
            button.setToolTip(hint)
            button.setAccessibleName(hint)
        self.strategy.setToolTip(self._tr("选择匹配方式", "Choose matching method"))
        self.match_btn.setToolTip(self._tr("开始匹配", "Start matching"))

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
        self._task_state = state
        active = name in ("export", "preflight")
        self.strategy.setEnabled(name is None)
        self.rename_btn.setEnabled(name is None)
        self.stop_btn.setVisible(active)
        self.stop_btn.setEnabled(active and not stopping)
        self.batch_btn.set_kind("pause" if active and not paused else "play")
        self.batch_btn.setEnabled(name is None or (name == "export" and not stopping))
        self._action_hints()
        self._header.relayout()

    def _build_workspace(self) -> QHBoxLayout:
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(16)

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
        panel_layout.addWidget(self._content_stack, 1)

        self.candidate = CandidateDrawer(self._tr, self._palette, self)
        self.candidate.hide()
        self.candidate.replaceRequested.connect(self.candidateReplaceRequested.emit)
        self.candidate.conflictResolved.connect(self._on_conflict_resolved)

        body.addWidget(self._main_panel, 1)
        body.addWidget(self.candidate)
        self.candidate.installEventFilter(self)
        return body

    def eventFilter(self, obj, event):
        if obj is self.candidate and event.type() in (QEvent.Type.Show, QEvent.Type.Hide):
            self._layout_drawer()
        return super().eventFilter(obj, event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_drawer()

    def _layout_drawer(self):
        compact = self.width() < 850 and not self.candidate.isHidden()
        self._main_panel.setVisible(not compact)
        self.candidate.setFixedWidth(max(320, self.width() - 32) if compact else 320)

    def _empty_hint(self) -> str:
        return self._tr(
            "请在左下角选择顶图 底图 输出文件夹\n在右上角开始重嵌",
            "Select the top, base and output folders at the bottom left.\nStart the remake at the top right.",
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

        self.sort_dir_btn = QPushButton(self._tr("正序 ↑", "Asc ↑"), self._sub_toolbar)
        self.sort_dir_btn.setProperty("variant", "compact")
        self.sort_dir_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sort_dir_btn.clicked.connect(self._toggle_sort_dir)

        self.thumb_size_btn = QPushButton(self._tr("标准图", "Standard"), self._sub_toolbar)
        self.thumb_size_btn.setProperty("variant", "compact")
        self.thumb_size_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.thumb_size_btn.clicked.connect(lambda: self.set_large_thumbs(not self._large_thumbs))

        self.bulk_bar = self._build_bulk_bar()
        self.stats_label = QLabel(self._sub_toolbar)
        self.stats_label.setObjectName("subtle")
        self.stats_label.setMinimumWidth(0)
        self.stats_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        self.find = QLineEdit(self._sub_toolbar)
        self.find.setMaximumWidth(170)
        self.find.setClearButtonEnabled(True)
        self.find.setPlaceholderText(self._tr("筛选文件名或状态...", "Filter filename or state..."))
        self.find.textChanged.connect(self._apply_filter_text)

        for widget in (self.sort_combo, self.sort_dir_btn, self.thumb_size_btn, self.bulk_bar):
            self._sub_toolbar.add_widget(widget)
        self._sub_toolbar.add_widget(self.stats_label, stretch=True)
        self._sub_toolbar.add_widget(self.find, tail=True)

        self.table = MatchTableView(self._tr, self._palette, page)
        self.table.rowActionTriggered.connect(self.rowActionRequested.emit)
        self.table.selectionCountChanged.connect(self.set_selection_count)

        layout.addWidget(self._sub_toolbar)
        layout.addWidget(self.table, 1)
        return page

    def _build_bulk_bar(self) -> QWidget:
        bar = QWidget(self._sub_toolbar)
        row = QHBoxLayout(bar)
        row.setContentsMargins(4, 0, 4, 0)
        row.setSpacing(4)

        self._bulk_badge = StatusPill("", "accent", self._palette, bar)
        row.addWidget(self._bulk_badge)

        specs = (
            ("lock", ("锁定", "Lock"), False),
            ("unlock", ("解锁", "Unlock"), False),
            ("unpair", ("解除配对", "Unpair"), False),
            ("export", ("重嵌选中", "Remake selected"), True),
            ("exclude", ("排除", "Exclude"), False),
            ("clear", ("清空", "Clear"), False),
        )
        self._bulk_buttons: list[tuple[str, tuple[str, str], QPushButton]] = []
        for action, labels, primary in specs:
            btn = QPushButton(self._tr(*labels), bar)
            btn.setProperty("variant", "primary" if primary else "compact")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, a=action: self._on_bulk_clicked(a))
            row.addWidget(btn)
            self._bulk_buttons.append((action, labels, btn))
        bar.hide()
        return bar

    def _on_threshold_changed(self, value: object) -> None:
        val = float(value)
        self.table.delegate.threshold = val
        self.table.viewport().update()
        self.thresholdChanged.emit(val)

    def _on_conflict_resolved(self, target_id: object, mode: str) -> None:
        if mode != "cancel":
            self.candidateReplaceRequested.emit(target_id, mode)

    def _on_bulk_clicked(self, action: str) -> None:
        if action == "clear":
            self.table.clearSelection()
        self.bulkActionRequested.emit(action)

    def _toggle_sort_dir(self) -> None:
        self._sort_desc = not self._sort_desc
        self.sort_dir_btn.setText(
            self._tr("倒序 ↓", "Desc ↓") if self._sort_desc else self._tr("正序 ↑", "Asc ↑")
        )
        self._apply_sort()

    def _apply_sort(self) -> None:
        mode = self.sort_combo.currentData() or "page"
        model = self.table.model()
        if isinstance(model, MatchSortProxy):
            model.set_sort_mode(mode, self._sort_desc)

    def _apply_filter_text(self, text: str) -> None:
        model = self.table.model()
        if isinstance(model, QSortFilterProxyModel):
            model.setFilterFixedString(text)

    def _refresh_stats_text(self) -> None:
        total, matched, kept, rejected = self._stats
        self.stats_label.setText(
            self._tr(
                f"已配对 {matched}/{total} · 将处理 {kept} · 已排除 {rejected}",
                f"Paired {matched}/{total} · Process {kept} · Excluded {rejected}",
            )
        )

        self.stats_label.setToolTip(self.stats_label.text())

    def _refresh_bulk_badge(self) -> None:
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
        if self._task_state[0] != 'match':
            self._content_stack.setCurrentIndex(1 if self._stats[0] > 0 else 0)
        self._refresh_stats_text()
        self._sub_toolbar.relayout()

    def set_selection_count(self, count: int) -> None:
        self._selection_count = max(0, int(count))
        self._refresh_bulk_badge()
        self.bulk_bar.setVisible(self._selection_count > 1)
        self._sub_toolbar.relayout()

    def set_large_thumbs(self, large: bool) -> None:
        self._large_thumbs = bool(large)
        self.thumb_size_btn.setText(
            self._tr("大图", "Large") if self._large_thumbs else self._tr("标准图", "Standard")
        )
        self.table.set_large_thumbs(self._large_thumbs)
        self._sub_toolbar.relayout()

    def set_threshold_silent(self, val: float) -> None:
        # Preserve existing settings that use the full domain range or four decimals.
        clamped = float(val)
        self.threshold_stepper.blockSignals(True)
        self.threshold_stepper.setRange(min(0.10, clamped), max(0.99, clamped))
        self.threshold_stepper.setDecimals(4 if round(clamped, 2) != clamped else 2)
        self.threshold_stepper.setValue(clamped)
        self._header.relayout()
        self.threshold_stepper.blockSignals(False)
        self.table.delegate.threshold = clamped
        self.table.viewport().update()

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.batch_btn.apply_palette(palette)
        self.strategy.apply_palette(palette)
        self.match_progress.apply_palette(palette)
        self.stop_btn.apply_palette(palette)
        self._main_panel.setStyleSheet(
            f"QFrame#panel {{ background-color: {palette.bg_panel}; "
            f"border: 1px solid {palette.border}; border-radius: 14px; }}"
        )
        self._sub_toolbar.setStyleSheet(
            f"QFrame#subToolbar {{ background-color: {palette.bg_panel}; "
            f"border-bottom: 1px solid {palette.border}; border-top-left-radius: 14px; "
            f"border-top-right-radius: 14px; }}"
        )
        self._page_title.setStyleSheet(f"color: {palette.text_main}; background: transparent;")
        self._empty_desc.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        self.stats_label.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        self.threshold_stepper.apply_palette(palette)
        self._bulk_badge.apply_palette(palette)
        self.table.apply_palette(palette)
        self.candidate.apply_palette(palette)
        self._header.relayout()
        self._sub_toolbar.relayout()

    def retranslate(self, tr: Translator) -> None:
        self._tr = tr
        self._page_title.setText(tr("重嵌", "Remake"))
        self.threshold_stepper._prefix.setText(tr("匹配阈值", "Threshold"))
        self.rename_btn.setText(tr("重命名", "Rename"))
        self._action_hints()
        self._empty_desc.setText(self._empty_hint())
        self.match_progress.retranslate(tr)
        for idx, (_mode, (cn, en)) in enumerate(_SORT_OPTIONS):
            self.sort_combo.setItemText(idx, tr(cn, en))
        for idx, (_key, (cn, en)) in enumerate(_STRATEGY_OPTIONS):
            self.strategy.setItemText(idx, tr(cn, en))
        for idx, (_key, (cn, en)) in enumerate(_RECALC_OPTIONS):
            self.recalc.setItemText(idx, tr(cn, en))
        self.sort_dir_btn.setText(tr("倒序 ↓", "Desc ↓") if self._sort_desc else tr("正序 ↑", "Asc ↑"))
        self.thumb_size_btn.setText(tr("大图", "Large") if self._large_thumbs else tr("标准图", "Standard"))
        self.find.setPlaceholderText(tr("筛选文件名或状态...", "Filter filename or state..."))
        for _action, labels, btn in self._bulk_buttons:
            btn.setText(tr(*labels))
        self._refresh_stats_text()
        self._refresh_bulk_badge()
        self.table.retranslate(tr)
        self.candidate.retranslate(tr)
        self._header.relayout()
        self._sub_toolbar.relayout()
