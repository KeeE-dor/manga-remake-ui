"""High-DPI antialiased Qt delegates matching the Rust GPUI reference layout."""
from __future__ import annotations

from PyQt6.QtCore import QPoint, QRect, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QStyle, QStyledItemDelegate, QStyleOptionViewItem

from .table import (
    ROLE_CAND_OCCUPANTS,
    ROLE_CAND_PIXMAP,
    ROLE_CAND_SCORE,
    ROLE_CAND_USAGE,
    ROLE_PAIR,
    ROLE_PIXMAP,
    ROLE_QUEUE_STATUS,
    ROLE_ROW_INDEX,
    Role,
)
from .theme import DARK_PALETTE, Palette


def _color(spec: str) -> QColor:
    if spec.startswith("rgba(") and spec.endswith(")"):
        parts = [int(p.strip()) for p in spec[5:-1].split(",")]
        return QColor(parts[0], parts[1], parts[2], parts[3])
    return QColor(spec)


def _ui_font(px: int, bold: bool = False) -> QFont:
    font = QFont("Microsoft YaHei UI")
    font.setPixelSize(px)
    font.setBold(bold)
    return font


def _mono_font(px: int, bold: bool = False) -> QFont:
    font = QFont("Consolas")
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPixelSize(px)
    font.setBold(bold)
    return font


def _draw_rounded(
    painter: QPainter,
    rect: QRect | QRectF,
    radius: float,
    fill: QColor | None = None,
    border: QColor | None = None,
    border_width: float = 1.0,
) -> None:
    rf = QRectF(rect)
    if border is not None:
        half = border_width * 0.5
        rf = rf.adjusted(half, half, -half, -half)
        painter.setPen(QPen(border, border_width))
    else:
        painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(fill if fill is not None else Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(rf, radius, radius)


def _draw_pill(
    painter: QPainter,
    rect: QRect,
    bg: QColor,
    fg: QColor,
    text: str,
    font: QFont,
    radius: float = 6.0,
) -> None:
    _draw_rounded(painter, rect, radius, fill=bg)
    painter.setFont(font)
    painter.setPen(fg)
    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


def _draw_contained_pixmap(painter: QPainter, slot: QRect, pixmap: QPixmap) -> None:
    if pixmap.isNull() or slot.width() <= 2 or slot.height() <= 2:
        return
    inner = slot.adjusted(2, 2, -2, -2)
    dpr = pixmap.devicePixelRatio() or 1.0
    pw = pixmap.width() / dpr
    ph = pixmap.height() / dpr
    if pw <= 0 or ph <= 0:
        return
    scale = min(inner.width() / pw, inner.height() / ph)
    tw, th = max(1, round(pw * scale)), max(1, round(ph * scale))
    target = QRect(
        inner.left() + (inner.width() - tw) // 2,
        inner.top() + (inner.height() - th) // 2,
        tw,
        th,
    )
    painter.drawPixmap(target, pixmap)


def _elide(font: QFont, text: str, max_width: int) -> str:
    return QFontMetrics(font).elidedText(text, Qt.TextElideMode.ElideRight, max(0, max_width))


def _owner_from_option(option: QStyleOptionViewItem):
    widget = option.widget
    if widget is None or not hasattr(widget, "model"):
        return None
    model = widget.model()
    if hasattr(model, "sourceModel") and model.sourceModel() is not None:
        model = model.sourceModel()
    return getattr(model, "owner", None)


def _tr_from_option(option: QStyleOptionViewItem):
    owner = _owner_from_option(option)
    trx = getattr(owner, "trx", None)
    return trx if callable(trx) else (lambda cn, en: cn)


def _setup_painter(painter: QPainter) -> None:
    painter.save()
    painter.setRenderHints(
        QPainter.RenderHint.Antialiasing
        | QPainter.RenderHint.TextAntialiasing
        | QPainter.RenderHint.SmoothPixmapTransform
    )


class MatchRowDelegate(QStyledItemDelegate):
    """5-column match list delegate aligned with Rust `views/match_list/row.rs`."""

    THUMB_STD = 160
    THUMB_LARGE = 280
    ROW_STD = 214
    ROW_LARGE = 334

    def __init__(self, palette: Palette | None = None, parent=None):
        super().__init__(parent)
        self.palette: Palette = palette or DARK_PALETTE
        self.large_thumbs: bool = False
        self.hovered_row: int = -1
        self.hovered_action: str | None = None
        self.threshold: float = 0.75
        self.checked_rows: set[int] = set()

    def apply_palette(self, palette: Palette) -> None:
        self.palette = palette

    def set_large_thumbs(self, large: bool) -> None:
        self.large_thumbs = bool(large)

    @staticmethod
    def checkbox_rect(cell_rect: QRect) -> QRect:
        return QRect(cell_rect.left() + 10, cell_rect.top() + (cell_rect.height() - 16) // 2, 16, 16)

    @staticmethod
    def checkbox_hit_rect(cell_rect: QRect) -> QRect:
        return MatchRowDelegate.checkbox_rect(cell_rect).adjusted(-5, -5, 5, 5)

    @staticmethod
    def hit_test_checkbox(cell_rect: QRect, pos: QPoint) -> bool:
        return MatchRowDelegate.checkbox_hit_rect(cell_rect).contains(pos)

    @staticmethod
    def action_buttons(pair, tr_fn=None) -> list[tuple[str, str]]:
        tr = tr_fn or (lambda cn, en: cn)
        d = pair.decision
        toggle = ("restore", tr("恢复", "Restore")) if d.excluded else ("exclude", tr("排除", "Exclude"))
        if pair.top is None:
            return [toggle, ("pair", tr("手动配对", "Pair"))]
        lock = ("unlock", tr("解锁", "Unlock")) if d.locked else ("lock", tr("锁定", "Lock"))
        return [
            toggle,
            ("edit", tr("编辑", "Edit")),
            ("swap", tr("换图", "Swap")),
            lock,
            ("unpair", tr("解除配对", "Unpair")),
        ]

    @staticmethod
    def action_button_rects(cell_rect: QRect, actions) -> list[tuple[str, str, QRect]]:
        if not actions:
            return []
        btn_w = min(84, max(40, cell_rect.width() - 8))
        btn_h, gap = 26, 5
        total_h = len(actions) * btn_h + (len(actions) - 1) * gap
        start_y = cell_rect.top() + (cell_rect.height() - total_h) // 2
        x = cell_rect.left() + (cell_rect.width() - btn_w) // 2
        return [
            (key, label, QRect(x, start_y + i * (btn_h + gap), btn_w, btn_h))
            for i, (key, label) in enumerate(actions)
        ]

    @staticmethod
    def hit_test_action(cell_rect: QRect, pos: QPoint, pair, tr_fn=None) -> str | None:
        actions = MatchRowDelegate.action_buttons(pair, tr_fn)
        for key, _label, rect in MatchRowDelegate.action_button_rects(cell_rect, actions):
            if rect.contains(pos):
                return key
        return None

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:
        width = option.rect.width() if option.rect.width() > 0 else 120
        height = self.ROW_LARGE if self.large_thumbs else self.ROW_STD
        return QSize(width, height)

    def _is_multi_selected(self, option: QStyleOptionViewItem, is_selected: bool, src_row: int) -> bool:
        if not is_selected:
            return False
        if src_row in self.checked_rows:
            return True
        view = option.widget
        sm = view.selectionModel() if view is not None and hasattr(view, "selectionModel") else None
        return sm is not None and len(sm.selectedRows()) > 1

    def _paint_index_col(self, painter: QPainter, rect: QRect, index, checked: bool, src_row: int) -> None:
        p = self.palette
        chk = self.checkbox_rect(rect)
        if checked:
            _draw_rounded(painter, chk, 4.0, fill=_color(p.accent), border=_color(p.accent))
            painter.setFont(_ui_font(11, bold=True))
            painter.setPen(_color(p.accent_text))
            painter.drawText(chk, Qt.AlignmentFlag.AlignCenter, "✓")
        else:
            _draw_rounded(painter, chk, 4.0, fill=_color(p.checkbox_bg), border=_color(p.checkbox_border))
        text = index.data(Role.DisplayRole) or f"{src_row + 1:02d}"
        text_rect = QRect(chk.right() + 6, rect.top(), max(16, rect.right() - chk.right() - 10), rect.height())
        painter.setFont(_mono_font(12))
        painter.setPen(_color(p.text_muted))
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)

    def _paint_thumb_col(self, painter: QPainter, rect: QRect, index, pair, option) -> None:
        p = self.palette
        tr = _tr_from_option(option)
        col = index.column()
        slot_h = min(self.THUMB_LARGE if self.large_thumbs else self.THUMB_STD, max(20, rect.height() - 44))
        slot = QRect(rect.left() + 8, rect.top() + 10, max(12, rect.width() - 16), slot_h)
        _draw_rounded(painter, slot, 6.0, fill=_color(p.bg_input))
        pixmap = index.data(ROLE_PIXMAP)
        if isinstance(pixmap, QPixmap) and not pixmap.isNull():
            _draw_contained_pixmap(painter, slot, pixmap)
        else:
            placeholder = "..." if (col == 1 or pair.top is not None) else tr("无配对", "Unpaired")
            painter.setFont(_ui_font(12))
            painter.setPen(_color(p.text_muted))
            painter.drawText(slot, Qt.AlignmentFlag.AlignCenter, placeholder)
        label = index.data(Role.DisplayRole) or ""
        font = _ui_font(12)
        painter.setFont(font)
        painter.setPen(_color(p.text_muted if col == 3 and pair.top is None else p.text_main))
        label_rect = QRect(rect.left() + 8, slot.bottom() + 8, max(12, rect.width() - 16), 20)
        painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, _elide(font, label, label_rect.width()))

    def _score_style(self, pair, option) -> tuple[str, str, str, tuple[str, str] | None]:
        p, d, tr = self.palette, pair.decision, _tr_from_option(option)
        if d.score is not None:
            text = f"{d.score * 100:.1f}%"
            if d.score >= 0.85:
                bg, fg = p.heat_high_bg, p.heat_high_text
            elif d.score >= self.threshold:
                bg, fg = p.heat_mid_bg, p.heat_mid_text
            else:
                bg, fg = p.heat_low_bg, p.heat_low_text
        elif pair.top is not None:
            text = tr("人工", "Manual") if d.source.value == "manual" else tr("已配对", "Paired")
            bg, fg = p.bg_hover, p.text_muted
        else:
            text, bg, fg = tr("未匹配", "Unmatched"), p.bg_hover, p.text_muted
        note = None
        if d.excluded:
            note = (tr("已排除", "Excluded"), p.heat_low_text)
        elif d.status.value == "needs_review":
            note = (tr("需复核", "Review"), p.heat_mid_text)
        elif d.locked and pair.top is not None:
            note = (tr("已锁定", "Pinned"), p.heat_high_text)
        return text, bg, fg, note

    def _paint_score_col(self, painter: QPainter, rect: QRect, pair, option, src_row) -> None:
        text, bg, fg, note = self._score_style(pair, option)
        owner = _owner_from_option(option)
        if src_row in getattr(owner, "failed_rows", ()):
            note = (_tr_from_option(option)("处理失败", "Failed"), self.palette.heat_low_text)
        pill_font = _mono_font(12, bold=True)
        pill_w = min(max(64, rect.width() - 12), max(64, QFontMetrics(pill_font).horizontalAdvance(text) + 20))
        pill_h = 24
        total_h = pill_h + (24 if note else 0)
        top = rect.top() + (rect.height() - total_h) // 2
        pill_rect = QRect(rect.left() + (rect.width() - pill_w) // 2, top, pill_w, pill_h)
        _draw_pill(painter, pill_rect, _color(bg), _color(fg), text, pill_font, radius=6.0)
        if note is not None:
            note_text, note_fg = note
            note_rect = QRect(rect.left() + 4, pill_rect.bottom() + 6, max(12, rect.width() - 8), 18)
            painter.setFont(_ui_font(11))
            painter.setPen(_color(note_fg))
            painter.drawText(note_rect, Qt.AlignmentFlag.AlignCenter, note_text)

    def _paint_actions_col(self, painter: QPainter, rect: QRect, index, pair, option) -> None:
        p = self.palette
        tr = _tr_from_option(option)
        actions = self.action_buttons(pair, tr)
        font = _ui_font(12)
        painter.setFont(font)
        is_dark = p.bg_app == "#0f0f10"
        hover_bg = QColor("#2f2f35") if is_dark else QColor("#e2e2e7")
        for key, label, brect in self.action_button_rects(rect, actions):
            hovered = self.hovered_row == index.row() and self.hovered_action == key
            fill = hover_bg if hovered else _color(p.bg_hover)
            border = _color(p.border) if hovered else None
            _draw_rounded(painter, brect, 6.0, fill=fill, border=border, border_width=1.0)
            painter.setPen(_color(p.text_main))
            painter.drawText(brect, Qt.AlignmentFlag.AlignCenter, label)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        _setup_painter(painter)
        try:
            p, r = self.palette, option.rect
            pair = index.data(ROLE_PAIR)
            raw_idx = index.data(ROLE_ROW_INDEX)
            src_row = raw_idx if isinstance(raw_idx, int) else index.row()
            is_selected = bool(option.state & QStyle.StateFlag.State_Selected)
            multi = self._is_multi_selected(option, is_selected, src_row)
            painter.fillRect(r, _color(p.bg_hover if is_selected else p.bg_panel))
            painter.fillRect(QRect(r.left(), r.bottom(), r.width(), 1), _color(p.accent if multi else p.border_row))
            if pair is None:
                return
            col = index.column()
            if col == 0:
                self._paint_index_col(painter, r, index, is_selected or src_row in self.checked_rows, src_row)
            elif col in (1, 3):
                self._paint_thumb_col(painter, r, index, pair, option)
            elif col == 2:
                self._paint_score_col(painter, r, pair, option, src_row)
            elif col == 4:
                self._paint_actions_col(painter, r, index, pair, option)
        finally:
            painter.restore()


class CandidateCardDelegate(QStyledItemDelegate):
    """Candidate drawer card delegate aligned with Rust `candidate_drawer.rs`."""

    CARD_HEIGHT = 164

    def __init__(self, palette: Palette | None = None, parent=None):
        super().__init__(parent)
        self.palette: Palette = palette or DARK_PALETTE

    def apply_palette(self, palette: Palette) -> None:
        self.palette = palette

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:
        width = option.rect.width() if option.rect.width() > 0 else 280
        return QSize(width, self.CARD_HEIGHT)

    def _usage_pill(self, usage: str, occupants: list[int], tr) -> tuple[str, str, str]:
        p = self.palette
        if usage == "current":
            return tr("当前配对", "Current"), p.primary, p.accent_text
        if usage == "occupied":
            tags = ",".join(f"#{o + 1}" for o in occupants) if occupants else "?"
            return tr(f"已配给 {tags}", f"Used {tags}"), p.heat_mid_bg, p.heat_mid_text
        return tr("可配对", "Available"), p.heat_high_bg, p.heat_high_text

    def _paint_info_row(self, painter: QPainter, row_rect: QRect, index, option) -> None:
        p = self.palette
        tr = _tr_from_option(option)
        score = index.data(ROLE_CAND_SCORE)
        score_text = f"{score * 100:.1f}%" if score is not None else "--"
        score_font = _mono_font(11, bold=True)
        score_w = QFontMetrics(score_font).horizontalAdvance(score_text) + 4
        score_rect = QRect(row_rect.left(), row_rect.top(), score_w, row_rect.height())
        painter.setFont(score_font)
        painter.setPen(_color(p.text_main if score is not None else p.text_muted))
        painter.drawText(score_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, score_text)

        usage = index.data(ROLE_CAND_USAGE) or "available"
        occupants = index.data(ROLE_CAND_OCCUPANTS) or []
        pill_text, pill_bg, pill_fg = self._usage_pill(usage, occupants, tr)
        pill_font = _ui_font(10, bold=(usage == "current"))
        pill_w = QFontMetrics(pill_font).horizontalAdvance(pill_text) + 12
        pill_x = score_rect.right() + 6
        pill_rect = QRect(pill_x, row_rect.top() + (row_rect.height() - 18) // 2, pill_w, 18)
        _draw_pill(painter, pill_rect, _color(pill_bg), _color(pill_fg), pill_text, pill_font, radius=4.0)

        raw_display = index.data(Role.DisplayRole) or ""
        name = raw_display.split("   ", 1)[-1].rsplit(" · ", 1)[-1]
        name_x = pill_rect.right() + 6
        name_w = row_rect.right() - name_x + 1
        if name_w > 10:
            name_font = _ui_font(11)
            painter.setFont(name_font)
            painter.setPen(_color(p.text_muted))
            name_rect = QRect(name_x, row_rect.top(), name_w, row_rect.height())
            painter.drawText(name_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, _elide(name_font, name, name_w))

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        _setup_painter(painter)
        try:
            p = self.palette
            card = option.rect.adjusted(4, 3, -4, -3)
            usage = index.data(ROLE_CAND_USAGE) or "available"
            active = bool(option.state & QStyle.StateFlag.State_Selected) or usage == "current"
            border_col = _color(p.accent if active else p.border)
            _draw_rounded(painter, card, 12.0, fill=_color(p.bg_card), border=border_col, border_width=1.5 if active else 1.0)
            inner = card.adjusted(8, 8, -8, -8)
            slot_h = min(108, max(20, inner.height() - 32))
            slot = QRect(inner.left(), inner.top(), inner.width(), slot_h)
            _draw_rounded(painter, slot, 6.0, fill=_color(p.bg_input))
            pixmap = index.data(ROLE_CAND_PIXMAP) or index.data(Role.DecorationRole)
            if isinstance(pixmap, QPixmap) and not pixmap.isNull():
                _draw_contained_pixmap(painter, slot, pixmap)
            else:
                painter.setFont(_ui_font(11))
                painter.setPen(_color(p.text_muted))
                painter.drawText(slot, Qt.AlignmentFlag.AlignCenter, "...")
            info_y = slot.bottom() + 8
            info_rect = QRect(inner.left(), info_y, inner.width(), max(18, inner.bottom() - info_y + 1))
            self._paint_info_row(painter, info_rect, index, option)
        finally:
            painter.restore()


class EditorQueueDelegate(QStyledItemDelegate):
    """Editor right-hand 256px queue delegate aligned with Rust `editor/queue.rs`."""

    ITEM_HEIGHT = 88

    def __init__(self, palette: Palette | None = None, parent=None):
        super().__init__(parent)
        self.palette: Palette = palette or DARK_PALETTE

    def apply_palette(self, palette: Palette) -> None:
        self.palette = palette

    def sizeHint(self, option: QStyleOptionViewItem, index) -> QSize:
        width = option.rect.width() if option.rect.width() > 0 else 256
        return QSize(width, self.ITEM_HEIGHT)

    def _tone_colors(self, tone: str) -> tuple[str, str]:
        p = self.palette
        mapping = {
            "high": (p.heat_high_bg, p.heat_high_text),
            "accent": (p.primary, p.accent_text),
            "mid": (p.heat_mid_bg, p.heat_mid_text),
            "low": (p.heat_low_bg, p.heat_low_text),
        }
        return mapping.get(tone, (p.bg_input, p.text_muted))

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        _setup_painter(painter)
        try:
            p, r = self.palette, option.rect
            status = index.data(ROLE_QUEUE_STATUS)
            badge_text, tone = status if isinstance(status, tuple) and len(status) == 2 else ("待重嵌", "neutral")
            active = bool(option.state & QStyle.StateFlag.State_Selected) or tone == "accent"
            painter.fillRect(r, _color(p.bg_hover if active else p.bg_card))
            painter.fillRect(QRect(r.left(), r.bottom(), r.width(), 1), _color(p.border_row))

            inner = r.adjusted(10, 6, -10, -6)
            thumb_h = min(74, inner.height())
            slot = QRect(inner.left(), inner.top() + (inner.height() - thumb_h) // 2, 56, thumb_h)
            _draw_rounded(painter, slot, 5.0, fill=_color(p.bg_input))
            pixmap = index.data(ROLE_PIXMAP)
            if isinstance(pixmap, QPixmap) and not pixmap.isNull():
                _draw_contained_pixmap(painter, slot, pixmap)

            rx = slot.right() + 10
            rw = max(16, inner.right() - rx + 1)
            stack_top = inner.top() + max(0, (inner.height() - 44) // 2)
            title = index.data(Role.DisplayRole) or ""
            title_font = _ui_font(12, bold=True)
            painter.setFont(title_font)
            painter.setPen(_color(p.text_main))
            title_rect = QRect(rx, stack_top, rw, 18)
            painter.drawText(title_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, _elide(title_font, title, rw))

            pill_font = _ui_font(11)
            pill_w = min(rw, QFontMetrics(pill_font).horizontalAdvance(badge_text) + 12)
            pill_rect = QRect(rx, title_rect.bottom() + 6, pill_w, 20)
            bg, fg = self._tone_colors(tone)
            _draw_pill(painter, pill_rect, _color(bg), _color(fg), badge_text, pill_font, radius=4.0)
        finally:
            painter.restore()
