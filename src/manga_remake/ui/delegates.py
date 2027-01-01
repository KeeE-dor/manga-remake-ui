"""High-DPI antialiased Qt delegates matching the Rust GPUI reference layout."""
from __future__ import annotations

from PyQt6.QtCore import QPoint, QRect, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QAbstractItemView, QStyle, QStyledItemDelegate, QStyleOptionViewItem

from .table import (
    ROLE_CAND_OCCUPANTS,
    ROLE_CAND_PIXMAP,
    ROLE_CAND_SCORE,
    ROLE_CAND_USAGE,
    ROLE_PAIR,
    ROLE_PIXMAP,
    ROLE_QUEUE_STATUS,
    ROLE_ROW_INDEX,
    ROLE_SORT,
    Role,
)
from .theme import DARK_PALETTE, Palette, UI_FAMILIES
from PyQt6.QtGui import QPainterPath
from .transport import tool_svg


def _color(spec: str) -> QColor:
    if spec.startswith("rgba(") and spec.endswith(")"):
        parts = [int(p.strip()) for p in spec[5:-1].split(",")]
        return QColor(parts[0], parts[1], parts[2], parts[3])
    return QColor(spec)


def _ui_font(px: int, bold: bool = False) -> QFont:
    font = QFont()
    font.setFamilies(list(UI_FAMILIES))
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


def _draw_contained_pixmap(painter: QPainter, slot: QRect, pixmap: QPixmap, accent=None) -> None:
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
    outline = QPainterPath()
    outline.addRoundedRect(QRectF(target).adjusted(.5, .5, -.5, -.5), 4, 4)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setClipPath(outline, Qt.ClipOperation.IntersectClip)
    painter.drawPixmap(target, pixmap)
    edge = _color(accent) if accent else QColor(175, 180, 192, 54)
    if accent:
        edge.setAlpha(115)
    painter.setPen(QPen(edge, 2 if accent else 1))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(outline)
    painter.restore()
    return target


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


def _score_color(p, score, threshold):
    if score < threshold:
        return p.heat_low_text
    return p.heat_mid_text if score < min(1., round(threshold + .10, 6)) else p.heat_high_text


def _schedule_viewport_repaint(view, rect: QRect, interval_ms: int = 45) -> None:
    from time import monotonic
    from PyQt6.QtCore import QTimer
    from PyQt6.QtGui import QRegion
    vp = view.viewport() if hasattr(view, "viewport") else view
    if not hasattr(vp, "_dot_timer"):
        vp._dot_region = QRegion()
        timer = vp._dot_timer = QTimer(vp)
        timer.setSingleShot(True)
        def repaint():
            region, vp._dot_region = vp._dot_region, QRegion()
            vp.update(region)
        timer.timeout.connect(repaint)
    vp._dot_region = vp._dot_region.united(QRegion(rect))
    if not vp._dot_timer.isActive():
        vp._dot_timer.start(90 if monotonic() < getattr(vp, "_fast_until", 0) else interval_ms)


def _paint_spinner(painter: QPainter, center: QPoint, radius: int, view, palette: Palette) -> None:
    from time import monotonic
    from .widgets import _should_animate
    animate = view is not None and _should_animate(view)
    angle = ((monotonic() % 0.85) / 0.85) * 360.0 if animate else 0.0
    arc_rect = QRectF(center.x() - radius, center.y() - radius, radius * 2, radius * 2)
    painter.save()
    painter.setBrush(Qt.BrushStyle.NoBrush)
    track = _color(palette.text_muted)
    track.setAlpha(60)
    painter.setPen(QPen(track, 1.8))
    painter.drawEllipse(arc_rect)
    pen = QPen(_color(palette.accent), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.drawArc(arc_rect, round((90.0 - angle) * 16), -250 * 16)
    painter.restore()
    if animate:
        pad = radius + 4
        _schedule_viewport_repaint(view, QRect(center.x() - pad, center.y() - pad, pad * 2, pad * 2), 33)


def _breathing_dots(painter, rect, option, palette):
    from math import sin
    from time import monotonic
    painter.save()
    painter.setPen(Qt.PenStyle.NoPen)
    from .widgets import _should_animate
    animate = option.widget is not None and _should_animate(option.widget)
    phase = monotonic() * 4.5 if animate else 0.
    for i in range(3):
        color = _color(palette.text_muted)
        color.setAlphaF(.58 + .38 * sin(phase - i * .85))
        painter.setBrush(color)
        painter.drawEllipse(rect.center() + QPoint((i-1)*9, 0), 3, 3)
    painter.restore()
    if animate:
        _schedule_viewport_repaint(option.widget, rect, 45)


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
        self.pairing_row = -1
        self.apply_palette(self.palette)

    def apply_palette(self, palette: Palette) -> None:
        self.palette = palette
        self._icons = {action: tool_svg(name, palette) for action, name in {
            "edit": "square-pen", "swap": "refresh-ccw", "pair": "link",
            "lock": "lock-open", "unlock": "lock", "trash": "trash", "unpair": "link-off",
        }.items()}

    def set_large_thumbs(self, large: bool) -> None:
        self.compact = False
        self.large_thumbs = bool(large)

    @staticmethod
    def checkbox_rect(cell_rect: QRect) -> QRect:
        return QRect(cell_rect.center().x() - 7, cell_rect.center().y() - 19, 16, 16)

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
        remove = ("trash", tr("移出匹配，重启前忽略此底图", "Ignore this base page until restart"))
        if pair.top is None:
            return [("pair", tr("手动配对", "Pair")), remove]
        lock = ("unlock", tr("解锁", "Unlock")) if d.locked else ("lock", tr("锁定", "Lock"))
        return [
            ("edit", tr("编辑", "Edit")),
            ("swap", tr("换图", "Swap")),
            lock,
            ("unpair", tr("解除配对", "Unpair")),
            remove,
        ]

    @staticmethod
    def action_button_rects(cell_rect: QRect, actions) -> list[tuple[str, str, QRect]]:
        if not actions:
            return []
        btn_w = btn_h = 30
        gap = 4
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
        height = getattr(self, "thumb_height", self.THUMB_LARGE if self.large_thumbs else self.THUMB_STD) + 54
        return QSize(width, height)

    def _paint_index_col(self, painter: QPainter, rect: QRect, index, checked: bool, src_row: int) -> None:
        p = self.palette
        chk = self.checkbox_rect(rect)
        if checked:
            _draw_rounded(painter, chk, 4.0, fill=_color(p.accent), border=_color(p.accent))
            x, y = chk.x(), chk.y()
            tick = QPainterPath()
            tick.moveTo(x + 3.6, y + 8.2)
            tick.lineTo(x + 6.6, y + 11.2)
            tick.lineTo(x + 12.4, y + 5.1)
            pen = QPen(QColor("#ffffff"), 1.7, Qt.PenStyle.SolidLine,
                       Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.strokePath(tick, pen)
        else:
            _draw_rounded(painter, chk, 4.0, fill=_color(p.checkbox_bg), border=_color(p.checkbox_border))
        text = index.data(Role.DisplayRole) or f"{src_row + 1:02d}"
        text_rect = QRect(rect.left(), chk.bottom()+5, rect.width(), 18)
        painter.setFont(_mono_font(12))
        painter.setPen(_color(p.accent_text_fg if checked else p.text_muted))
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, text)

    def failure_at(self, index, rect, pos):
        if not index.isValid() or index.column() != 3:
            return None
        pair = index.data(ROLE_PAIR)
        if pair is None:
            return None
        entry = getattr(self, "_failure_hits", {}).get(pair.raw.page_id)
        if entry and entry[0] == pair and entry[1].contains(pos - rect.topLeft()):
            return entry[2]
        return None

    def _paint_result(self, painter, rect, target, pair, option):
        from time import monotonic
        owner = _owner_from_option(option)
        pid = pair.raw.page_id
        if not hasattr(self, "_failure_hits"):
            self._failure_hits = {}
        self._failure_hits.pop(pid, None)
        result = getattr(owner, "_row_results", {}).get(pid)
        if not result or result[0] != pair:
            return
        _, state, reason = result
        from .motion import phase
        from .widgets import _should_animate
        view = owner.table
        vp = view.viewport()
        now = monotonic()
        animate = _should_animate(vp)
        if state in ("running", "saving", "cancelled"):
            if state != "cancelled" and (pid not in owner._batch_pending_pids or not owner._is_batch_running()):
                return
            if state != "cancelled" and owner.flow.paused.is_set():
                state = "paused"
            else:
                alpha = 1.
                if state == "cancelled":
                    alpha = 1 - (now-reason)/.15
                    if not animate or alpha <= 0:
                        return
                bar = QRect(target.left(), target.bottom()-2, target.width(), 3)
                if animate:
                    phase(view, ("activity", pid), state, bar, 100, continuous=True)
                painter.save()
                painter.setOpacity(alpha)
                painter.fillRect(bar, QColor(0,0,0,135))
                if state == "saving" or not animate:
                    import math
                    painter.setOpacity(.72+.28*math.sin(now*5) if animate else 1.)
                    painter.fillRect(bar, QColor("#ff817e"))
                else:
                    width = max(1, bar.width()//3)
                    x = int(abs(now*1.4 % 2 - 1)*(bar.width()-width))
                    painter.fillRect(QRect(bar.left()+x, bar.top(), width, 3), QColor("#ff817e"))
                painter.restore()
                if state != "running" or not reason or not animate or now-reason >= .15:
                    return
                state = "retrying"
        fading = state == "retrying"
        if fading and (not animate or now-reason >= .15):
            return
        badge = QRect(target.right()-22, target.top()+3, 20, 20)
        if state == "failed":
            hit = badge.adjusted(-3,-3,3,3).translated(-rect.topLeft())
            self._failure_hits[pid] = (pair, hit, reason)
        painter.save()
        t = phase(view, ("badge", pid), (state, id(result)), rect, 190)
        if fading:
            painter.setOpacity(1-t)
            state = "failed"
            t = 1.
        elif state != "failed":
            painter.setOpacity(t)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#19191c"))
        painter.drawEllipse(badge)
        painter.translate(badge.center())
        if state == "failed":
            scale = .7 + .3*t + .18*4*t*(1-t)
            painter.scale(scale, scale)
        color = {"done":"#62e9ab","failed":"#ff666d","paused":"#ffd161"}[state]
        painter.setPen(QPen(QColor(color), 2.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        if state == "done":
            step = min(1., t*3)
            painter.drawLine(-5,0,round(-5+4*step),round(4*step))
            if t > 1/3:
                step = (t*3-1)/2
                painter.drawLine(-1,4,round(-1+7*step),round(4-8*step))
        elif state == "paused":
            for x in (-2,3):
                painter.drawLine(x,-4,x,5)
        else:
            painter.drawLine(0,-5,0,1)
            painter.drawPoint(0,5)
        painter.restore()

    def _paint_thumb_col(self, painter: QPainter, rect: QRect, index, pair, option) -> None:
        p = self.palette
        if isinstance(option.widget, QAbstractItemView) and option.widget.verticalScrollBar().isSliderDown():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        tr = _tr_from_option(option)
        col = index.column()
        slot_h = max(20, rect.height() - 54)
        slot = QRect(rect.left() + 8, rect.top() + 10, max(12, rect.width() - 16), slot_h)
        pixmap = index.data(ROLE_PIXMAP)
        if isinstance(pixmap, QPixmap) and not pixmap.isNull():
            hovered = option.state & QStyle.StateFlag.State_MouseOver
            # Scrolling can repaint only a strip of the thumbnail. Keep its opacity constant.
            target = _draw_contained_pixmap(painter, slot, pixmap, p.accent if hovered else None)
            if col == 3 and target is not None:
                self._paint_result(painter, rect, target, pair, option)
        elif col == 3 and pair.top is None:
            painter.save()
            painter.translate(slot.center())
            painter.setPen(QPen(_color(p.text_muted), 1.6))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRect(-11,-10,21,21), 3, 3)
            painter.drawEllipse(QRect(-7,-6,4,4))
            painter.drawLine(-10,8,0,0)
            painter.drawLine(0,0,9,8)
            painter.fillRect(QRect(2,-15,14,14), _color(p.bg_panel))
            painter.drawLine(4,-9,14,-9)
            painter.drawLine(9,-14,9,-4)
            painter.restore()
            return
        else:
            placeholder = "..." if (col == 1 or pair.top is not None) else tr("无配对", "Unpaired")
            painter.setFont(_ui_font(12))
            painter.setPen(_color(p.text_muted))
            painter.drawText(slot, Qt.AlignmentFlag.AlignCenter, placeholder)
            if col == 3:
                self._paint_result(painter, rect, slot, pair, option)
        label = index.data(Role.DisplayRole) or ""
        font = _ui_font(11)
        painter.setFont(font)
        painter.setPen(_color(p.text_muted))
        label_rect = QRect(slot.left(), slot.bottom() + 8, slot.width(), 20)
        painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, _elide(font, label, label_rect.width()))

    def _paint_score_col(self, painter, rect, index):
        score = index.data(ROLE_SORT)
        text = index.data(Role.DisplayRole)
        if not text:
            return
        p = self.palette
        color = p.heat_high_text if score >= 0.85 else (
            p.heat_mid_text if score >= self.threshold else p.heat_low_text
        )
        font = _ui_font(15)
        font.setFamilies(["Inter", "Segoe UI Variable Text", "Segoe UI", "Arial"])
        font.setWeight(QFont.Weight.DemiBold)
        font.setPixelSize(15)
        painter.setFont(font)
        painter.setPen(_color(color))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_actions_col(self, painter, rect, index, pair, option):
        actions = self.action_buttons(pair, _tr_from_option(option))
        for key, _, box in self.action_button_rects(rect, actions):
            persistent = key in ("swap", "pair", "lock", "unlock", "locked")
            if not persistent and self.hovered_row != index.row():
                continue
            painter.save()
            if not persistent:
                painter.setOpacity(getattr(self, "action_alpha", 1.0))
            if key in ("swap", "pair") and self.pairing_row == index.data(ROLE_ROW_INDEX):
                _draw_rounded(painter, box, 6, fill=_color(self.palette.selected_bg))
            elif self.hovered_row == index.row() and self.hovered_action == key:
                _draw_rounded(painter, box, 6, fill=_color(self.palette.border))
            target = QRectF(box).adjusted(6, 6, -6, -6)
            if ((key in ("trash", "exclude") and self.hovered_action == key)
                    or (key in ("lock", "unlock", "locked") and pair.decision.locked)):
                icon = QPixmap(48, 48)
                icon.fill(Qt.GlobalColor.transparent)
                ink = QPainter(icon)
                self._icons[key].render(ink, QRectF(icon.rect()))
                ink.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
                ink.fillRect(icon.rect(), QColor("#ff525c"))
                ink.end()
                painter.drawPixmap(target, icon, QRectF(icon.rect()))
            else:
                self._icons[key].render(painter, target)
            painter.restore()

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        _setup_painter(painter)
        try:
            p, r = self.palette, option.rect
            pair = index.data(ROLE_PAIR)
            raw_idx = index.data(ROLE_ROW_INDEX)
            src_row = raw_idx if isinstance(raw_idx, int) else index.row()
            is_selected = bool(option.state & QStyle.StateFlag.State_Selected)
            painter.fillRect(r, _color(p.bg_panel))
            if self.hovered_row == index.row():
                tint = QColor("#ffffff" if p.dark else "#000000")
                tint.setAlpha(round(9 * getattr(self, "action_alpha", 1.0)))
                painter.fillRect(r, tint)
            divider = _color(p.border_row)
            divider.setAlpha(125)
            painter.fillRect(QRect(r.left(), r.bottom(), r.width(), 1), divider)
            if pair is None:
                return
            col = index.column()
            if col == 0:
                self._paint_index_col(painter, r, index, is_selected, src_row)
            elif col in (1, 3):
                self._paint_thumb_col(painter, r, index, pair, option)
            elif col == 2:
                scores = getattr(getattr(_owner_from_option(option), "model", None), "pair_scores", None)
                if scores is not None and pair.top is not None:
                    value = scores.scores.get(src_row)
                    if value is not None:
                        font = _ui_font(15)
                        font.setFamilies(["Inter", "Segoe UI Variable Text", "Segoe UI", "Arial"])
                        font.setWeight(QFont.Weight.Medium)
                        painter.setFont(font)
                        painter.setPen(_color(_score_color(p, value, self.threshold)))
                        painter.drawText(r, Qt.AlignmentFlag.AlignCenter, f"{value:.1%}")
                        return
                    if src_row not in scores.failed:
                        _breathing_dots(painter, r, option, p)
                        return
                self._paint_score_col(painter, r, index)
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
        score_font = _ui_font(15)
        score_font.setFamilies(["Inter", "Segoe UI Variable Text", "Segoe UI", "Arial"])
        score_font.setWeight(QFont.Weight.Medium)
        score_w = max(36, QFontMetrics(score_font).horizontalAdvance(score_text) + 4)
        score_rect = QRect(row_rect.left(), row_rect.top(), score_w, row_rect.height())
        painter.setFont(score_font)
        table = getattr(getattr(index.model(), "owner", None), "table", None)
        threshold = getattr(getattr(table, "delegate", None), "threshold", .75)
        tone = p.text_muted if score is None else _score_color(p, score, threshold)
        painter.setPen(_color(tone))
        if score is None and index.data(Role.UserRole) in getattr(index.model(), "pending_scores", ()):
            _breathing_dots(painter, score_rect, option, p)
        else:
            painter.drawText(score_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, score_text)

        usage = index.data(ROLE_CAND_USAGE) or "available"
        occupants = index.data(ROLE_CAND_OCCUPANTS) or []
        pill_text, pill_bg, pill_fg = self._usage_pill(usage, occupants, tr)
        pill_font = _ui_font(11)
        pill_x = score_rect.right() + 9
        available = row_rect.right() - pill_x + 1
        if available < 24:
            return
        pill_text = _elide(pill_font, pill_text, max(12, available - 68))
        pill_w = min(available, QFontMetrics(pill_font).horizontalAdvance(pill_text) + 12)
        pill_rect = QRect(pill_x, row_rect.top() + (row_rect.height() - 18) // 2, pill_w, 18)
        dot = QColor("#77aaff") if usage == "current" else _color(pill_fg)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot)
        painter.drawEllipse(QRectF(pill_x, pill_rect.center().y()-2, 6, 6))
        painter.setFont(pill_font)
        painter.setPen(_color(p.text_main))
        painter.drawText(pill_rect.adjusted(10, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter, pill_text)

        raw_display = index.data(Role.DisplayRole) or ""
        name = raw_display.split("   ", 1)[-1].rsplit(" · ", 1)[-1]
        name_x = pill_rect.right() + 9
        name_w = row_rect.right() - name_x + 1
        if name_w > 10:
            name_font = _ui_font(12)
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
            if option.state & QStyle.StateFlag.State_Selected:
                _draw_rounded(painter, card, 8, fill=QColor(116,174,255,34),
                              border=QColor("#76a8eb"), border_width=1)
            inner = card.adjusted(8, 8, -8, -8)
            slot_h = min(108, max(20, inner.height() - 32))
            slot = QRect(inner.left(), inner.top(), inner.width(), slot_h)
            pixmap = index.data(ROLE_CAND_PIXMAP) or index.data(Role.DecorationRole)
            if isinstance(pixmap, QPixmap) and not pixmap.isNull():
                from .motion import phase
                hot = bool(option.state & QStyle.StateFlag.State_MouseOver)
                t = phase(option.widget, ("candidate", index.row()), hot, card, 135)
                pad = round(2*t) if hot else 0
                _draw_contained_pixmap(painter, slot.adjusted(-pad,-pad,pad,pad), pixmap)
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
    """Keep selection independent from save and failure states."""

    ITEM_HEIGHT = 76

    def __init__(self, palette: Palette | None = None, parent=None):
        super().__init__(parent)
        self.palette = palette or DARK_PALETTE

    def apply_palette(self, palette: Palette) -> None:
        self.palette = palette

    def sizeHint(self, option, index):
        return QSize(48, self.ITEM_HEIGHT)

    def paint(self, painter, option, index):
        from .motion import phase
        pair = index.data(ROLE_PAIR)
        if not pair:
            return
        _setup_painter(painter)
        try:
            view = option.widget or self.parent()
            p, r = self.palette, option.rect
            pid = pair.raw.page_id
            label, tone = index.data(ROLE_QUEUE_STATUS)
            selected = bool(option.state & QStyle.StateFlag.State_Selected)
            hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
            compact = r.width() < 120
            painter.fillRect(r, _color(p.bg_card))
            t = phase(view, ("queue", pid), (selected, hover), r, 100)
            card = r.adjusted(6, 2, -6, -2)
            if selected or hover:
                bg = _color(p.accent if selected else p.text_main)
                bg.setAlpha(round((32 if selected else 14) * (.55 + .45*t)))
                border = _color(p.accent) if selected else None
                if border is not None:
                    border.setAlpha(round(80 * (.55 + .45*t)))
                _draw_rounded(painter, card, 8, fill=bg, border=border, border_width=1.0)
            if selected:
                bar = QRectF(card.left() + 1.0, card.top() + 12.0, 3.0, max(8.0, card.height() - 24.0))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(_color(p.accent))
                painter.drawRoundedRect(bar, 1.5, 1.5)
            slot = QRect(r.center().x()-22 if compact else r.left()+14, r.top()+6, 44, 64)
            pixmap = index.data(ROLE_PIXMAP)
            if isinstance(pixmap, QPixmap) and not pixmap.isNull():
                _draw_contained_pixmap(painter, slot, pixmap)
            else:
                _draw_rounded(painter, slot, 4, fill=_color(p.bg_input))
            x = slot.right()+10
            if not compact:
                font = _ui_font(13)
                painter.setFont(font)
                painter.setPen(_color(p.text_main))
                title = QRect(x, r.top()+15, r.right()-x-8, 21)
                painter.drawText(title, Qt.AlignmentFlag.AlignVCenter,
                                 _elide(font, index.data(Role.DisplayRole), title.width()))
            if compact and tone in ("high", "low", "mid", "loading"):
                point = QPoint(slot.right()-4, slot.top()+5)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(_color(p.bg_card))
                painter.drawEllipse(point, 9, 9)
            else:
                point = QPoint(x+7, r.top()+49)
            if tone == "high":
                painter.setPen(QPen(_color(p.heat_high_text), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawLine(point+QPoint(-5,0), point+QPoint(-1,4))
                painter.drawLine(point+QPoint(-1,4), point+QPoint(6,-4))
            elif tone == "loading":
                _paint_spinner(painter, point, 6, view, p)
            elif tone == "pending":
                if not compact:
                    pen = QPen(_color(p.text_subtle), 1.6, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap)
                    pen.setDashPattern([2.4, 2.4])
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(pen)
                    painter.drawEllipse(point, 5, 5)
            elif tone in ("low", "mid"):
                color = _color(p.danger if tone == "low" else p.heat_mid_text)
                painter.setBrush(Qt.BrushStyle.NoBrush if tone == "low" else color)
                painter.setPen(QPen(color, 1.6))
                painter.drawEllipse(point, 6 if tone == "low" else 3, 6 if tone == "low" else 3)
                if tone == "low":
                    painter.drawLine(point+QPoint(0,-3), point)
                    painter.drawPoint(point+QPoint(0,3))
            elif not compact:
                painter.setFont(_ui_font(11))
                painter.setPen(_color(p.text_muted))
                painter.drawText(QRect(x, r.top()+39, r.right()-x, 20), Qt.AlignmentFlag.AlignVCenter, label)
        finally:
            painter.restore()
