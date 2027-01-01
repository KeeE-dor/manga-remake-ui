"""Sidebar outline glyphs on a 24-unit grid, painted at the device scale."""
import math

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QPainterPath, QPen, QPolygonF


def _stroke(p, *points):
    p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in points]))


def _folder(p, name, motion):
    path = QPainterPath(QPointF(9, 20))
    path.lineTo(4, 20)
    path.quadTo(2, 20, 2, 18)
    path.lineTo(2, 6)
    path.quadTo(2, 4, 4, 4)
    path.lineTo(9, 4)
    path.lineTo(12, 7)
    path.lineTo(20, 7)
    path.quadTo(22, 7, 22, 9)
    path.lineTo(22, 11 if name == 'folder-output' else 18)
    if name != 'folder-output':
        path.quadTo(22, 20, 20, 20)
        path.lineTo(19, 20)
    p.drawPath(path)
    if name == 'folder-output':
        p.translate(4 * motion, 0)
        _stroke(p, (13, 17), (22, 17))
        _stroke(p, (18, 13), (22, 17), (18, 21))
    else:
        tip, wing = (22, 18) if name == 'folder-down' else (12, 16)
        p.translate(0, (4 if name == 'folder-down' else -3) * motion)
        _stroke(p, (15, 12), (15, 22))
        _stroke(p, (11, wing), (15, tip), (19, wing))


def _gear(p):
    outline = QPolygonF()
    for i in range(8):
        for offset, radius in ((-0.36, 8), (-0.16, 10.4), (0.16, 10.4), (0.36, 8)):
            a = i * math.pi / 4 + offset
            outline.append(QPointF(12 + radius * math.cos(a), 12 + radius * math.sin(a)))
    p.drawPolygon(outline)
    p.drawEllipse(QPointF(12, 12), 3.2, 3.2)


def draw_rail_item(p, rect, name, label, color, progress, phase=0.0, *, glyph_color=None):
    motion = math.sin(math.pi * phase) ** 2
    p.save()
    p.setRenderHint(p.RenderHint.Antialiasing)
    p.translate(10, (rect.height() - 18) / 2)
    p.scale(18 / 24, 18 / 24)
    p.setPen(QPen(glyph_color or color, 1.9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)
    if name == 'menu':
        for sign in (-1, 1):
            _stroke(p, (3 + 6 * progress, 12 + sign * 6), (21, 12 + sign * 6))
            _stroke(p, (3, 12), (3 + 4 * progress, 12 + sign * 4 * progress))
        _stroke(p, (3 + 7 * progress, 12), (21, 12))
    elif name in ('layers', 'copy'):
        lift = 1.6 * motion
        p.save()
        p.translate(0, -lift)
        _stroke(p, (12, 3), (21, 7.5), (12, 12), (3, 7.5), (12, 3))
        p.restore()
        _stroke(p, (3, 12), (12, 16.5), (21, 12))
        p.save()
        p.translate(0, lift)
        _stroke(p, (3, 16.5), (12, 21), (21, 16.5))
        p.restore()
    elif name == 'square-pen':
        _stroke(p, (12, 3), (5, 3), (3, 5), (3, 19), (5, 21), (19, 21), (21, 19), (21, 12))
        p.translate(4 * motion, 1.5 * math.sin(4 * math.pi * phase) * motion)
        _stroke(p, (9, 15), (10, 11), (19, 2), (22, 5), (13, 14), (9, 15))
    elif name == 'settings':
        p.translate(12, 12)
        p.rotate(45 * (1 - math.cos(math.pi * phase)))
        p.translate(-12, -12)
        _gear(p)
    else:
        _folder(p, name, motion)
    p.restore()
    if label and progress > 0:
        p.setOpacity(progress)
        p.setPen(color)
        area = rect.adjusted(36, 0, -6, 0)
        text = p.fontMetrics().elidedText(label, Qt.TextElideMode.ElideRight, max(0, area.width()))
        p.drawText(area, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
