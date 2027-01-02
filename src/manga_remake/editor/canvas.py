"""Qt canvas with cursor anchored zoom, soft brush cursor and reference sync."""
import math
from PyQt6.QtCore import QTimer, QEvent, QPointF, QRect, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QRegion, QTransform, qRgba
from PyQt6.QtWidgets import QWidget

from . import TILE

_OVERLAY_COLORS = [qRgba(239, 68, 68, i * 115 // 255) for i in range(256)]
_PAN_BUTTONS = Qt.MouseButton.LeftButton | Qt.MouseButton.MiddleButton | Qt.MouseButton.RightButton
_REF_PAN_BUTTONS = Qt.MouseButton.LeftButton | Qt.MouseButton.MiddleButton


def _image_scale(widget, doc, zoom):
    h, w = doc.mask.shape
    return zoom * min(widget.width() / w, widget.height() / h)


def _image_transform(widget, doc, zoom, offset):
    h, w = doc.mask.shape
    scale = _image_scale(widget, doc, zoom)
    center = QPointF(widget.rect().center()) + offset
    return QTransform().translate(center.x(), center.y()).scale(scale, scale).translate(-w / 2, -h / 2)


def _qimage(arr):
    fmt = QImage.Format.Format_RGB888 if arr.ndim == 3 else QImage.Format.Format_Grayscale8
    return QImage(arr.data, arr.shape[1], arr.shape[0], arr.strides[0], fmt)


def _dirty_rects(dirty_tiles, w, h) -> list[tuple[int, int, int, int]]:
    by_row: dict[int, list[int]] = {}
    for tx, ty in dirty_tiles:
        by_row.setdefault(ty, []).append(tx)
    runs: list[tuple[int, int, int, int]] = []
    for ty in sorted(by_row):
        ry0, ry1 = max(0, ty), min(h, ty + TILE)
        if ry0 >= ry1:
            continue
        run_x0 = run_x1 = None
        for tx in sorted(by_row[ty]):
            if run_x0 is None:
                run_x0, run_x1 = tx, tx + TILE
            elif tx <= run_x1:
                run_x1 = max(run_x1, tx + TILE)
            else:
                cx0, cx1 = max(0, run_x0), min(w, run_x1)
                if cx0 < cx1:
                    runs.append((cx0, ry0, cx1, ry1))
                run_x0, run_x1 = tx, tx + TILE
        if run_x0 is not None:
            cx0, cx1 = max(0, run_x0), min(w, run_x1)
            if cx0 < cx1:
                runs.append((cx0, ry0, cx1, ry1))
    if not runs:
        return []
    min_x0 = min(r[0] for r in runs)
    min_y0 = min(r[1] for r in runs)
    max_x1 = max(r[2] for r in runs)
    max_y1 = max(r[3] for r in runs)
    union_rect = (min_x0, min_y0, max_x1, max_y1)
    run_area = sum((rx1 - rx0) * (ry1 - ry0) for rx0, ry0, rx1, ry1 in runs)
    union_area = (max_x1 - min_x0) * (max_y1 - min_y0)
    if len(runs) <= 1 or run_area >= 0.65 * union_area:
        return [union_rect]
    return runs


def _build_pyramid(source, stop, budget):
    """Build Format_RGB32 half-step mipmap levels within budget (worker-safe)."""
    current = _qimage(source).convertToFormat(QImage.Format.Format_RGB32)
    images = []
    remaining = budget
    while max(current.width(), current.height()) > 800 and min(current.width(), current.height()) >= 2:
        if stop.is_set():
            return (), remaining
        w, h = (current.width() + 1) // 2, (current.height() + 1) // 2
        if w * h * 4 > remaining:
            break
        current = current.scaled(w, h, Qt.AspectRatioMode.IgnoreAspectRatio,
                                 Qt.TransformationMode.SmoothTransformation)
        if current.isNull():
            break
        if current.format() != QImage.Format.Format_RGB32:
            current = current.convertToFormat(QImage.Format.Format_RGB32)
        images.append(current)
        remaining -= current.sizeInBytes()
    return tuple(images), remaining


def build_result_levels(composite, stop, budget=24 << 20):
    """Worker-only. Build Format_RGB32 display levels for a composite snapshot."""
    images, _ = _build_pyramid(composite, stop, budget)
    return images


def build_levels(layers, stop):
    """Worker-only. Never sample a mutable brush buffer or create a QPixmap."""
    levels = {}
    remaining = 64 << 20
    for name, source in (("base", layers.base), ("result", layers.flattened), ("top", layers.top)):
        images, remaining = _build_pyramid(source, stop, remaining)
        if stop.is_set():
            return {}
        levels[name] = images
    return levels


class _PageCanvas(QWidget):
    held = None
    _dimmed = False
    _interacting = False

    def _begin_interaction(self, settle_ms: int = 120):
        self._interacting = True
        if not hasattr(self, "_hq_timer"):
            self._hq_timer = QTimer(self)
            self._hq_timer.setSingleShot(True)
            self._hq_timer.timeout.connect(self._finish_interaction)
        self._hq_timer.start(settle_ms)

    def _finish_interaction(self):
        if getattr(self, "drag", None) is not None or getattr(self, "_transition_zoom", None):
            return
        if self._interacting:
            self._interacting = False
            self.update()

    def _stop_zoom(self):
        anim = getattr(self, "_transition_zoom", None)
        if anim:
            anim.stop()
            anim.deleteLater()
            self._transition_zoom = None

    def _should_animate_zoom(self) -> bool:
        from PyQt6.QtGui import QGuiApplication

        win = self.window()
        drv = getattr(win, "anim_driver", None) if win is not None else None
        if drv is not None and getattr(getattr(drv, "anim", None), "reduce_motion", False):
            return False
        return self.isVisible() and QGuiApplication.platformName() != "offscreen"

    def _animate_zoom(self, start: float, end: float, ms: int, apply, finish) -> None:
        from PyQt6.QtCore import QEasingCurve, QVariantAnimation

        self._stop_zoom()
        if start == end or not self._should_animate_zoom():
            apply(end)
            finish()
            return
        anim = QVariantAnimation(self)
        self._transition_zoom = anim
        anim.setDuration(ms)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.setStartValue(float(start))
        anim.setEndValue(float(end))
        anim.valueChanged.connect(apply)

        def done():
            self._transition_zoom = None
            anim.deleteLater()
            finish()

        anim.finished.connect(done)
        anim.start()

    def _wheel_zoom(self, event):
        if not self.doc or getattr(self, "pen", None) is not None:
            return
        anchor = QPointF(event.position())
        point = self.transform().inverted()[0].map(anchor)
        base = self._goal_zoom if getattr(self, "_transition_zoom", None) else self.zoom
        steps = event.angleDelta().y() / 120 or event.pixelDelta().y() / 120
        self._goal_zoom = min(16., max(.25, base * 1.18 ** max(-8., min(8., steps))))
        self._begin_interaction(140)

        def apply(value):
            if self.doc:
                self._begin_interaction(140)
                self.zoom = value
                self.offset += anchor - self.transform().map(point)
                self.viewportChanged.emit(self.zoom, QPointF(self.offset))
                self.update()
        self._animate_zoom(self.zoom, self._goal_zoom, 80, apply, self._finish_interaction)
        event.accept()

    def hold_frame(self):
        if self.doc is not None:
            # Retain the buffer owner along with its borrowed QImages. The
            # interactive document is detached before the next event arrives.
            self.held = (self.doc, self.transform(), self._frame_layers())
            self._dimmed = False
            if not hasattr(self, "_dim_timer"):
                self._dim_timer = QTimer(self)
                self._dim_timer.setSingleShot(True)
                self._dim_timer.timeout.connect(self._dim_frame)
            self._dim_timer.start(100)

    def _dim_frame(self):
        if self.held:
            self._dimmed = True
            self.update()

    def _draw_layers(self, painter, transform, layers):
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, not self._interacting)
        painter.setTransform(transform)
        for image, opacity in layers:
            painter.setOpacity(opacity)
            source = QRectF(image.rect())
            h, w = (self.doc or self.held[0]).mask.shape
            painter.drawImage(QRectF(0, 0, w, h), image, source)
        painter.setOpacity(1.)

    def _draw_held(self, painter):
        if self.held:
            self._draw_layers(painter, self.held[1], self.held[2])
            if self._dimmed:
                painter.resetTransform()
                painter.fillRect(self.rect(), QColor(0, 0, 0, 42))

    def _level(self, name, original):
        scale = _image_scale(self, self.doc, self.zoom) * self.devicePixelRatioF()
        if scale > .51 or name is None:
            return original
        best = original
        for image in getattr(self.doc, "display_levels", {}).get(name, ()):
            if image.width() < original.width() * scale or image.height() < original.height() * scale:
                break
            best = image
        return best


class Canvas(_PageCanvas):
    firstPainted = pyqtSignal()
    viewportChanged = pyqtSignal(float, QPointF)
    edited = pyqtSignal()
    previewTapped = pyqtSignal()
    resultLevelsStale = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(80, 100)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.doc = self.drag = self.pen = None
        self._layer = 0
        self.radius = 16
        self.value = 255
        self.hardness = 100
        self.top_opacity = 100
        self.mask_overlay = False
        self.overlay_alpha = 0.
        self.bg_color = QColor("#222225")
        self.zoom = 1.0
        self.offset = QPointF()
        self._cursor_pos = None
        self._cursor_shape = None
        self.preview_on_space = True
        self._space_pan = self._panned = False
        self._stroke_button = None
        self._stroke_dirty: set[tuple[int, int]] = set()
        self._stroke_levels_pending: set[tuple[int, int]] = set()
        self._stroke_base_version = None
        self._overlay_img = None
        self._images = ()
        self._doc_buffer_gen = None

    @property
    def layer(self):
        return self._layer

    @layer.setter
    def layer(self, value):
        self._layer = value
        self._sync_cursor()

    def attach(self, doc):
        self._stop_zoom()
        self.doc = doc
        self._first_paint = doc is not None
        if doc:
            self.held = None
        self.pen = self.drag = self._stroke_button = None
        self._stroke_dirty.clear()
        self._stroke_levels_pending.clear()
        self._stroke_base_version = None
        self._interacting = False
        self._overlay_img = None
        self._images = tuple(map(_qimage, (doc.composite, doc.layers.base, doc.layers.top,
                                           doc.mask, doc.auto))) if doc else ()
        self._doc_buffer_gen = getattr(doc, "_buffer_gen", 0) if doc else None
        self._sync_cursor()
        self.fit()

    def _sync_doc_buffers(self):
        if self.doc is None:
            return
        gen = getattr(self.doc, "_buffer_gen", 0)
        if gen == self._doc_buffer_gen:
            return
        self._doc_buffer_gen = gen
        self._overlay_img = None
        self._images = tuple(map(_qimage, (self.doc.composite, self.doc.layers.base, self.doc.layers.top,
                                           self.doc.mask, self.doc.auto)))

    def composite_image(self):
        self._sync_doc_buffers()
        return self._images[0]

    def fit(self):
        self._stop_zoom()
        self.zoom = 1.0
        self.offset = QPointF()
        self.viewportChanged.emit(self.zoom, QPointF(self.offset))
        self.update()

    def set_viewport(self, zoom: float, offset: QPointF, *, interacting: bool = False):
        self._stop_zoom()
        self.zoom = float(zoom)
        self.offset = QPointF(offset)
        if interacting:
            self._begin_interaction(140)
        elif self._interacting:
            self._interacting = False
        self.update()

    def set_bg_color(self, color: QColor):
        self.bg_color = QColor(color)
        self.update()

    def transform(self):
        return _image_transform(self, self.doc, self.zoom, self.offset)

    def position(self, p):
        point = self.transform().inverted()[0].map(p)
        return int(point.x()), int(point.y())

    def magnify(self, p, factor, low=0.1, high=64.0):
        self._stop_zoom()
        point = self.transform().inverted()[0].map(p)
        self.zoom = min(high, max(low, self.zoom * factor))
        self.offset += p - self.transform().map(point)
        self.viewportChanged.emit(self.zoom, QPointF(self.offset))
        self.update()

    def wheelEvent(self, e):
        self._wheel_zoom(e)

    def _ensure_overlay(self):
        self._sync_doc_buffers()
        # Indexed8 reads the live mask. Only its 256-entry color table is allocated.
        if self._overlay_img is None:
            mask = self.doc.mask
            h, w = mask.shape
            self._overlay_img = QImage(mask.data, w, h, mask.strides[0], QImage.Format.Format_Indexed8)
            self._overlay_img.setColorTable(_OVERLAY_COLORS)
        return self._overlay_img

    def _active_value(self, button):
        if button == Qt.MouseButton.RightButton:
            return 255 if self.value == 0 else 0
        return self.value

    def _cursor_color(self):
        if self._stroke_button is None:
            return "#ffffff"
        val = self._active_value(self._stroke_button)
        if val == 255:
            return "#4ade80"
        if val == 0:
            return "#f87171"
        return "#ffffff"

    def _cursor_rect(self):
        if self._cursor_pos is None or not self.doc:
            return None
        r = max(1.0, self.radius * _image_scale(self, self.doc, self.zoom))
        m = int(r) + 4
        return QRect(int(self._cursor_pos.x()) - m, int(self._cursor_pos.y()) - m, 2 * m + 1, 2 * m + 1)

    def _update_cursor_region(self, old_rect):
        if old_rect is not None:
            self.update(old_rect)
        new_rect = self._cursor_rect()
        if new_rect is not None:
            self.update(new_rect)

    def _shows_brush_cursor(self) -> bool:
        return (
            self.doc is not None
            and self._cursor_pos is not None
            and self._layer in (0, 3)
            and not self._space_pan
            and self.drag is None
        )

    def _sync_cursor(self) -> None:
        if self._space_pan:
            shape = Qt.CursorShape.OpenHandCursor
        elif self._shows_brush_cursor():
            shape = Qt.CursorShape.BlankCursor
        else:
            shape = None
        if shape == self._cursor_shape:
            return
        self._cursor_shape = shape
        if shape is None:
            self.unsetCursor()
        else:
            self.setCursor(shape)

    def _draw_cursor(self, painter):
        if not self._shows_brush_cursor():
            return
        r = max(1.0, self.radius * _image_scale(self, self.doc, self.zoom))
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#000000"), 1))
        painter.drawEllipse(self._cursor_pos, r + 0.5, r + 0.5)
        painter.setPen(QPen(QColor(self._cursor_color()), 1))
        painter.drawEllipse(self._cursor_pos, max(0.5, r - 0.5), max(0.5, r - 0.5))
        painter.restore()

    def _uses_result_mipmap(self) -> bool:
        return bool(
            self.doc
            and self.layer == 0
            and _image_scale(self, self.doc, self.zoom) * self.devicePixelRatioF() <= 0.51
        )

    def _frame_layers(self):
        self._sync_doc_buffers()
        name = {0: "result", 1: "base", 2: "top"}.get(self.layer)
        if self.layer == 0 and (
            (self.doc.before and self._stroke_levels_pending)
            or getattr(self.doc, "_result_levels_version", None) != self.doc.version
        ):
            name = None
        main = self._level(name, self._images[self.layer])
        layers = [(main, 1.)]
        if self.layer == 0 and self.top_opacity < 100:
            layers = [(self._level("base", self._images[1]), 1.), (main, self.top_opacity / 100)]
        overlay = self.overlay_alpha if getattr(self, "_transition_overlay", None) else float(self.mask_overlay)
        if overlay > 0:
            layers.append((self._ensure_overlay(), overlay))
        return layers

    def _patch_result_levels(self, dirty_tiles) -> bool:
        doc = self.doc
        levels = getattr(doc, "display_levels", None) if doc else None
        result_levels = levels.get("result") if levels else None
        if not doc or not dirty_tiles or not result_levels:
            return False
        h, w = doc.mask.shape
        rects = _dirty_rects(dirty_tiles, w, h)
        if not rects:
            return True
        self._sync_doc_buffers()
        prev_img, prev_w, prev_h, cur_rects = self._images[0], w, h, rects
        for level_img in result_levels:
            lw, lh = level_img.width(), level_img.height()
            next_rects = []
            p = QPainter(level_img)
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            for ax0, ay0, ax1, ay1 in cur_rects:
                dx0 = 0 if prev_w != 2 * lw else max(0, int(math.floor(ax0 * lw / prev_w)) - 2)
                dy0 = 0 if prev_h != 2 * lh else max(0, int(math.floor(ay0 * lh / prev_h)) - 2)
                dx1 = lw if prev_w != 2 * lw else min(lw, int(math.ceil(ax1 * lw / prev_w)) + 2)
                dy1 = lh if prev_h != 2 * lh else min(lh, int(math.ceil(ay1 * lh / prev_h)) + 2)
                if dx0 >= dx1 or dy0 >= dy1:
                    continue
                px0 = max(0, int(math.floor(dx0 * prev_w / lw)))
                py0 = max(0, int(math.floor(dy0 * prev_h / lh)))
                px1 = min(prev_w, int(math.ceil(dx1 * prev_w / lw)))
                py1 = min(prev_h, int(math.ceil(dy1 * prev_h / lh)))
                src_patch = prev_img.copy(px0, py0, px1 - px0, py1 - py0)
                if src_patch.format() != QImage.Format.Format_RGB32:
                    src_patch = src_patch.convertToFormat(QImage.Format.Format_RGB32)
                patch = src_patch.scaled(
                    dx1 - dx0, dy1 - dy0,
                    Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                p.drawImage(dx0, dy0, patch)
                next_rects.append((dx0, dy0, dx1, dy1))
            p.end()
            prev_img, prev_w, prev_h, cur_rects = level_img, lw, lh, next_rects
        return True

    def _sync_result_levels(self, dirty_tiles, prev_version):
        doc = self.doc
        if not doc or not dirty_tiles:
            return
        levels = getattr(doc, "display_levels", None)
        if not levels:
            return
        result_levels = levels.get("result")
        if not result_levels or getattr(doc, "_result_levels_version", None) != prev_version:
            self.resultLevelsStale.emit(doc)
            return
        if self._patch_result_levels(dirty_tiles):
            doc._result_levels_version = doc.version

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(event.rect(), self.bg_color)
        if not self.doc:
            self._draw_held(painter)
            painter.end()
            return
        self._draw_layers(painter, self.transform(), self._frame_layers())
        self._draw_cursor(painter)
        painter.end()
        if self._first_paint:
            self._first_paint = False
            self.firstPainted.emit()

    def segment(self, p):
        end = self.position(p)
        val = self._active_value(self._stroke_button)
        dirty = self.doc.paint(self.pen, end, self.radius, val, self.hardness)
        self._sync_doc_buffers()
        if dirty:
            self._stroke_dirty.update(dirty)
            levels = getattr(self.doc, "display_levels", None)
            can_live_patch = bool(
                self._uses_result_mipmap()
                and levels
                and levels.get("result")
                and getattr(self.doc, "_result_levels_version", None) == self._stroke_base_version
            )
            if can_live_patch:
                patch_tiles = tuple(self._stroke_levels_pending | set(dirty)) if self._stroke_levels_pending else dirty
                self._stroke_levels_pending.clear()
                self._patch_result_levels(patch_tiles)
            else:
                self._stroke_levels_pending.update(dirty)
        self._update_tiles(dirty)
        self.pen = end

    def _update_tiles(self, dirty):
        if not dirty:
            return
        transform = self.transform()
        region = QRegion()
        for x, y in dirty:
            box = transform.mapRect(QRectF(x, y, TILE, TILE)).toAlignedRect()
            region |= QRegion(box.adjusted(-2, -2, 2, 2))
        self.update(region)

    def enterEvent(self, e):
        self._cursor_pos = e.position()
        self._sync_cursor()
        self._update_cursor_region(None)

    def leaveEvent(self, e):
        old_rect = self._cursor_rect()
        self._cursor_pos = None
        self._sync_cursor()
        self._update_cursor_region(old_rect)

    def event(self, event):
        if (event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Space
                and not event.modifiers() and self.doc and self.preview_on_space):
            event.accept()
            return True
        if event.type() in (QEvent.Type.WindowDeactivate, QEvent.Type.UngrabMouse, QEvent.Type.Hide):
            self._end_interaction()
        return super().event(event)

    def _finish_stroke(self, pos=None) -> None:
        if self.pen is None:
            return
        if pos is not None and self.doc is not None and self.position(pos) != self.pen:
            self.segment(pos)
        prev_ver = self._stroke_base_version
        dirty_tiles = tuple(self._stroke_dirty)
        pending = tuple(self._stroke_levels_pending)
        self.pen = None
        self._stroke_button = None
        self._stroke_dirty.clear()
        self._stroke_levels_pending.clear()
        self._stroke_base_version = None
        if self.doc is None:
            return
        self.doc.finish()
        if pending:
            self._sync_result_levels(pending, prev_ver)
            if self._uses_result_mipmap():
                self._update_tiles(pending)
        elif dirty_tiles:
            levels = getattr(self.doc, "display_levels", None)
            result_levels = levels.get("result") if levels else None
            if levels and result_levels and getattr(self.doc, "_result_levels_version", None) == prev_ver:
                self.doc._result_levels_version = self.doc.version
            elif levels:
                self.resultLevelsStale.emit(self.doc)
        self.edited.emit()

    def _end_interaction(self) -> None:
        old_rect = self._cursor_rect()
        was_dragging = self.drag is not None
        self._finish_stroke()
        self.drag = None
        self._space_pan = False
        if was_dragging:
            self._finish_interaction()
        self._sync_cursor()
        self._update_cursor_region(old_rect)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Space and not e.isAutoRepeat():
            self._space_pan = True
            self._panned = False
            self._sync_cursor()
            self._update_cursor_region(self._cursor_rect())
            e.accept()
            return
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key.Key_Space and not e.isAutoRepeat():
            if self._space_pan and not self._panned and self.preview_on_space:
                self.previewTapped.emit()
            self._space_pan = False
            self._sync_cursor()
            self._update_cursor_region(self._cursor_rect())
            e.accept()
            return
        super().keyReleaseEvent(e)

    def focusOutEvent(self, e):
        self._end_interaction()
        super().focusOutEvent(e)

    def mousePressEvent(self, e):
        self._stop_zoom()
        if not self.doc:
            return
        if self.pen is not None:
            self._finish_stroke()
        self._cursor_pos = e.position()
        btn = e.button()
        can_draw = self.layer in (0, 3) and not self._space_pan
        if btn == Qt.MouseButton.MiddleButton or (btn == Qt.MouseButton.LeftButton and self._space_pan) or (
            btn == Qt.MouseButton.RightButton and not can_draw
        ):
            self._panned = True
            self.drag = e.position()
            self._begin_interaction(120)
            self._sync_cursor()
            self._update_cursor_region(self._cursor_rect())
            return
        if btn in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton) and can_draw:
            self._stroke_button = btn
            self._stroke_dirty.clear()
            self._stroke_levels_pending.clear()
            self._stroke_base_version = self.doc.version
            self.pen = self.position(e.position())
            self.segment(e.position())

    def mouseMoveEvent(self, e):
        old_rect = self._cursor_rect()
        self._cursor_pos = e.position()
        if self.drag is not None:
            if not (e.buttons() & _PAN_BUTTONS):
                self.drag = None
                self._finish_interaction()
                self._sync_cursor()
                self._update_cursor_region(old_rect)
                return
            self._sync_cursor()
            self._begin_interaction(120)
            self.offset += e.position() - self.drag
            self.drag = e.position()
            self.viewportChanged.emit(self.zoom, QPointF(self.offset))
            self.update()
            return
        if self.pen is not None:
            if self._stroke_button is not None and not (e.buttons() & self._stroke_button):
                self._finish_stroke()
                self._sync_cursor()
                self._update_cursor_region(old_rect)
                return
            if self.position(e.position()) != self.pen:
                self.segment(e.position())
        self._sync_cursor()
        self._update_cursor_region(old_rect)

    def mouseReleaseEvent(self, e):
        old_rect = self._cursor_rect()
        was_dragging = self.drag is not None
        if self.pen is not None and (
            self._stroke_button is None
            or e.button() == self._stroke_button
            or not (e.buttons() & self._stroke_button)
        ):
            self._finish_stroke(e.position())
        if was_dragging and not (e.buttons() & _PAN_BUTTONS):
            self.drag = None
            self._finish_interaction()
        self._sync_cursor()
        self._update_cursor_region(old_rect)

    def clear_mask(self):
        if self.doc is None or self.pen is not None:
            return
        previous = self.doc.version
        dirty = self.doc.clear_mask()
        self._sync_doc_buffers()
        if dirty:
            self._sync_result_levels(dirty, previous)
            self.update()
            self.edited.emit()

    def history(self, redo=False):
        if self.doc:
            prev_ver = self.doc.version
            dirty = self.doc.change(redo)
            self._sync_doc_buffers()
            if dirty:
                self._sync_result_levels(dirty, prev_ver)
                self._update_tiles(dirty)
                self.edited.emit()


class ReferenceCanvas(_PageCanvas):
    viewportChanged = pyqtSignal(float, QPointF)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(80, 100)
        self.doc = None
        self.mode = "base"
        self._images = {}
        self.zoom = 1.0
        self.offset = QPointF()
        self.drag = None
        self.bg_color = QColor("#222225")

    def attach(self, doc):
        self._stop_zoom()
        self.doc = doc
        if doc:
            self.held = None
        self._images = dict(base=_qimage(doc.layers.base), top=_qimage(doc.layers.top)) if doc else {}
        self.drag = None
        self._interacting = False
        self.zoom = 1.0
        self.offset = QPointF()
        self.update()

    def toggle_mode(self) -> str:
        self.mode = "top" if self.mode == "base" else "base"
        self.update()
        return self.mode

    def set_viewport(self, zoom: float, offset: QPointF, *, interacting: bool = False):
        self._stop_zoom()
        self.zoom = float(zoom)
        self.offset = QPointF(offset)
        if interacting:
            self._begin_interaction(140)
        elif self._interacting:
            self._interacting = False
        self.update()

    def set_bg_color(self, color: QColor):
        self.bg_color = QColor(color)
        self.update()

    def transform(self):
        return _image_transform(self, self.doc, self.zoom, self.offset)

    def wheelEvent(self, e):
        self._wheel_zoom(e)

    def _end_drag(self) -> None:
        if self.drag is not None:
            self.drag = None
            self._finish_interaction()

    def event(self, event):
        if event.type() in (QEvent.Type.WindowDeactivate, QEvent.Type.UngrabMouse, QEvent.Type.Hide):
            self._end_drag()
        return super().event(event)

    def focusOutEvent(self, e):
        self._end_drag()
        super().focusOutEvent(e)

    def mousePressEvent(self, e):
        self._stop_zoom()
        if self.doc and e.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self.drag = e.position()
            self._begin_interaction(120)

    def mouseMoveEvent(self, e):
        if self.drag is None:
            return
        if not (e.buttons() & _REF_PAN_BUTTONS):
            self._end_drag()
            return
        self._begin_interaction(120)
        self.offset += e.position() - self.drag
        self.drag = e.position()
        self.viewportChanged.emit(self.zoom, QPointF(self.offset))
        self.update()

    def mouseReleaseEvent(self, e):
        if self.drag is not None and (
            e.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton)
            or not (e.buttons() & _REF_PAN_BUTTONS)
        ):
            self._end_drag()

    def _frame_layers(self):
        return [(self._level(self.mode, self._images[self.mode]), 1.)]

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(event.rect(), self.bg_color)
        if self.doc:
            self._draw_layers(painter, self.transform(), self._frame_layers())
        else:
            self._draw_held(painter)
        painter.end()
