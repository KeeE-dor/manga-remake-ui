"""Editing controls and dual/single canvas workbench."""
from __future__ import annotations

from concurrent.futures import wait
from pathlib import Path
from time import monotonic

from PyQt6.QtCore import QPoint, QPointF, QRectF, QTimer, Qt, QSize
from PyQt6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QListView,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget, QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..domain.types import PageRef
from ..editor import Document
from ..editor.canvas import Canvas, ReferenceCanvas
from ..editor.saves import Saves
from ..storage.files import REGION, digest, log, open_project
from .controls import is_mouse_shortcut, read
from .delegates import EditorQueueDelegate
from .model import _PREVIEW_TASKS
from .status_bar import _ElidedLabel
from .table import ROLE_ROW_INDEX, EditorQueueModel
from .theme import Palette, get_palette
from .widgets import AnimatedMenu, BrushSlider, StatusPill
from .transport import LoadingSpinner, tool_svg
from .motion import ButtonFeedback, ScrollFade, tween

_LAYER_SPECS = (
    ("成图", "Result"),
    ("底图", "Base"),
    ("顶图", "Top"),
)


class _SaveIndicator(QLabel):
    """A quiet text label with a six-pixel status dot."""

    def __init__(self, palette, parent):
        super().__init__(parent)
        self.setContentsMargins(12, 0, 0, 0)
        self._state = None
        self._opacity = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self._opacity)
        self._expiry = QTimer(self)
        self._expiry.setSingleShot(True)
        self._expiry.timeout.connect(self._fade_out)
        self.apply_palette(palette)
        self.hide()

    def apply_palette(self, palette):
        self._colors = dict(dirty=palette.heat_mid_text, saving="#559bef",
                            saved=palette.heat_high_text, failed=palette.heat_low_text)
        self.setStyleSheet(f"color:{palette.text_muted}; font-size:12px; background:transparent; "
                           "border:none; padding:0;")
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._state:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(self._colors[self._state]))
            painter.drawEllipse(QRectF(0, (self.height() - 6) / 2, 6, 6))
            painter.end()

    def display(self, state, text):
        self.setText(text)
        if self._state == state:
            return
        self._expiry.stop()
        self._state = state
        self.setVisible(bool(state))
        if state:
            self._opacity.setOpacity(0)
            tween(self, "save", 0, 1, 140, self._opacity.setOpacity)
        if state == "saved":
            self._expiry.start(2000)

    def _fade_out(self):
        tween(self, "save", 1, 0, 180, self._opacity.setOpacity, self.hide)


def read_document(path):
    meta, layers = open_project(path)
    raw = Path(meta["raw_path"])
    if not raw.is_absolute():
        raw = (path.parent / raw).resolve()
    region = next(k for k, v in REGION.items() if v == meta.get("raw_region", "full"))
    page = PageRef("raw", raw.name, raw.stem, meta.get("raw_sha256") or digest(raw), region, raw)
    return Document(layers, page, meta=meta)


def _set_active_prop(btn: QPushButton, active: bool) -> None:
    state = "true" if active else "false"
    if btn.property("active") == state:
        return
    btn.setProperty("active", state)
    btn.style().unpolish(btn)
    btn.style().polish(btn)


def _brush_ink_icon(is_black: bool, pal: Palette) -> QIcon:
    """Photoshop-style stacked foreground/background swatches for white/black mask ink."""
    pix = QPixmap(40, 40)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    white_fill = QColor("#ffffff")
    white_edge = QColor("#52525b" if pal.dark else "#9ca3af")
    black_fill = QColor("#0d0d10")
    black_edge = QColor("#e4e4e7" if pal.dark else "#18181b")

    back_fill, back_edge = (white_fill, white_edge) if is_black else (black_fill, QColor("#71717a"))
    front_fill, front_edge = (black_fill, black_edge) if is_black else (white_fill, white_edge)

    painter.setPen(QPen(back_edge, 2.2))
    painter.setBrush(back_fill)
    painter.drawRoundedRect(QRectF(16.0, 16.0, 20.0, 20.0), 4.5, 4.5)

    painter.setPen(QPen(front_edge, 2.4))
    painter.setBrush(front_fill)
    painter.drawRoundedRect(QRectF(4.0, 4.0, 21.0, 21.0), 4.8, 4.8)
    painter.end()
    return QIcon(pix)


def _make_vsep(parent: QWidget | None = None) -> QFrame:
    sep = QFrame(parent)
    sep.setObjectName("edSep")
    sep.setFixedSize(1, 16)
    return sep


class _SliderPopover(QFrame):
    """Frameless rounded popover hosting brush or opacity sliders."""

    def __init__(self, parent: QWidget, sliders: tuple[BrushSlider, ...], on_close):
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._on_close = on_close
        self.closed_at = 0.0
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.card = QFrame(self)
        self.card.setObjectName("sliderPopoverCard")
        outer.addWidget(self.card)
        box = QVBoxLayout(self.card)
        box.setContentsMargins(12, 10, 12, 10)
        box.setSpacing(10)
        for slider in sliders:
            slider.setParent(self.card)
            slider.setMinimumWidth(240)
            slider.setMaximumWidth(280)
            box.addWidget(slider)

    def apply_palette(self, palette: Palette) -> None:
        self.card.setStyleSheet(
            f"QFrame#sliderPopoverCard {{ background-color: {palette.bg_panel}; "
            f"border: 1px solid {palette.border}; border-radius: 10px; }}"
        )

    def hideEvent(self, event) -> None:  # noqa: N802
        self.closed_at = monotonic()
        if self._on_close:
            self._on_close()
        super().hideEvent(event)


class _ChevronToggleButton(QPushButton):
    """Rotating collapse/expand chevron that stays visually synced with drawer tween."""

    def __init__(self, palette: Palette, tooltip: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._palette = palette
        self._angle = 0.0
        self._svg = tool_svg("collapse", palette)
        self.setFixedSize(28, 32)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolTip(tooltip)
        self.setAccessibleName(tooltip)

    def set_angle(self, degrees: float) -> None:
        if abs(self._angle - degrees) < 0.1:
            return
        self._angle = float(degrees)
        self.update()

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self._svg = tool_svg("collapse", palette)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(self.width() / 2.0, self.height() / 2.0)
        painter.rotate(self._angle)
        self._svg.render(painter, QRectF(-8.5, -8.5, 17.0, 17.0))


class _PageList(QListView):
    def scrollContentsBy(self, dx, dy):
        from .motion import scroll_regions
        scroll_regions(self, dx, dy)
        super().scrollContentsBy(dx, dy)


class EditorToolbar(QFrame):
    """Responsive editor toolbar keeping queue width synced with window width."""

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.reflow()

    def reflow(self):
        if not hasattr(self, "queue_pane"):
            return
        self.queue_width = 168 if self.width() < 780 else 208
        if not self.queue_pane.property("compact") and not self.queue_pane.property("moving"):
            self.queue_pane.setFixedWidth(self.queue_width)


class Editor:
    def _tr(self, cn: str, en: str) -> str:
        trx = getattr(self, "trx", None)
        return trx(cn, en) if callable(trx) else cn

    def _ed_palette(self) -> Palette:
        pal = getattr(self, "palette", None)
        if isinstance(pal, Palette):
            return pal
        ui = getattr(getattr(self, "prefs", None), "ui", {}) or {}
        return get_palette(ui.get("theme", "dark"), ui.get("color"))

    def editor(self):
        pal = self._ed_palette()
        self._ed_pal = pal
        self._ed_dual_mode = True
        self._queue_compact = False
        self._queue_progress = 0.0
        self._ed_icons = {}
        self._ed_shortcuts: dict[str, QShortcut] = {}
        self.saves = Saves()

        self.editor_page = QWidget()
        outer = QVBoxLayout(self.editor_page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.editor_card = QFrame(self.editor_page)
        self.editor_card.setObjectName("card")
        outer.addWidget(self.editor_card, 1)

        card_box = QVBoxLayout(self.editor_card)
        card_box.setContentsMargins(0, 0, 0, 0)
        card_box.setSpacing(0)
        card_box.addWidget(self._build_ed_toolbar(pal))
        card_box.addLayout(self._build_ed_body(pal), 1)

        self._raw_canvas_attach = self.canvas.attach
        self.canvas.attach = self.attach_editor_doc
        self.stack.addWidget(self.editor_page)
        self._ed_feedback = []
        for btn in self.ed_toolbar.findChildren(QPushButton):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            if btn.parentWidget() is self.ed_toolbar or btn in self.ed_toolbar.brush_buttons:
                btn.setFixedHeight(32)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                self._ed_feedback.append(ButtonFeedback(btn))
        for btn in (self.ed_queue_order_btn, self.ed_filter_btn, self.ed_collapse_btn):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for slider in self.ed_toolbar.sliders:
            slider._readout.editingFinished.connect(self._return_canvas_focus)
        self.apply_editor_palette(pal)
        self.sync_editor_chrome()

    def _build_ed_toolbar(self, pal: Palette) -> QFrame:
        self.ed_toolbar = EditorToolbar(self.editor_card)
        self.ed_toolbar.setObjectName("editorToolbar")
        self.ed_toolbar.setFixedHeight(48)
        box = QHBoxLayout(self.ed_toolbar)
        box.setContentsMargins(12, 7, 12, 8)
        box.setSpacing(10)
        left = self._build_ed_tools(pal)
        left.addSpacing(6)
        left.addLayout(self._build_ed_caption(pal), 1)
        box.addLayout(left, 1)
        box.addLayout(self._build_ed_view_controls())
        box.addLayout(self._build_ed_actions(), 1)
        return self.ed_toolbar

    def _build_ed_caption(self, pal: Palette) -> QHBoxLayout:
        tr = self._tr
        self.title = _ElidedLabel()
        self.title.setObjectName("editorFilename")
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        self.ed_page_count = QLabel()
        self.ed_page_count.setFixedHeight(22)
        self.ed_page_count.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.ed_page_count.setStyleSheet(
            "background-color: #29292c; color: #b4b4ba; font-size: 12px; "
            "border: none; border-radius: 11px; padding: 0 9px;"
        )
        self.ed_page_count.hide()
        self.ed_save_state = _SaveIndicator(pal, self.ed_toolbar)
        self.ed_failed_pill = _SaveIndicator(pal, self.ed_toolbar)
        self.ed_readonly_pill = StatusPill(tr("只读 MRP", "Read-only MRP"), "neutral", pal, self.ed_toolbar)
        for pill in (self.ed_save_state, self.ed_failed_pill, self.ed_readonly_pill):
            pill.hide()
        caption = QHBoxLayout()
        caption.setSpacing(10)
        caption.addWidget(self.title)
        caption.addWidget(self.ed_page_count)
        caption.addStretch(1)
        return caption

    def _icon_button(self, glyph, label, width=32):
        button = QPushButton()
        button.setFixedSize(width, 32)
        button.setIconSize(QSize(18, 18))
        button.setToolTip(label)
        button.setAccessibleName(label)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setStyleSheet("QPushButton {padding: 0;}")
        self._ed_icons[button] = glyph
        return button

    def _icon(self, button, glyph):
        self._ed_icons[button] = glyph
        pixmap = QPixmap(40, 40)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        color = self._ed_pal.accent_text if button.property("variant") == "primary" else None
        tool_svg(glyph, self._ed_pal, color=color).render(painter)
        painter.end()
        button.setIcon(QIcon(pixmap))

    def _build_ed_actions(self) -> QHBoxLayout:
        tr = self._tr
        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(6)
        self.ed_remake_btn = self._icon_button("refresh-ccw", tr("重嵌当前页", "Remake page"), 32)
        self.ed_remake_btn.setProperty("variant", "icon")
        self.ed_remake_btn.clicked.connect(lambda: self.preview())
        self.ed_dual_btn = self._icon_button("columns", tr("切换单双图", "Toggle split view"), 32)
        self.ed_dual_btn.setProperty("variant", "icon")
        self.ed_dual_btn.clicked.connect(self._toggle_dual_mode)
        self.ed_clear_mask_btn = self._icon_button("eraser", tr("清除蒙版", "Clear mask"))
        self.ed_clear_mask_btn.setProperty("variant", "clearMask")
        self.ed_clear_mask_btn.setToolTip(tr("清除当前页所有蒙版（可 Ctrl+Z 撤销）", "Clear all mask on this page (Ctrl+Z to undo)"))
        self.ed_clear_mask_btn.setEnabled(False)
        self.ed_clear_mask_btn.clicked.connect(lambda: self.canvas.clear_mask())
        self.ed_save_btn = self._icon_button("save", tr("保存", "Save"), 32)
        self.ed_save_btn.setProperty("variant", "primary")
        self.ed_save_btn.clicked.connect(lambda: self.export())
        actions.addStretch(1)
        for pill in (self.ed_save_state, self.ed_failed_pill, self.ed_readonly_pill):
            actions.addWidget(pill)
        actions.addWidget(self.ed_remake_btn)
        actions.addWidget(self.ed_dual_btn)
        actions.addWidget(self.ed_zoom_reset_btn)
        actions.addWidget(_make_vsep(self.ed_toolbar))
        actions.addWidget(self.ed_clear_mask_btn)
        actions.addWidget(self.ed_save_btn)
        return actions

    def _build_ed_tools(self, pal: Palette) -> QHBoxLayout:
        tr = self._tr
        tools = QHBoxLayout()
        tools.setContentsMargins(0, 0, 0, 0)
        tools.setSpacing(4)

        self.ed_brush_btn = QPushButton()
        self.ed_brush_btn.setFixedSize(32, 32)
        self.ed_brush_btn.setIconSize(QSize(18, 18))
        self.ed_brush_btn.setProperty("variant", "icon")
        self.ed_brush_btn.setStyleSheet("QPushButton {padding: 0;}")
        self.ed_brush_btn.clicked.connect(self._toggle_brush_ink)

        self.ed_size_slider = BrushSlider(tr("大小", "Size"), 4, 120, 24, step=2, unit="px", palette=pal, show_steppers=False)
        self.ed_size_slider.valueChanged.connect(self._on_size_changed)
        self.ed_hardness_slider = BrushSlider(tr("硬度", "Hard"), 0, 100, 100, step=10, unit="%", palette=pal, show_steppers=False)
        self.ed_hardness_slider.valueChanged.connect(self._on_hardness_changed)
        self.ed_opacity_slider = BrushSlider(tr("不透明度", "Opacity"), 0, 100, 100, step=10, unit="%", palette=pal, show_steppers=False)
        self.ed_opacity_slider.valueChanged.connect(self._on_opacity_changed)

        self.ed_brush_tune_btn = self._icon_button("brush", tr("画笔粗细与硬度", "Brush size & hardness"), 32)
        self.ed_brush_tune_btn.setProperty("variant", "icon")
        self.ed_opacity_btn = self._icon_button("opacity", tr("顶图不透明度", "Top layer opacity"), 32)
        self.ed_opacity_btn.setProperty("variant", "icon")

        self._brush_popover = _SliderPopover(
            self.editor_page,
            (self.ed_size_slider, self.ed_hardness_slider),
            lambda: self._on_popover_closed(self.ed_brush_tune_btn, "brush"),
        )
        self._opacity_popover = _SliderPopover(
            self.editor_page,
            (self.ed_opacity_slider,),
            lambda: self._on_popover_closed(self.ed_opacity_btn, "opacity"),
        )
        self.ed_brush_tune_btn.clicked.connect(
            lambda: self._toggle_slider_popover(self._brush_popover, self.ed_brush_tune_btn, "brush")
        )
        self.ed_opacity_btn.clicked.connect(
            lambda: self._toggle_slider_popover(self._opacity_popover, self.ed_opacity_btn, "opacity")
        )

        bar = self.ed_toolbar
        bar.tools = tools
        bar.sliders = self.ed_size_slider, self.ed_hardness_slider, self.ed_opacity_slider
        bar.brush_buttons = (self.ed_brush_btn, self.ed_brush_tune_btn, self.ed_opacity_btn)

        self.ed_ref_toggle_btn = self._icon_button(
            "arrow-left-right", tr("切换底图 / 顶图（当前：底图）", "Switch base / top (Base)")
        )
        self.ed_ref_toggle_btn.setProperty("variant", "icon")
        self.ed_ref_toggle_btn.clicked.connect(self._toggle_ref_mode)
        tools.addWidget(self.ed_ref_toggle_btn)
        tools.addWidget(self.ed_brush_btn)
        tools.addSpacing(2)
        tools.addWidget(_make_vsep(self.ed_toolbar))
        tools.addSpacing(2)
        tools.addWidget(self.ed_brush_tune_btn)
        tools.addWidget(self.ed_opacity_btn)
        return tools

    def _build_ed_view_controls(self) -> QHBoxLayout:
        tr = self._tr
        view = QHBoxLayout()
        view.setContentsMargins(0, 0, 0, 0)
        view.setSpacing(1)
        self.ed_mask_btn = QPushButton(tr("蒙版", "Mask"))
        self.ed_mask_btn.clicked.connect(self._toggle_mask_overlay)
        self.ed_layer_btn = QPushButton(tr("成图", "Result"))
        self.ed_layer_btn.clicked.connect(self._show_layer_menu)
        self.ed_zoom_reset_btn = self._icon_button("fit-screen", tr("适应窗口", "Fit to window"))
        self.ed_zoom_reset_btn.setProperty("variant", "icon")
        self.ed_zoom_reset_btn.clicked.connect(lambda: self.canvas.fit())
        self.ed_mask_btn.setProperty("edge", "left")
        self.ed_layer_btn.setProperty("edge", "right")
        view.addWidget(self.ed_mask_btn)
        view.addWidget(self.ed_layer_btn)
        return view

    def _build_ed_body(self, pal: Palette) -> QHBoxLayout:
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.ed_canvas_stack = QStackedWidget(self.editor_card)
        self.ed_canvas_stack.addWidget(self._build_ed_empty_page())
        self.ed_canvas_stack.addWidget(self._build_ed_well())
        body.addWidget(self.ed_canvas_stack, 1)
        body.addWidget(self._build_ed_queue(pal))
        return body

    def _build_ed_empty_page(self) -> QWidget:
        tr = self._tr
        page = QWidget()
        box = QVBoxLayout(page)
        box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.setSpacing(10)
        self.ed_loading_spinner = LoadingSpinner(self._ed_pal, parent=page)
        self.ed_loading_spinner.hide()
        box.addWidget(self.ed_loading_spinner, 0, Qt.AlignmentFlag.AlignHCenter)
        self.ed_empty_label = QLabel(tr("选择配对页预览，或打开工程", "Preview a pair or open a project"))
        self.ed_empty_label.setObjectName("muted")
        self.ed_empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.addWidget(self.ed_empty_label)
        return page

    def _build_ed_well(self) -> QFrame:
        self.ed_well = QFrame()
        self.ed_well.setObjectName("editorWell")
        well_box = QHBoxLayout(self.ed_well)
        well_box.setContentsMargins(8, 8, 8, 8)
        self.ed_splitter = QSplitter(Qt.Orientation.Horizontal, self.ed_well)
        self.ed_splitter.setChildrenCollapsible(False)
        self.ed_splitter.setHandleWidth(16)
        well_box.addWidget(self.ed_splitter)

        self.ed_ref_pane = QWidget(self.ed_well)
        ref_box = QHBoxLayout(self.ed_ref_pane)
        ref_box.setContentsMargins(0, 0, 0, 0)
        self.ref_canvas = ReferenceCanvas(self.ed_ref_pane)
        ref_box.addWidget(self.ref_canvas, 1)

        self.ed_main_pane = QWidget(self.ed_well)
        main_box = QHBoxLayout(self.ed_main_pane)
        main_box.setContentsMargins(0, 0, 0, 0)
        main_box.setSpacing(0)
        self.canvas = Canvas(self.ed_main_pane)
        self.canvas.radius = 24
        self.canvas.firstPainted.connect(self._editor_first_paint)
        main_box.addWidget(self.canvas, 1)

        self.canvas.viewportChanged.connect(lambda z, off: self._sync_viewport(self.ref_canvas, z, off))
        self.ref_canvas.viewportChanged.connect(lambda z, off: self._sync_viewport(self.canvas, z, off))
        self.canvas.edited.connect(self._update_edit_state)
        self.canvas.previewTapped.connect(self.toggle_preview_layer)
        self.canvas.resultLevelsStale.connect(self._rebuild_result_levels)
        self.ed_splitter.addWidget(self.ed_ref_pane)
        self.ed_splitter.addWidget(self.ed_main_pane)
        self.ed_splitter.setSizes([500, 500])
        self.ed_splitter.splitterMoved.connect(self._split_changed)
        return self.ed_well

    def _build_ed_queue(self, pal: Palette) -> QFrame:
        tr = self._tr
        self.ed_queue_pane = QFrame(self.editor_card)
        self.ed_queue_pane.setObjectName("editorQueuePane")
        self.ed_queue_pane.setFixedWidth(208)
        self.ed_toolbar.queue_pane = self.ed_queue_pane
        box = QVBoxLayout(self.ed_queue_pane)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)

        self.ed_queue_header = QFrame(self.ed_queue_pane)
        self.ed_queue_header.setObjectName("editorQueueHeader")
        head = self._queue_head_layout = QHBoxLayout(self.ed_queue_header)
        head.setContentsMargins(6, 5, 6, 5)
        head.setSpacing(2)
        self._queue_extras = QWidget(self.ed_queue_header)
        self._queue_extras.setMinimumWidth(0)
        self._queue_extras.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._queue_extras_fx = QGraphicsOpacityEffect(self._queue_extras)
        self._queue_extras_fx.setOpacity(1.0)
        self._queue_extras.setGraphicsEffect(self._queue_extras_fx)
        extras_box = QHBoxLayout(self._queue_extras)
        extras_box.setContentsMargins(0, 0, 0, 0)
        extras_box.setSpacing(2)
        self.ed_queue_title = _ElidedLabel(self._queue_extras)
        self.ed_queue_title.setObjectName("sectionTitle")
        self.ed_queue_order_btn = self._icon_button("sort-up", tr("正序 ↑", "Ascending"), 28)
        self.ed_queue_order_btn.clicked.connect(self._toggle_queue_order)
        self.ed_filter_btn = self._icon_button("filter", tr("筛选页面", "Filter pages"), 28)
        self.ed_filter_btn.clicked.connect(self._queue_filter_menu)
        extras_box.addWidget(self.ed_queue_title, 1)
        extras_box.addWidget(self.ed_filter_btn)
        extras_box.addWidget(self.ed_queue_order_btn)
        self.ed_collapse_btn = _ChevronToggleButton(pal, tr("折叠页面列表", "Collapse pages"), self.ed_queue_header)
        self.ed_collapse_btn.clicked.connect(self._toggle_queue)
        head.addWidget(self._queue_extras, 1)
        head.addWidget(self.ed_collapse_btn)

        self.editor_queue_view = _PageList(self.ed_queue_pane)
        self.editor_queue_model = EditorQueueModel(self)
        self.editor_queue_delegate = EditorQueueDelegate(pal, self.editor_queue_view)
        self.editor_queue_view.setModel(self.editor_queue_model)
        self.editor_queue_view.setItemDelegate(self.editor_queue_delegate)
        self.editor_queue_view.setUniformItemSizes(True)
        self.editor_queue_view.setMouseTracking(True)
        self.editor_queue_view.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self._ed_scroll_fade = ScrollFade(self.editor_queue_view)
        self.editor_queue_model.modelReset.connect(self._sync_queue_header)
        self.editor_queue_view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.editor_queue_view.clicked.connect(self._on_queue_clicked)

        box.addWidget(self.ed_queue_header)
        box.addWidget(self.editor_queue_view, 1)
        return self.ed_queue_pane

    def _bind_ed_shortcuts(self) -> None:
        bindings = {
            "Space": self.toggle_preview_layer,
            "undo": lambda: self.canvas.history(False),
            "redo": lambda: self.canvas.history(True),
            "save_as": self.save_as,
            "swap_ink": self._toggle_brush_ink,
            "smaller": lambda: self._nudge_brush_radius(-4),
            "larger": lambda: self._nudge_brush_radius(4),
            "overlay": self._toggle_mask_overlay,
            "fit": self.canvas.fit,
            "Left": lambda: self.step(-1),
            "Up": lambda: self.step(-1),
            "Right": lambda: self.step(1),
            "Down": lambda: self.step(1),
            "Esc": lambda: self.stack.setCurrentIndex(0),
        }
        self._ed_shortcut_actions = dict(bindings)
        for name, fn in bindings.items():
            edit = self.controls.desktop.get(name)
            spec = read(edit) if edit else name
            seq = QKeySequence() if is_mouse_shortcut(spec) else QKeySequence(spec)
            sc = QShortcut(seq, self.editor_page)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(lambda f=fn: f() if self.stack.currentIndex() == 1 else None)
            self._ed_shortcuts[name] = sc
        self.stack.currentChanged.connect(self._sync_ed_shortcuts)
        self._sync_ed_shortcuts(self.stack.currentIndex())

    def _sync_ed_shortcuts(self, stack_idx: int) -> None:
        active = stack_idx == 1
        for sc in self._ed_shortcuts.values():
            sc.setEnabled(active)

    def _sync_editor_metrics(self):
        if self.stack.currentIndex() != 1:
            return
        doc = self.canvas.doc
        if not doc:
            self.status_bar.editor_metrics()
            return
        h, w = doc.mask.shape
        self.status_bar.editor_metrics(f"{w} × {h}    ·    {round(self.canvas.zoom*100)}%")

    def _split_changed(self, *drag):
        if drag:
            left, right = self.ed_splitter.sizes()
            if left and right:
                self._split_fraction = left / (left + right)
        if self.canvas.doc:
            self._sync_viewport(self.ref_canvas, self.canvas.zoom, self.canvas.offset)

    def _schedule_editor_metrics(self) -> None:
        timer = getattr(self, "_ed_metrics_timer", None)
        if timer is None:
            timer = self._ed_metrics_timer = QTimer(self.editor_page)
            timer.setSingleShot(True)
            timer.timeout.connect(self._sync_editor_metrics)
        timer.start(90)

    def _sync_viewport(self, peer, zoom: float, offset: QPointF) -> None:
        source = self.canvas if peer is self.ref_canvas else self.ref_canvas
        if (source.doc and source.doc is peer.doc and self._ed_dual_mode
                and abs(getattr(self, "_split_fraction", .5) - .5) > .001):
            h, w = source.doc.mask.shape
            scale = min(source.width() / w, source.height() / h)
            if scale:
                offset = offset * (min(peer.width() / w, peer.height() / h) / scale)
        peer.set_viewport(zoom, offset, interacting=bool(getattr(source, "_interacting", False)))
        pct = round(zoom * 100)
        if pct != getattr(self, "_ed_last_zoom_pct", None):
            self._ed_last_zoom_pct = pct
            self._schedule_editor_metrics()

    def _return_canvas_focus(self) -> None:
        if self.stack.currentIndex() == 1 and self.canvas.doc is not None:
            self.canvas.setFocus()

    def _on_size_changed(self, value: int) -> None:
        old_rect = self.canvas._cursor_rect()
        self.canvas.radius = value
        self.canvas._update_cursor_region(old_rect)
        self._sync_brush_tooltips()

    def _on_hardness_changed(self, value: int) -> None:
        self.canvas.hardness = value
        self._sync_brush_tooltips()

    def _on_opacity_changed(self, value: int) -> None:
        self.canvas.top_opacity = value
        self.canvas.update()
        self._sync_brush_tooltips()

    def _sync_brush_tooltips(self) -> None:
        tr = self._tr
        size = self.ed_size_slider.value()
        hard = self.ed_hardness_slider.value()
        opacity = self.ed_opacity_slider.value()
        self.ed_brush_tune_btn.setToolTip(
            tr(f"画笔设置 · 大小 {size}px / 硬度 {hard}%", f"Brush · Size {size}px / Hardness {hard}%")
        )
        self.ed_opacity_btn.setToolTip(
            tr(f"顶图不透明度 · {opacity}%", f"Top opacity · {opacity}%")
        )

    def _on_popover_closed(self, btn: QPushButton, glyph: str) -> None:
        _set_active_prop(btn, False)
        self._icon(btn, glyph)
        self._return_canvas_focus()

    def _toggle_slider_popover(self, popover: _SliderPopover, anchor: QPushButton, glyph: str) -> None:
        if popover.isVisible():
            popover.hide()
            return
        if monotonic() - popover.closed_at < 0.22:
            return
        popover.adjustSize()
        size = popover.sizeHint()
        corner = anchor.mapToGlobal(anchor.rect().bottomLeft())
        x, y = corner.x(), corner.y() + 4
        win = anchor.window()
        if win is not None:
            left = win.mapToGlobal(QPoint(0, 0)).x() + 4
            right = left + win.width() - 8
            if size.width() <= right - left:
                x = max(left, min(x, right - size.width()))
        _set_active_prop(anchor, True)
        self._icon(anchor, glyph)
        popover.move(x, y)
        popover.show()

    def _toggle_dual_mode(self) -> None:
        self._ed_dual_mode = not self._ed_dual_mode
        log("info", "editor_layout_changed", dual=self._ed_dual_mode)
        split = self.ed_splitter
        left, right = split.sizes()
        if not self._ed_dual_mode and left and right:
            self._split_fraction = left / (left + right) if abs(left - right) > 1 else .5
        self.ed_ref_pane.setVisible(self._ed_dual_mode)
        self.ed_ref_toggle_btn.setVisible(self._ed_dual_mode)
        width = max(1, split.width() - split.handleWidth())
        if self._ed_dual_mode:
            goal = round(width * getattr(self, "_split_fraction", .5))
            split.setSizes([goal, width - goal])
            self.ed_ref_pane.layout().activate()
            self.ed_main_pane.layout().activate()
        else:
            split.setSizes([0, width])
        self._split_changed()
        self._sync_ed_controls()

    def _toggle_ref_mode(self) -> None:
        mode = self.ref_canvas.toggle_mode()
        tip = (
            self._tr("切换底图 / 顶图（当前：底图）", "Switch base / top (Base)")
            if mode == "base"
            else self._tr("切换底图 / 顶图（当前：顶图）", "Switch base / top (Top)")
        )
        self.ed_ref_toggle_btn.setToolTip(tip)
        self.ed_ref_toggle_btn.setAccessibleName(tip)

    def _toggle_mask_overlay(self) -> None:
        self.canvas.mask_overlay = not self.canvas.mask_overlay
        def fade(value):
            self.canvas.overlay_alpha = value
            self.canvas.update()
        tween(self.canvas, "overlay", self.canvas.overlay_alpha, float(self.canvas.mask_overlay), 100, fade)
        log("info", "editor_overlay_changed", enabled=self.canvas.mask_overlay)
        self.canvas.update()
        self._sync_ed_controls()

    def _toggle_brush_ink(self) -> None:
        self._set_brush_value(0 if self.canvas.value == 255 else 255)

    def _set_brush_value(self, value: int) -> None:
        self.canvas.value = value
        self._sync_ed_controls()

    def _nudge_brush_radius(self, delta: int) -> None:
        self.ed_size_slider.setValue(self.ed_size_slider.value() + delta)

    def _toggle_queue(self):
        compact = self._queue_compact = not self._queue_compact
        pane = self.ed_queue_pane
        pane.setProperty("compact", compact)
        pane.setProperty("moving", True)
        hint = self._tr("展开页面列表", "Expand pages") if compact else self._tr("折叠页面列表", "Collapse pages")
        self.ed_collapse_btn.setToolTip(hint)
        self.ed_collapse_btn.setAccessibleName(hint)
        expanded_w = getattr(self.ed_toolbar, "queue_width", 208)
        collapsed_w = 78
        center_right_margin = (collapsed_w - self.ed_collapse_btn.width()) / 2.0

        def apply_frame(p: float) -> None:
            self._queue_progress = p
            pane.setFixedWidth(round(expanded_w + (collapsed_w - expanded_w) * p))
            right_margin = round(6.0 + (center_right_margin - 6.0) * p)
            self._queue_head_layout.setContentsMargins(6, 5, right_margin, 5)
            self.ed_collapse_btn.set_angle(180.0 * p)
            alpha = max(0.0, min(1.0, 1.0 - p / 0.45))
            show_extras = alpha > 0.01
            for widget in (self.ed_queue_title, self.ed_filter_btn, self.ed_queue_order_btn):
                if widget.isVisible() != show_extras:
                    widget.setVisible(show_extras)
            self._queue_extras_fx.setOpacity(alpha)

        def done():
            pane.setProperty("moving", False)
            if not compact:
                self.ed_toolbar.reflow()

        tween(pane, "queue", self._queue_progress, 1.0 if compact else 0.0, 220, apply_frame, done)

    def _sync_queue_header(self):
        model = self.editor_queue_model
        total = len(self.pairs.pages)
        count = str(total) if not model.filter_mode else f"{model.rowCount()}/{total}"
        self.ed_queue_title.setText(self._tr(f"页面 {count}", f"Pages {count}"))
        _set_active_prop(self.ed_filter_btn, bool(model.filter_mode))

    def _queue_filter_menu(self):
        menu = self._make_menu(self.ed_filter_btn)
        for mode, cn, en in ((None, "全部页面", "All pages"), ("saved", "已保存", "Saved"),
                             ("review", "需复核", "Needs review"),
                             ("pending", "待重嵌", "Pending"), ("dirty", "未保存", "Unsaved"),
                             ("failed", "失败", "Failed"), ("excluded", "已排除", "Excluded")):
            action = menu.addAction(self._tr(cn, en))
            action.setCheckable(True)
            action.setChecked(self.editor_queue_model.filter_mode == mode)
            action.triggered.connect(lambda _, key=mode: self.editor_queue_model.set_filter(key))
        self._exec_menu(menu, self.ed_filter_btn, align_right=True)
        self._sync_ed_queue(self.canvas.doc)

    def _toggle_queue_order(self) -> None:
        desc = not self.editor_queue_model._descending
        self.editor_queue_model.set_descending(desc)
        label = self._tr("倒序 ↓", "Desc ↓") if desc else self._tr("正序 ↑", "Asc ↑")
        self.ed_queue_order_btn.setToolTip(label)
        self.ed_queue_order_btn.setAccessibleName(label)
        self._icon(self.ed_queue_order_btn, "sort-down" if desc else "sort-up")
        self._sync_ed_queue(self.canvas.doc)

    def _is_batch_running(self) -> bool:
        tasks = getattr(self, "tasks", None)
        cur = tasks.current if tasks is not None else None
        return bool(cur and cur[0] in ("export", "preflight"))

    def can_switch_page(self):
        if self.tasks.current and self.tasks.current[0] not in _PREVIEW_TASKS and not self._is_batch_running():
            return False
        return self._confirm_discard_edits()

    def _auto_save_enabled(self) -> bool:
        controls = getattr(self, "controls", None)
        toggle = controls.desktop.get("auto_save") if controls is not None else None
        return bool(toggle.isChecked()) if toggle is not None else False

    def _confirm_discard_edits(self):
        doc = self.canvas.doc
        if not doc or not doc.dirty:
            return True
        if self._auto_save_enabled() and self._auto_save_on_page_switch(doc):
            return True
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self,
            "MRP",
            self._tr("当前页有未保存的修改，切页前是否保存？", "Save changes on this page before switching?"),
            buttons.Save | buttons.Discard | buttons.Cancel,
            buttons.Save,
        )
        if answer == buttons.Save:
            return self._auto_save_on_page_switch(doc)
        return answer == buttons.Discard

    def _on_queue_clicked(self, index) -> None:
        src_row = index.data(ROLE_ROW_INDEX)
        if not isinstance(src_row, int):
            src_row = self.editor_queue_model.source_row(index.row())
        if src_row < 0 or src_row == self._doc_source_index(self.canvas.doc):
            return
        loading_cur = bool(
            self._batch_load_pending
            or (hasattr(self, "_is_page_remaking_or_queued") and self._is_page_remaking_or_queued(self.identity))
            or (self.tasks.current and self.tasks.current[0] == "preview"
                and not self.tasks.current[2].is_cancelled()
                and not getattr(self, "_preview_remaking", False))
        )
        if self.canvas.doc is None and self.identity is not None and src_row == self.current() and loading_cur:
            return
        if not self.can_switch_page():
            self._sync_ed_queue(self.canvas.doc)
            return
        proxy = getattr(self, "proxy", None)
        table = getattr(self, "table", None)
        if proxy is not None and table is not None:
            p_idx = proxy.mapFromSource(self.model.index(src_row, 0))
            if not p_idx.isValid() and hasattr(self, "remake_view"):
                self.remake_view.reset_filter()
                p_idx = proxy.mapFromSource(self.model.index(src_row, 0))
            if not p_idx.isValid():
                return
            queue = self.editor_queue_model
            if queue._descending or queue.filter_mode:
                self._browse_direction = 1 if index.row() > queue.row_for_source(self.current()) else -1
            else:
                self._browse_direction = 1 if p_idx.row() > table.currentIndex().row() else -1
            return self._browse_row(src_row)
        self.preview(browse=True)

    def _make_menu(self, anchor: QWidget | None = None) -> QMenu:
        menu = AnimatedMenu(self.editor_page, anchor=anchor)
        p = self._ed_pal
        menu.setStyleSheet(
            f"QMenu {{ background-color: {p.bg_panel}; color: {p.text_main}; "
            f"border: 1px solid {p.border}; border-radius: 8px; padding: 4px; }}"
            f"QMenu::item {{ padding: 6px 12px; border-radius: 5px; }}"
            f"QMenu::item:selected {{ background-color: {p.selected_bg}; color: {p.accent_text_fg}; }}"
            f"QMenu::item:disabled {{ color: {p.text_muted}; background: transparent; }}"
            f"QMenu::separator {{ height: 1px; background: {p.border}; margin: 4px 8px; }}"
        )
        return menu

    def _exec_menu(self, menu: QMenu, anchor: QWidget, *, align_right: bool = False) -> None:
        size = menu.sizeHint()
        if align_right:
            corner = anchor.mapToGlobal(anchor.rect().bottomRight())
            x = corner.x() - size.width() + 1
            y = corner.y() + 4
        else:
            corner = anchor.mapToGlobal(anchor.rect().bottomLeft())
            x = corner.x()
            y = corner.y() + 4
        win = anchor.window()
        if win is not None:
            left = win.mapToGlobal(QPoint(0, 0)).x() + 4
            right = left + win.width() - 8
            if size.width() <= right - left:
                x = max(left, min(x, right - size.width()))
        menu.exec(QPoint(x, y))

    def _show_layer_menu(self) -> None:
        menu = self._make_menu(self.ed_layer_btn)
        for idx, (cn, en) in enumerate(_LAYER_SPECS):
            act = menu.addAction(self._tr(cn, en))
            act.setCheckable(True)
            act.setChecked(self.canvas.layer == idx)
            act.triggered.connect(lambda _=False, i=idx: self.layer(i))
        self._exec_menu(menu, self.ed_layer_btn)

    def release_held_frame(self):
        if self.canvas.held:
            self.canvas.held = self.ref_canvas.held = None
            if self.canvas.doc is None:
                self.ed_canvas_stack.setCurrentIndex(0)

    def attach_editor_doc(self, doc: Document | None) -> None:
        self._raw_canvas_attach(doc)
        self.editor_queue_model.invalidate_status()
        self.status_bar.editor_info.setToolTip("")
        self.ed_save_btn.setEnabled(doc is not None)
        self.ed_clear_mask_btn.setEnabled(doc is not None)
        self.ref_canvas.attach(doc)
        if doc and self.stack.currentIndex() == 1:
            self.canvas.setFocus()
        self.ed_canvas_stack.setCurrentIndex(1 if doc is not None or self.canvas.held else 0)
        self.sync_editor_chrome()

    def _doc_source_index(self, doc: Document | None) -> int:
        if doc is None:
            return -1
        return self.editor_queue_model.by_id.get(doc.raw.page_id, -1)

    def _sync_ed_pills(self, doc: Document | None) -> None:
        tr = self.trx
        key = (doc.id, doc.version) if doc else None
        failed = any(k[:2] == key for k in self.saves.failed)
        saving = any(k[:2] == key for k in self.saves.pending)
        self.ed_failed_pill.display("failed" if self.saves.failed else None, tr("保存失败", "Save failed"))
        if failed:
            self.ed_save_state.display(None, "")
        elif saving and not doc.before:
            self.ed_save_state.display("saving", tr("保存中…", "Saving…"))
        elif doc and doc.dirty:
            self.ed_save_state.display("dirty", tr("未保存", "Unsaved"))
        elif key is not None and key == getattr(self, "_saved_notice", None):
            self.ed_save_state.display("saved", tr("已保存", "Saved"))
        else:
            self.ed_save_state.display(None, "")
        if not doc or doc.dirty or key != getattr(self, "_saved_notice", None):
            self._saved_notice = None
        self.ed_readonly_pill.setVisible(bool(doc and getattr(self, "inspecting", False)))

    def _update_edit_state(self):
        self._sync_ed_pills(self.canvas.doc)
        queue = self.editor_queue_model
        queue.invalidate_status()
        row = queue.row_for_source(self._doc_source_index(self.canvas.doc))
        if row >= 0:
            self.editor_queue_view.update(queue.index(row))

    def toggle_preview_layer(self):
        if self.canvas.doc:
            self.layer((self.canvas.layer + 1) % 3)
        else:
            self.preview()

    def _sync_ed_controls(self) -> None:
        pal = self._ed_pal
        tr = self._tr
        glyph = "columns" if self._ed_dual_mode else "single"
        if self._ed_icons.get(self.ed_dual_btn) != glyph:
            self._icon(self.ed_dual_btn, glyph)
        _set_active_prop(self.ed_mask_btn, bool(self.canvas.mask_overlay))

        val = self.canvas.value
        is_black = val == 0
        ink_tip = (
            tr("涂黑（显示底图）· 点击切换为涂白", "Black brush (show base) · Switch to White")
            if is_black
            else tr("涂白（显示顶图）· 点击切换为涂黑", "White brush (show top) · Switch to Black")
        )
        self.ed_brush_btn.setToolTip(ink_tip)
        self.ed_brush_btn.setAccessibleName(ink_tip)
        ink = (is_black, pal.dark)
        if getattr(self, "_brush_icon_key", None) != ink:
            self.ed_brush_btn.setIcon(_brush_ink_icon(is_black, pal))
            self._brush_icon_key = ink

        layer_idx = max(0, min(len(_LAYER_SPECS) - 1, int(self.canvas.layer)))
        layer_name = tr(*_LAYER_SPECS[layer_idx])
        self.ed_layer_btn.setText(layer_name)
        _set_active_prop(self.ed_layer_btn, layer_idx != 0)
        self.ed_opacity_slider.setEnabled(layer_idx == 0)
        self.ed_opacity_btn.setEnabled(layer_idx == 0)
        self._sync_brush_tooltips()

    def _sync_ed_queue(self, doc: Document | None) -> None:
        self._sync_queue_header()
        src_idx = self._doc_source_index(doc)
        if doc is None and (self.canvas.held or self.identity is not None):
            src_idx = self.current()
        list_row = self.editor_queue_model.row_for_source(src_idx) if src_idx >= 0 else -1
        if list_row >= 0:
            self.editor_queue_view.setCurrentIndex(self.editor_queue_model.index(list_row, 0))
        else:
            self.editor_queue_view.clearSelection()

    def _empty_loading_text(self, remake_pos: int, cur_pair) -> str:
        if remake_pos == 0:
            img = getattr(self, "_preview_target_name", "")
            return self._tr(f"「{img}」重嵌中", f'Remaking "{img}"') if img else self._tr("正在重嵌...", "Remaking...")
        if remake_pos > 0:
            cur_name = (
                cur_pair.raw.path.name
                if cur_pair and cur_pair.raw.path
                else (cur_pair.raw.display_name if cur_pair else "")
            )
            if cur_name:
                return self._tr(
                    f"「{cur_name}」排队重嵌中（前方 {remake_pos} 页）",
                    f'Queued "{cur_name}" ({remake_pos} ahead)',
                )
            return self._tr(
                f"排队重嵌中（前方 {remake_pos} 页）",
                f"Queued for remake ({remake_pos} ahead)",
            )
        return self._tr("正在加载...", "Loading...")

    def _sync_empty_editor_chrome(self, rows) -> int:
        remake_pos = (
            self._remake_queue_position(getattr(self, "identity", None))
            if hasattr(self, "_remake_queue_position")
            else -1
        )
        remaking_here = remake_pos >= 0
        loading = bool(
            remaking_here
            or (self.tasks.current and self.tasks.current[0] == "preview"
                and not self.tasks.current[2].is_cancelled()
                and not getattr(self, "_preview_remaking", False))
            or getattr(self, "_batch_load_pending", False)
        )
        waiting_batch = bool(self._is_batch_running() and getattr(self, "_waiting_batch_page_id", None))
        cur_idx = self.current() if hasattr(self, "current") else -1
        cur_pair = (
            rows[cur_idx]
            if 0 <= cur_idx < len(rows) and getattr(self, "identity", None) == rows[cur_idx].raw.page_id
            else None
        )
        pending_pair = bool(cur_pair and cur_pair.top and not cur_pair.decision.excluded)
        if loading:
            self.ed_empty_label.setText(self._empty_loading_text(remake_pos, cur_pair))
            self.ed_loading_spinner.show()
        elif waiting_batch:
            self.ed_empty_label.setText(self._tr(
                "该页尚未重嵌，批量到达后将自动载入", "Page not remade yet; will load automatically when processed",
            ))
            self.ed_loading_spinner.hide()
        elif pending_pair and self.editor_queue_model.load_failed(cur_pair):
            self.ed_empty_label.setText(self._tr(
                "工程加载失败，请核对配对和输出目录，点击右侧当前页重试",
                "Could not load the project. Check the pair and output folder, then click this page to retry.",
            ))
            self.ed_loading_spinner.hide()
        elif pending_pair:
            self.ed_empty_label.setText(self._tr(
                "该页尚未重嵌，点击右上角重嵌按钮开始", "Page not remade yet. Click Remake to process.",
            ))
            self.ed_loading_spinner.hide()
        else:
            self.ed_empty_label.setText(self._tr("选择配对页预览，或打开工程", "Preview a pair or open a project"))
            self.ed_loading_spinner.hide()
        if pending_pair:
            self.title.setText(cur_pair.raw.display_name + (cur_pair.raw.path.suffix if cur_pair.raw.path else ""))
        elif not loading and not waiting_batch:
            self.title.setText("")
        return cur_idx if pending_pair else -1

    def sync_editor_chrome(self) -> None:
        doc = self.canvas.doc
        rows = getattr(getattr(self, "pairs", None), "rows", None) or ()
        src_idx = self._doc_source_index(doc)
        if doc is not None:
            base_title = doc.raw.display_name + (doc.raw.path.suffix if doc.raw.path else "")
            self.title.setText(base_title)
            self.ed_loading_spinner.hide()
        else:
            src_idx = self._sync_empty_editor_chrome(rows)
        if src_idx >= 0:
            self.ed_page_count.setText(f'<span style="color:#ef7b8a">{src_idx + 1}</span> / {len(rows)}')
        self.ed_page_count.setVisible(src_idx >= 0)
        self.title.setToolTip(self.title.text())
        self._sync_ed_pills(doc)
        self._sync_ed_controls()
        self._sync_ed_queue(doc)
        self._sync_editor_metrics()

    def apply_editor_palette(self, palette: Palette) -> None:
        self._ed_pal = palette
        self.title.setStyleSheet(
            f"QLabel#editorFilename {{ color: {palette.text_main}; background: transparent; "
            "font-size: 14px; font-weight: 500; }"
        )
        for button, glyph in self._ed_icons.items():
            self._icon(button, glyph)
        self.editor_card.setStyleSheet(
            f"QFrame#card {{ background-color: {palette.bg_panel}; border: none; border-radius: 0px; }}"
        )
        self.ed_toolbar.setStyleSheet(
            f"QFrame#editorToolbar {{ background-color: {palette.bg_chrome}; border: none; "
            f"border-bottom: 1px solid {palette.border}; }}"
            f"QFrame#editorToolbar QPushButton {{ background-color: {palette.bg_hover}; color: {palette.text_main}; "
            f"border: 1px solid transparent; border-radius: 6px; padding: 4px 10px; outline: none; }}"
            f"QFrame#editorToolbar QPushButton:hover {{ border-color: {palette.border}; }}"
            f'QFrame#editorToolbar QPushButton[variant="primary"], QFrame#editorToolbar QPushButton[active="true"] '
            f"{{ background-color: {palette.primary}; color: {palette.accent_text}; border: 1px solid {palette.accent}; }}"
            f'QFrame#editorToolbar QPushButton[variant="primary"]:hover, QFrame#editorToolbar QPushButton[active="true"]:hover '
            f"{{ background-color: {palette.accent_hover}; border-color: {palette.accent_hover}; }}"
            f'QFrame#editorToolbar QPushButton[variant="icon"], '
            f'QFrame#editorToolbar QPushButton[variant="clearMask"] {{ background: transparent; border: none; }}'
            f'QFrame#editorToolbar QPushButton[variant="icon"]:hover {{ background: {palette.bg_hover}; }}'
            'QFrame#editorToolbar QPushButton[variant="clearMask"]:enabled:hover { background: #c93445; }'
            f'QFrame#editorToolbar QPushButton[variant="primary"]:disabled {{ background: {palette.bg_hover}; border: none; }}'
            f'QFrame#editorToolbar QPushButton[variant="icon"]:pressed, '
            f'QFrame#editorToolbar QPushButton[variant="icon"][active="true"], '
            f'QFrame#editorToolbar QPushButton[variant="icon"][active="true"]:hover {{ '
            f"background-color: {palette.bg_hover}; border: none; }}"
            f'QFrame#editorToolbar QPushButton[variant="icon"]:disabled {{ '
            f"background: transparent; border: none; }}"
            f"QFrame#edSep {{ background-color: {palette.border}; border: none; }}"
            'QFrame#editorToolbar QPushButton[edge="left"] {border-top-right-radius: 2px; border-bottom-right-radius: 2px;}'
            'QFrame#editorToolbar QPushButton[edge="right"] {border-top-left-radius: 2px; border-bottom-left-radius: 2px;}'
            f'QPushButton:disabled {{color: {palette.text_muted}; background: {palette.bg_input};}}')
        self.ed_well.setStyleSheet(
            f"QFrame#editorWell {{ background-color: {palette.bg_input}; border: none; }}"
            f'QFrame#editorWell QPushButton[variant="ghost"], '
            f'QFrame#editorWell QPushButton[variant="ghost"]:hover {{ background: transparent; border: none; padding: 0; border-radius: 6px; }}'
            f'QFrame#editorWell QPushButton[variant="ghost"]:pressed {{ background: {palette.bg_hover}; border: none; }}'
        )
        self.ed_queue_pane.setStyleSheet(
            f"QFrame#editorQueuePane {{ background-color: {palette.bg_card}; border: none; "
            f"border-left: 1px solid {palette.border}; }}"
        )
        self.ed_queue_header.setStyleSheet(
            f"QFrame#editorQueueHeader {{ background-color: {palette.bg_card}; border: none; border-bottom: 1px solid {palette.border}; }}"
            f"QFrame#editorQueueHeader QPushButton, QFrame#editorQueueHeader QPushButton:hover {{ background: transparent; border: none; border-radius: 6px; padding: 0; outline: none; }}"
            f"QFrame#editorQueueHeader QPushButton:pressed {{ background-color: {palette.bg_hover}; border: none; }}"
            f'QFrame#editorQueueHeader QPushButton[active="true"], QFrame#editorQueueHeader QPushButton[active="true"]:hover {{ background-color: {palette.selected_bg}; border: none; }}'
        )
        self.editor_queue_view.setStyleSheet(
            f"QListView {{ background-color: {palette.bg_card}; border: none; outline: 0; }}"
        )
        self.ed_splitter.setStyleSheet(
            f"QSplitter::handle {{background: transparent;}} QSplitter::handle:hover {{background: {palette.bg_hover};}}")
        self.ed_empty_label.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        self.ed_loading_spinner.apply_palette(palette)
        canvas_bg = QColor("#141416" if palette.dark else palette.bg_input)
        self.canvas.set_bg_color(canvas_bg)
        self.ref_canvas.set_bg_color(canvas_bg)
        self.ed_well.setStyleSheet(self.ed_well.styleSheet() + f"QFrame#editorWell {{background:{canvas_bg.name()};}}")
        for widget in (self.ed_save_state, self.ed_failed_pill, self.ed_readonly_pill,
                       self._brush_popover, self._opacity_popover, self.ed_collapse_btn,
                       self.ed_size_slider, self.ed_hardness_slider, self.ed_opacity_slider):
            widget.apply_palette(palette)
        self.editor_queue_delegate.apply_palette(palette)
        self.editor_queue_view.viewport().update()
        self._sync_ed_controls()

    def layer(self, index):
        self.canvas.layer = index
        log("info", "editor_layer_changed", layer=index)
        self.canvas.update()
        self._sync_ed_controls()

    def _choose_save_target(self, initial):
        name = QFileDialog.getSaveFileName(
            self, "MRP", initial, "MRP (*.mrp)",
            "", QFileDialog.Option.DontConfirmOverwrite,
        )[0]
        if not name:
            return None
        target = Path(name).with_suffix(".mrp")
        try:
            previous = digest(target)
        except FileNotFoundError:
            previous = None
        except OSError as exc:
            log("error", "save_target_unreadable", reason=type(exc).__name__)
            self.say(str(exc))
            return None
        if previous is not None:
            question = self.trx("覆盖已有文件？", "Overwrite existing file?")
            if QMessageBox.question(self, "MRP", f"{question}\n{target}",
                                    defaultButton=QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return None
        self.path_cache.remember_file("last_mrp_dir", str(target))
        return target, previous

    def _save_as_checked(self) -> bool:
        doc = self.canvas.doc
        if not doc:
            return False
        initial = self.path_cache.dialog_file_target(
            self.path_cache.mrp_start_dir(self.paths[2].text().strip()), doc.raw.display_name + ".mrp"
        )
        choice = self._choose_save_target(initial)
        if choice is None:
            return False
        target, previous = choice
        self.saves.submit(doc, target, previous=previous)
        self.sync_editor_chrome()
        return True

    def save_as(self):
        self._save_as_checked()

    def _detach_dismissed_doc(self, key, item) -> None:
        doc = item.owner()
        if doc and self.canvas.doc is doc and doc.version == key[1] and not doc.before:
            self.canvas.attach(None)

    def _dismiss_all_failed_saves(self) -> bool:
        count = len(self.saves.failed)
        prompt = self.trx(f"确定放弃全部 {count} 项未保存的修改？", f"Discard all {count} unsaved revisions?")
        if QMessageBox.question(self, "MRP", prompt, defaultButton=QMessageBox.StandardButton.No
                                ) != QMessageBox.StandardButton.Yes:
            return False
        for key, item in list(self.saves.failed.items()):
            del self.saves.failed[key]
            log("warning", "save_dismissed", version=key[1])
            self._detach_dismissed_doc(key, item)
        self.sync_editor_chrome()
        return True

    def _redirect_failed_save(self, key, item) -> None:
        initial = self.path_cache.dialog_file_target(
            self.path_cache.mrp_start_dir(self.paths[2].text().strip()), item.raw.display_name + ".mrp"
        )
        choice = self._choose_save_target(initial)
        if choice is not None:
            target, previous = choice
            try:
                self.saves.redirect(key, target, previous=previous)
            except OSError as exc:
                self.say(str(exc))
        self.sync_editor_chrome()

    def resolve_failed_save(self):
        if not self.saves.failed:
            return True
        count = len(self.saves.failed)
        key, item = next(iter(self.saves.failed.items()))
        tr = self.trx
        box = QMessageBox(self)
        box.setWindowTitle("MRP")
        if count == 1:
            box.setText(tr("保存失败", "Save failed") + f" · {item.raw.display_name} v{key[1]}")
            label = tr("放弃未保存的版本", "Discard unsaved revision")
        else:
            box.setText(tr(f"共有 {count} 项保存失败（当前：{item.raw.display_name} v{key[1]}）",
                           f"{count} saves failed (current: {item.raw.display_name} v{key[1]})"))
            label = tr("放弃全部未保存的版本", "Discard all unsaved revisions")
        role = QMessageBox.ButtonRole
        retry = box.addButton(tr("重试", "Retry"), role.ActionRole)
        save = box.addButton(tr("另存为", "Save as"), role.ActionRole)
        dismiss = box.addButton(label, role.DestructiveRole)
        box.setDefaultButton(box.addButton(QMessageBox.StandardButton.Cancel))
        box.exec()
        chosen = box.clickedButton()
        if chosen is retry:
            self.saves.retry()
            self.sync_editor_chrome()
        elif chosen is save:
            self._redirect_failed_save(key, item)
        elif chosen is dismiss:
            return self._dismiss_all_failed_saves() if count > 1 else self.dismiss_failed_save(key, item)
        return False

    def dismiss_failed_save(self, key, item):
        prompt = self.trx("确定放弃未保存的修改？", "Discard unsaved changes?")
        if QMessageBox.question(self, "MRP", prompt, defaultButton=QMessageBox.StandardButton.No
                                ) != QMessageBox.StandardButton.Yes:
            return False
        del self.saves.failed[key]
        log("warning", "save_dismissed", version=key[1])
        self._detach_dismissed_doc(key, item)
        self.sync_editor_chrome()
        return not self.saves.failed

    def _flush_pending_saves(self) -> None:
        if not self.saves.pending:
            return
        wait([future for future, _, _ in self.saves.pending.values()])
        self.saves.poll(self.say)
        self.sync_editor_chrome()

    def leave(self):
        self.saves.poll(self.say)
        if self.saves.pending:
            self.say("正在保存，完成后请再次关闭 / Saving · close again when complete")
            return False
        if self.saves.failed and not self.resolve_failed_save():
            return False
        if not self._confirm_discard_edits():
            return False
        self._flush_pending_saves()
        if self.saves.failed and not self.resolve_failed_save():
            return False
        if self.saves.failed or self.saves.pending:
            return False
        if self.tasks.current or self.queue or getattr(self, "_remake_queue", None):
            if QMessageBox.question(self, "Manga Remake", "取消剩余任务并退出？ / Cancel remaining tasks?") != QMessageBox.StandardButton.Yes:
                return False
            self.queue.clear()
            if hasattr(self, "_remake_queue"):
                self._remake_queue.clear()
            self.tasks.cancel()
        return True
