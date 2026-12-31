"""Editing controls and dual/single canvas workbench."""
from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QBoxLayout,
    QLabel,
    QListView,
    QMenu,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..domain.types import PageRef
from ..editor import Document
from ..editor.canvas import Canvas, ReferenceCanvas
from ..editor.saves import Saves
from ..storage.files import REGION, digest, log, open_project
from .delegates import EditorQueueDelegate
from .model import _PREVIEW_TASKS
from .status_bar import _ElidedLabel
from .table import ROLE_ROW_INDEX, EditorQueueModel
from .theme import Palette, get_palette
from .widgets import AnimatedMenu, BrushSlider, StatusPill

_LAYER_SPECS = (
    ("成图", "Result"),
    ("底图", "Base"),
    ("顶图", "Top"),
    ("蒙版", "Mask"),
    ("原始蒙版", "Auto mask"),
)

_REMAKE_STAGES = (
    ("重新对齐", "Realign", "align.geometry"),
    ("重生成蒙版", "Regenerate mask", "mask.coverage"),
    ("重新合成", "Reblend", "blend.soft_alpha"),
)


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


def _brush_dot_icon(value: int | None, pal: Palette) -> QIcon:
    pix = QPixmap(10, 10)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    if value == 255:
        fill, ring = QColor("#ffffff"), QColor(pal.border)
    elif value == 0:
        fill, ring = QColor("#18181b"), QColor("#d4d4d8")
    else:
        fill, ring = QColor(pal.accent), QColor(pal.accent_text)
    painter.setPen(QPen(ring, 1.0))
    painter.setBrush(fill)
    painter.drawEllipse(1, 1, 8, 8)
    painter.end()
    return QIcon(pix)


def _compact_slider(slider: BrushSlider) -> BrushSlider:
    slider.track.setMinimumWidth(52)
    slider._readout.setFixedWidth(36)
    return slider


class EditorToolbar(QFrame):
    """Keep the view controls beside the brushes, and wrap sliders as one group."""

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.reflow()

    def reflow(self):
        if not hasattr(self, "sliders"):
            return
        narrow = self.width() < 1070
        self.queue_pane.setFixedWidth(168 if self.width() < 780 else 256)
        for slider in self.sliders:
            slider.set_compact(self.width() < 700)
        self.tools.setDirection(QBoxLayout.Direction.TopToBottom if narrow else QBoxLayout.Direction.LeftToRight)
        # Move the sliders below the paint and viewport buttons on narrow windows.
        target = self.actions if narrow else self.slider_group.layout()
        if target.indexOf(self.brush_buttons[0]) < 0:
            for button in reversed(self.brush_buttons):
                target.insertWidget(0, button)
        if self.tools.indexOf(self.slider_group) != int(narrow):
            self.tools.removeWidget(self.slider_group)
            self.tools.insertWidget(int(narrow), self.slider_group, 1)


class Editor:
    def _tr(self, cn: str, en: str) -> str:
        trx = getattr(self, "trx", None)
        return trx(cn, en) if callable(trx) else cn

    def _ed_palette(self) -> Palette:
        pal = getattr(self, "palette", None)
        if isinstance(pal, Palette):
            return pal
        ui = getattr(getattr(self, "prefs", None), "ui", {}) or {}
        return get_palette(ui.get("theme", "dark"), ui.get("color", "blue"))

    def editor(self):
        pal = self._ed_palette()
        self._ed_pal = pal
        self._ed_dual_mode = True
        self._ed_shortcuts: dict[str, QShortcut] = {}
        self.saves = Saves(self.prefs.path.parent / "recovery")

        self.editor_page = QWidget()
        outer = QVBoxLayout(self.editor_page)
        outer.setContentsMargins(12, 12, 12, 12)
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
        self.apply_editor_palette(pal)
        self.sync_editor_chrome()

    def _build_ed_toolbar(self, pal: Palette) -> QFrame:
        self.ed_toolbar = EditorToolbar(self.editor_card)
        self.ed_toolbar.setObjectName("editorToolbar")
        box = QVBoxLayout(self.ed_toolbar)
        box.setContentsMargins(12, 8, 12, 8)
        box.setSpacing(6)
        box.addLayout(self._build_ed_row1(pal))
        box.addLayout(self._build_ed_row2(pal))
        return self.ed_toolbar

    def _build_ed_row1(self, pal: Palette) -> QHBoxLayout:
        tr = self._tr
        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(8)
        self.title = _ElidedLabel()
        self.title.setObjectName("subTitle")
        self.ed_unsaved_pill = StatusPill(tr("未保存", "Unsaved"), "mid", pal, self.ed_toolbar)
        self.ed_saving_pill = StatusPill(tr("保存中", "Saving"), "accent", pal, self.ed_toolbar)
        self.ed_failed_pill = StatusPill(tr("保存失败", "Save failed"), "low", pal, self.ed_toolbar)
        self.ed_readonly_pill = StatusPill(tr("只读 MRP", "Read-only MRP"), "neutral", pal, self.ed_toolbar)
        for pill in (self.ed_unsaved_pill, self.ed_saving_pill, self.ed_failed_pill, self.ed_readonly_pill):
            pill.hide()
        row1.addWidget(self.title, 1)
        for pill in (self.ed_unsaved_pill, self.ed_saving_pill, self.ed_failed_pill, self.ed_readonly_pill):
            row1.addWidget(pill)
        row1.addLayout(self._build_ed_row1_actions())
        return row1

    def _build_ed_row1_actions(self) -> QHBoxLayout:
        tr = self._tr
        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(8)
        remake_group = QHBoxLayout()
        remake_group.setContentsMargins(0, 0, 0, 0)
        remake_group.setSpacing(2)
        self.ed_remake_btn = QPushButton(tr("重嵌当前页", "Remake page"))
        self.ed_remake_btn.clicked.connect(lambda: self.preview())
        self.ed_remake_menu_btn = QPushButton("▾")
        self.ed_remake_menu_btn.setProperty("variant", "compact")
        self.ed_remake_menu_btn.setFixedWidth(24)
        self.ed_remake_menu_btn.setStyleSheet("QPushButton { padding: 0; }")
        self.ed_remake_menu_btn.clicked.connect(self._show_remake_menu)
        remake_group.addWidget(self.ed_remake_btn)
        remake_group.addWidget(self.ed_remake_menu_btn)

        self.ed_dual_btn = QPushButton(tr("双图", "Dual"))
        self.ed_dual_btn.clicked.connect(self._toggle_dual_mode)
        self.ed_save_btn = QPushButton(tr("保存", "Save"))
        self.ed_save_btn.setProperty("variant", "primary")
        self.ed_save_btn.clicked.connect(lambda: self.export())
        self.ed_more_btn = QPushButton("⋯")
        self.ed_more_btn.setProperty("variant", "compact")
        self.ed_more_btn.clicked.connect(self._show_more_menu)
        for item in (remake_group, self.ed_dual_btn, self.ed_save_btn, self.ed_more_btn):
            if isinstance(item, QHBoxLayout):
                actions.addLayout(item)
            else:
                actions.addWidget(item)
        return actions

    def _build_ed_row2(self, pal: Palette) -> QHBoxLayout:
        tr = self._tr
        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(6)
        self.ed_brush_btn = QPushButton(tr("涂白", "White"))
        self.ed_brush_btn.clicked.connect(self._toggle_brush_ink)
        self.ed_brush_reset_btn = QPushButton(tr("还原", "Restore"))
        self.ed_brush_reset_btn.clicked.connect(lambda: self._set_brush_value(None))
        self.ed_size_slider = _compact_slider(BrushSlider(tr("大小", "Size"), 4, 120, 24, step=2, unit="px", palette=pal))
        self.ed_size_slider.valueChanged.connect(lambda v: setattr(self.canvas, "radius", v))
        self.ed_hardness_slider = _compact_slider(BrushSlider(tr("硬度", "Hard"), 0, 100, 100, step=10, unit="%", palette=pal))
        self.ed_hardness_slider.valueChanged.connect(lambda v: setattr(self.canvas, "hardness", v))
        self.ed_opacity_slider = _compact_slider(BrushSlider(tr("不透明度", "Opacity"), 0, 100, 100, step=10, unit="%", palette=pal))
        self.ed_opacity_slider.valueChanged.connect(self._on_opacity_changed)
        bar = self.ed_toolbar
        bar.tools = row2
        bar.sliders = self.ed_size_slider, self.ed_hardness_slider, self.ed_opacity_slider
        bar.slider_group = QWidget()
        group = QHBoxLayout(bar.slider_group)
        group.setContentsMargins(0, 0, 0, 0)
        group.setSpacing(8)
        for slider in bar.sliders:
            group.addWidget(slider, 1)
        row2.addWidget(bar.slider_group, 1)
        actions = QHBoxLayout()
        actions.addWidget(self.ed_brush_btn)
        actions.addWidget(self.ed_brush_reset_btn)
        actions.addStretch(1)
        actions.addLayout(self._build_ed_view_controls())
        row2.addLayout(actions)
        bar.actions = actions
        bar.brush_buttons = (self.ed_brush_btn, self.ed_brush_reset_btn)
        return row2

    def _build_ed_view_controls(self) -> QHBoxLayout:
        tr = self._tr
        view = QHBoxLayout()
        view.setContentsMargins(0, 0, 0, 0)
        view.setSpacing(6)
        self.ed_mask_btn = QPushButton(tr("蒙版", "Mask"))
        self.ed_mask_btn.clicked.connect(self._toggle_mask_overlay)
        self.ed_layer_btn = QPushButton(tr("成图", "Result"))
        self.ed_layer_btn.clicked.connect(self._show_layer_menu)
        self.ed_zoom_out_btn = QPushButton("−")
        self.ed_zoom_out_btn.setProperty("variant", "compact")
        self.ed_zoom_out_btn.clicked.connect(lambda: self._zoom_step(0.85))
        self.ed_zoom_label = QLabel("100%")
        self.ed_zoom_label.setObjectName("mono")
        self.ed_zoom_label.setFixedWidth(44)
        self.ed_zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ed_zoom_in_btn = QPushButton("+")
        self.ed_zoom_in_btn.setProperty("variant", "compact")
        self.ed_zoom_in_btn.clicked.connect(lambda: self._zoom_step(1.18))
        self.ed_zoom_reset_btn = QPushButton(tr("重置", "Reset"))
        self.ed_zoom_reset_btn.setProperty("variant", "compact")
        self.ed_zoom_reset_btn.clicked.connect(lambda: self.canvas.fit())
        for w in (self.ed_mask_btn, self.ed_layer_btn, self.ed_zoom_out_btn,
                  self.ed_zoom_label, self.ed_zoom_in_btn, self.ed_zoom_reset_btn):
            view.addWidget(w)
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
        self.ed_loading_thumb = QLabel()
        self.ed_loading_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ed_loading_thumb.hide()
        self.model.thumbnailReady.connect(self.show_loading_thumb)
        box.addWidget(self.ed_loading_thumb)
        self.ed_empty_label = QLabel(tr("暂无可编辑页面", "No editable page"))
        self.ed_empty_label.setObjectName("muted")
        self.ed_empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ed_empty_btn = QPushButton(tr("重嵌当前页", "Remake page"))
        self.ed_empty_btn.clicked.connect(lambda: self.preview())
        box.addWidget(self.ed_empty_label)
        box.addWidget(self.ed_empty_btn, 0, Qt.AlignmentFlag.AlignCenter)
        return page

    def show_loading_thumb(self, pid):
        if pid != self.identity or self.canvas.doc or not self.tasks.current or self.tasks.current[0] != "preview":
            return
        idx = self.current()
        if idx < 0 or self.pairs.rows[idx].raw.page_id != pid:
            return
        pixmap = self.model.thumbnail(self.pairs.rows[idx].raw)
        if pixmap is not None:
            self.ed_loading_thumb.setPixmap(pixmap)
            self.ed_loading_thumb.show()

    def _build_ed_well(self) -> QFrame:
        tr = self._tr
        self.ed_well = QFrame()
        self.ed_well.setObjectName("editorWell")
        well_box = QHBoxLayout(self.ed_well)
        well_box.setContentsMargins(10, 10, 10, 10)
        well_box.setSpacing(10)

        self.ed_ref_pane = QWidget(self.ed_well)
        ref_box = QVBoxLayout(self.ed_ref_pane)
        ref_box.setContentsMargins(0, 0, 0, 0)
        ref_box.setSpacing(4)
        ref_head = QHBoxLayout()
        ref_head.setContentsMargins(0, 0, 0, 0)
        ref_head.setSpacing(4)
        self.ed_ref_title = QLabel(tr("底图", "Base"))
        self.ed_ref_title.setObjectName("sectionTitle")
        self.ed_ref_toggle_btn = QPushButton("↻")
        self.ed_ref_toggle_btn.setProperty("variant", "ghost")
        self.ed_ref_toggle_btn.setFixedSize(24, 22)
        self.ed_ref_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ed_ref_toggle_btn.clicked.connect(self._toggle_ref_mode)
        ref_head.addWidget(self.ed_ref_title)
        ref_head.addWidget(self.ed_ref_toggle_btn)
        ref_head.addStretch(1)
        self.ref_canvas = ReferenceCanvas(self.ed_ref_pane)
        ref_box.addLayout(ref_head)
        ref_box.addWidget(self.ref_canvas, 1)

        self.ed_main_pane = QWidget(self.ed_well)
        main_box = QVBoxLayout(self.ed_main_pane)
        main_box.setContentsMargins(0, 0, 0, 0)
        main_box.setSpacing(4)
        self.ed_main_title = QLabel(tr("成图", "Result"))
        self.ed_main_title.setObjectName("subTitle")
        self.ed_main_title.setFixedHeight(22)
        self.canvas = Canvas(self.ed_main_pane)
        self.canvas.radius = 24
        main_box.addWidget(self.ed_main_title)
        main_box.addWidget(self.canvas, 1)

        self.canvas.viewportChanged.connect(lambda z, off: self._sync_viewport(self.ref_canvas, z, off))
        self.ref_canvas.viewportChanged.connect(lambda z, off: self._sync_viewport(self.canvas, z, off))
        self.canvas.edited.connect(self._update_edit_state)
        self.canvas.previewTapped.connect(self.toggle_preview_layer)
        well_box.addWidget(self.ed_ref_pane, 1)
        well_box.addWidget(self.ed_main_pane, 1)
        return self.ed_well

    def _build_ed_queue(self, pal: Palette) -> QFrame:
        tr = self._tr
        self.ed_queue_pane = QFrame(self.editor_card)
        self.ed_queue_pane.setObjectName("editorQueuePane")
        self.ed_queue_pane.setFixedWidth(256)
        self.ed_toolbar.queue_pane = self.ed_queue_pane
        box = QVBoxLayout(self.ed_queue_pane)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)

        self.ed_queue_header = QFrame(self.ed_queue_pane)
        self.ed_queue_header.setObjectName("editorQueueHeader")
        head = QHBoxLayout(self.ed_queue_header)
        head.setContentsMargins(10, 8, 10, 8)
        self.ed_queue_title = QLabel(tr("页面 (0)", "Pages (0)"))
        self.ed_queue_title.setObjectName("sectionTitle")
        self.ed_queue_order_btn = QPushButton(tr("正序 ↑", "Asc ↑"))
        self.ed_queue_order_btn.setProperty("variant", "compact")
        self.ed_queue_order_btn.clicked.connect(self._toggle_queue_order)
        head.addWidget(self.ed_queue_title)
        head.addStretch(1)
        head.addWidget(self.ed_queue_order_btn)

        self.editor_queue_view = QListView(self.ed_queue_pane)
        self.editor_queue_model = EditorQueueModel(self)
        self.editor_queue_delegate = EditorQueueDelegate(pal, self.editor_queue_view)
        self.editor_queue_view.setModel(self.editor_queue_model)
        self.editor_queue_view.setItemDelegate(self.editor_queue_delegate)
        self.editor_queue_view.setUniformItemSizes(True)
        self.editor_queue_view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.editor_queue_view.clicked.connect(self._on_queue_clicked)

        box.addWidget(self.ed_queue_header)
        box.addWidget(self.editor_queue_view, 1)
        return self.ed_queue_pane

    def _bind_ed_shortcuts(self) -> None:
        bindings = {
            "undo": lambda: self.canvas.history(False),
            "redo": lambda: self.canvas.history(True),
            "save_as": self.save_as,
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
        for name, fn in bindings.items():
            edit = self.controls.desktop.get(name)
            sc = QShortcut(edit.keySequence() if edit else QKeySequence(name), self.editor_page)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(lambda f=fn: f() if self.stack.currentIndex() == 1 else None)
            self._ed_shortcuts[name] = sc
        self.stack.currentChanged.connect(self._sync_ed_shortcuts)
        self._sync_ed_shortcuts(self.stack.currentIndex())

    def _sync_ed_shortcuts(self, stack_idx: int) -> None:
        active = stack_idx == 1
        for sc in self._ed_shortcuts.values():
            sc.setEnabled(active)

    def _sync_viewport(self, peer, zoom: float, offset: QPointF) -> None:
        peer.set_viewport(zoom, offset)
        self.ed_zoom_label.setText(f"{round(zoom * 100)}%")

    def _zoom_step(self, factor: float) -> None:
        if self.canvas.doc:
            center = QPointF(self.canvas.rect().center())
            self.canvas.magnify(center, factor, low=0.25, high=16.0)

    def _on_opacity_changed(self, value: int) -> None:
        self.canvas.top_opacity = value
        self.canvas.update()

    def _toggle_dual_mode(self) -> None:
        self._ed_dual_mode = not self._ed_dual_mode
        log("info", "editor_layout_changed", dual=self._ed_dual_mode)
        self.ed_ref_pane.setVisible(self._ed_dual_mode)
        self._sync_ed_controls()

    def _toggle_ref_mode(self) -> None:
        mode = self.ref_canvas.toggle_mode()
        self.ed_ref_title.setText(self._tr("底图", "Base") if mode == "base" else self._tr("顶图", "Top"))

    def _toggle_mask_overlay(self) -> None:
        self.canvas.mask_overlay = not self.canvas.mask_overlay
        log("info", "editor_overlay_changed", enabled=self.canvas.mask_overlay)
        self.canvas.update()
        self._sync_ed_controls()

    def _toggle_brush_ink(self) -> None:
        self._set_brush_value(0 if self.canvas.value == 255 else 255)

    def _set_brush_value(self, value: int | None) -> None:
        self.canvas.value = value
        self._sync_ed_controls()

    def _nudge_brush_radius(self, delta: int) -> None:
        self.ed_size_slider.setValue(self.ed_size_slider.value() + delta)

    def _toggle_queue_order(self) -> None:
        desc = not self.editor_queue_model._descending
        self.editor_queue_model.set_descending(desc)
        label = self._tr("倒序 ↓", "Desc ↓") if desc else self._tr("正序 ↑", "Asc ↑")
        self.ed_queue_order_btn.setText(label)
        self._sync_ed_queue(self.canvas.doc)

    def _is_batch_running(self) -> bool:
        tasks = getattr(self, "tasks", None)
        cur = tasks.current if tasks is not None else None
        return bool(cur and cur[0] in ("export", "preflight"))

    def can_switch_page(self):
        if self.tasks.current and self.tasks.current[0] not in _PREVIEW_TASKS and not self._is_batch_running():
            return False
        doc = self.canvas.doc
        if not doc or not doc.dirty or self.controls.desktop["auto_save"].isChecked():
            return True
        answer = QMessageBox.question(
            self, "MRP", self._tr("保存恢复副本并切页？", "Save a recovery copy and switch pages?"),
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Save

    def _on_queue_clicked(self, index) -> None:
        src_row = index.data(ROLE_ROW_INDEX)
        if not isinstance(src_row, int):
            src_row = self.editor_queue_model.source_row(index.row())
        if src_row < 0 or src_row == self._doc_source_index(self.canvas.doc):
            return
        if not self.can_switch_page():
            self._sync_ed_queue(self.canvas.doc)
            return
        proxy = getattr(self, "proxy", None)
        table = getattr(self, "table", None)
        if proxy is not None and table is not None:
            p_idx = proxy.mapFromSource(self.model.index(src_row, 0))
            if not p_idx.isValid() and hasattr(self, "find") and self.find.text():
                self.find.clear()
                p_idx = proxy.mapFromSource(self.model.index(src_row, 0))
            if not p_idx.isValid():
                return
            self._browse_direction = 1 if p_idx.row() > table.currentIndex().row() else -1
            table.selectRow(p_idx.row())
        self.preview(browse=True)

    def _make_menu(self, anchor: QWidget | None = None) -> QMenu:
        menu = AnimatedMenu(self.editor_page, anchor=anchor)
        p = self._ed_pal
        menu.setStyleSheet(
            f"QMenu {{ background-color: {p.bg_panel}; color: {p.text_main}; "
            f"border: 1px solid {p.border}; border-radius: 8px; padding: 4px; }}"
            f"QMenu::item {{ padding: 6px 12px; border-radius: 5px; }}"
            f"QMenu::item:selected {{ background-color: {p.bg_hover}; color: {p.accent_text_fg}; }}"
        )
        return menu

    def _show_remake_menu(self) -> None:
        menu = self._make_menu(self.ed_remake_menu_btn)
        for cn, en, stage in _REMAKE_STAGES:
            menu.addAction(self._tr(cn, en)).triggered.connect(lambda _=False, s=stage: self.preview(s))
        menu.addSeparator()
        menu.addAction(self._tr("流水线管理 / 诊断...", "Pipeline / Diagnostics...")).triggered.connect(
            self.open_pipeline_diagnostics
        )
        pos = self.ed_remake_menu_btn.mapToGlobal(self.ed_remake_menu_btn.rect().bottomLeft())
        menu.exec(pos)

    def _show_more_menu(self) -> None:
        tr = self._tr
        menu = self._make_menu(self.ed_more_btn)
        menu.addAction(tr("另存工程", "Save MRP as")).triggered.connect(self.save_as)
        menu.addAction(tr("从恢复打开", "Open from recovery")).triggered.connect(self.recover)
        menu.addAction(tr("重试失败保存", "Retry failed saves")).triggered.connect(self.saves.retry)
        menu.addSeparator()
        menu.addAction(tr("撤销", "Undo")).triggered.connect(lambda: self.canvas.history(False))
        menu.addAction(tr("重做", "Redo")).triggered.connect(lambda: self.canvas.history(True))
        menu.addSeparator()
        menu.addAction(tr("流水线管理 / 诊断...", "Pipeline / Diagnostics...")).triggered.connect(
            self.open_pipeline_diagnostics
        )
        pos = self.ed_more_btn.mapToGlobal(self.ed_more_btn.rect().bottomRight())
        menu.exec(pos)

    def _show_layer_menu(self) -> None:
        menu = self._make_menu(self.ed_layer_btn)
        for idx, (cn, en) in enumerate(_LAYER_SPECS):
            act = menu.addAction(self._tr(cn, en))
            act.setCheckable(True)
            act.setChecked(self.canvas.layer == idx)
            act.triggered.connect(lambda _=False, i=idx: self.layer(i))
        pos = self.ed_layer_btn.mapToGlobal(self.ed_layer_btn.rect().bottomLeft())
        menu.exec(pos)

    def attach_editor_doc(self, doc: Document | None) -> None:
        self._raw_canvas_attach(doc)
        self.ref_canvas.attach(doc)
        if doc and self.stack.currentIndex() == 1:
            self.canvas.setFocus()
        self.ed_canvas_stack.setCurrentIndex(1 if doc is not None else 0)
        self.sync_editor_chrome()

    def _doc_source_index(self, doc: Document | None) -> int:
        if doc is None:
            return -1
        return self.editor_queue_model.by_id.get(doc.raw.page_id, -1)

    def _sync_ed_pills(self, doc: Document | None) -> None:
        self.ed_unsaved_pill.setVisible(bool(doc and doc.dirty))
        self.ed_saving_pill.setVisible(bool(self.saves.pending))
        self.ed_failed_pill.setVisible(bool(self.saves.failed))
        self.ed_readonly_pill.setVisible(bool(doc and getattr(self, "inspecting", False)))

    def _update_edit_state(self):
        self._sync_ed_pills(self.canvas.doc)
        self.editor_queue_view.viewport().update()

    def toggle_preview_layer(self):
        if self.canvas.doc:
            self.layer((self.canvas.layer + 1) % 3)
        else:
            self.preview()

    def _sync_ed_controls(self) -> None:
        pal = self._ed_pal
        tr = self._tr
        self.ed_dual_btn.setText(tr("双图", "Dual") if self._ed_dual_mode else tr("单图", "Single"))
        _set_active_prop(self.ed_mask_btn, bool(self.canvas.mask_overlay))

        val = self.canvas.value
        is_black = val == 0
        self.ed_brush_btn.setText(tr("涂黑", "Black") if is_black else tr("涂白", "White"))
        ink = (is_black, pal.border)
        if getattr(self, "_brush_icon_key", None) != ink:
            self.ed_brush_btn.setIcon(_brush_dot_icon(0 if is_black else 255, pal))
            self._brush_icon_key = ink
        _set_active_prop(self.ed_brush_reset_btn, val is None)

        layer_idx = max(0, min(len(_LAYER_SPECS) - 1, int(self.canvas.layer)))
        layer_name = tr(*_LAYER_SPECS[layer_idx])
        self.ed_layer_btn.setText(layer_name)
        self.ed_main_title.setText(layer_name)
        _set_active_prop(self.ed_layer_btn, layer_idx != 0)
        self.ed_opacity_slider.setEnabled(layer_idx == 0)

    def _sync_ed_queue(self, doc: Document | None) -> None:
        total = self.editor_queue_model.rowCount()
        self.ed_queue_title.setText(self._tr(f"页面 ({total})", f"Pages ({total})"))
        src_idx = self._doc_source_index(doc)
        list_row = self.editor_queue_model.row_for_source(src_idx) if src_idx >= 0 else -1
        if list_row >= 0:
            self.editor_queue_view.setCurrentIndex(self.editor_queue_model.index(list_row, 0))
        else:
            self.editor_queue_view.clearSelection()

    def sync_editor_chrome(self) -> None:
        doc = self.canvas.doc
        rows = getattr(getattr(self, "pairs", None), "rows", None) or ()
        src_idx = self._doc_source_index(doc)
        if doc is not None:
            h, w = doc.mask.shape
            base_title = f"{doc.raw.display_name} ({w}×{h})"
            self.title.setText(f"{base_title} · {src_idx + 1}/{len(rows)}" if src_idx >= 0 else base_title)
        else:
            loading = bool(
                (self.tasks.current and self.tasks.current[0] == "preview")
                or getattr(self, "_batch_load_pending", False)
            )
            waiting_batch = bool(self._is_batch_running() and getattr(self, "_waiting_batch_page_id", None))
            if loading:
                self.ed_empty_label.setText(self._tr("正在加载...", "Loading..."))
            elif waiting_batch:
                self.ed_empty_label.setText(
                    self._tr(
                        "该页尚未重嵌，批量到达后将自动载入",
                        "Page not remade yet; will load automatically when processed",
                    )
                )
            else:
                self.ed_empty_label.setText(self._tr("暂无可编辑页面", "No editable page"))
            if not loading:
                self.ed_loading_thumb.hide()
                if not waiting_batch:
                    self.title.setText(self._tr("选择配对页预览，或打开工程", "Preview a pair or open a project"))
        self.ed_zoom_label.setText(f"{round(self.canvas.zoom * 100)}%")
        self.title.setToolTip(self.title.text())
        self._sync_ed_pills(doc)
        self._sync_ed_controls()
        self._sync_ed_queue(doc)

    def apply_editor_palette(self, palette: Palette) -> None:
        self._ed_pal = palette
        self.editor_card.setStyleSheet(
            f"QFrame#card {{ background-color: {palette.bg_panel}; border: 1px solid {palette.border}; border-radius: 12px; }}"
        )
        self.ed_toolbar.setStyleSheet(
            f"QFrame#editorToolbar {{ background-color: {palette.bg_chrome}; border: none; "
            f"border-bottom: 1px solid {palette.border}; border-top-left-radius: 12px; border-top-right-radius: 12px; }}"
            f"QFrame#editorToolbar QPushButton {{ background-color: {palette.bg_hover}; color: {palette.text_main}; "
            f"border: 1px solid transparent; border-radius: 6px; padding: 4px 10px; }}"
            f"QFrame#editorToolbar QPushButton:hover {{ border-color: {palette.border}; }}"
            f'QFrame#editorToolbar QPushButton[variant="primary"], QFrame#editorToolbar QPushButton[active="true"] '
            f"{{ background-color: {palette.primary}; color: {palette.accent_text}; border: 1px solid {palette.accent}; font-weight: 600; }}"
            f'QFrame#editorToolbar QPushButton[variant="primary"]:hover, QFrame#editorToolbar QPushButton[active="true"]:hover '
            f"{{ background-color: {palette.accent_hover}; border-color: {palette.accent_hover}; }}"
            f'QFrame#editorToolbar QPushButton[variant="compact"] {{ background-color: {palette.bg_panel}; '
            f"color: {palette.text_main}; border: 1px solid {palette.border}; border-radius: 6px; padding: 4px 7px; }}"
        )
        self.ed_well.setStyleSheet(
            f"QFrame#editorWell {{ background-color: {palette.bg_input}; border: none; }}"
            f'QFrame#editorWell QPushButton[variant="ghost"] {{ padding: 0px 4px; border-radius: 4px; }}'
        )
        self.ed_queue_pane.setStyleSheet(
            f"QFrame#editorQueuePane {{ background-color: {palette.bg_card}; border: none; "
            f"border-left: 1px solid {palette.border}; border-bottom-right-radius: 12px; }}"
        )
        self.ed_queue_header.setStyleSheet(
            f"QFrame#editorQueueHeader {{ background-color: {palette.bg_card}; border: none; border-bottom: 1px solid {palette.border}; }}"
        )
        self.editor_queue_view.setStyleSheet(
            f"QListView {{ background-color: {palette.bg_card}; border: none; outline: 0; }}"
        )
        self.ed_main_title.setStyleSheet(f"color: {palette.accent_text_fg}; background: transparent;")
        self.ed_ref_title.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        self.ed_empty_label.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        self.ed_zoom_label.setStyleSheet(
            f"color: {palette.text_main}; font-family: 'Consolas', 'Menlo', monospace; background: transparent;"
        )
        self.canvas.set_bg_color(QColor(palette.bg_input))
        self.ref_canvas.set_bg_color(QColor(palette.bg_input))
        for widget in (self.ed_unsaved_pill, self.ed_saving_pill, self.ed_failed_pill, self.ed_readonly_pill,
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

    def _save_as_checked(self) -> bool:
        doc = self.canvas.doc
        if not doc:
            return False
        initial = self.path_cache.dialog_file_target(
            self.path_cache.mrp_start_dir(self.paths[2].text().strip()), doc.raw.display_name + ".mrp"
        )
        name = QFileDialog.getSaveFileName(self, "New MRP", initial, "MRP (*.mrp)")[0]
        if not name:
            return False
        self.path_cache.remember_file("last_mrp_dir", name)
        target = Path(name).with_suffix(".mrp")
        # The save worker checks for conflicts atomically after writing recovery.
        self.saves.submit(doc, target)
        self.sync_editor_chrome()
        return True

    def save_as(self):
        self._save_as_checked()

    def recover(self):
        name = QFileDialog.getOpenFileName(self, "Recovery", str(self.saves.folder), "MRP (*.mrp)")[0]
        if name:
            self.reopen(Path(name))

    def stash(self):
        doc = self.canvas.doc
        if doc and doc.dirty:
            self.saves.submit(doc)
            self.say("编辑已排队保存 · 从恢复打开副本 / Recovery queued")
            self.sync_editor_chrome()

    def resolve_failed_save(self):
        key, item = next(iter(self.saves.failed.items()))
        tr = self.trx
        box = QMessageBox(self)
        box.setWindowTitle("MRP")
        box.setText(tr("保存失败", "Save failed") + f" · {item.raw.display_name} v{key[1]}")
        archived = item.journaled and item.recovery.is_file()
        if archived:
            box.setInformativeText(str(item.recovery))
        role = QMessageBox.ButtonRole
        retry = box.addButton(tr("重试", "Retry"), role.ActionRole)
        save = box.addButton(tr("另存为", "Save as"), role.ActionRole)
        label = tr("保留恢复副本并继续退出", "Keep recovery and close") if archived else tr(
            "放弃未保存的版本", "Discard unsaved revision")
        dismiss = box.addButton(label, role.DestructiveRole)
        box.setDefaultButton(box.addButton(QMessageBox.StandardButton.Cancel))
        box.exec()
        chosen = box.clickedButton()
        if chosen is retry:
            self.saves.retry()
        elif chosen is save:
            initial = self.path_cache.dialog_file_target(
                self.path_cache.mrp_start_dir(self.paths[2].text().strip()), item.raw.display_name + ".mrp"
            )
            name = QFileDialog.getSaveFileName(self, "MRP", initial, "MRP (*.mrp)")[0]
            if name:
                self.path_cache.remember_file("last_mrp_dir", name)
                try:
                    self.saves.redirect(key, Path(name).with_suffix(".mrp"))
                except OSError as exc:
                    self.say(str(exc))
        elif chosen is dismiss:
            return self.dismiss_failed_save(key, item, archived)
        return False

    def dismiss_failed_save(self, key, item, archived):
        if not archived:
            prompt = self.trx("此版本没有恢复副本，确定放弃？", "No recovery copy exists. Discard this revision?")
            if QMessageBox.question(self, "MRP", prompt, defaultButton=QMessageBox.StandardButton.No
                                    ) != QMessageBox.StandardButton.Yes:
                return False
        elif not item.recovery.is_file():
            return False
        del self.saves.failed[key]
        log("warning", "save_dismissed", version=key[1], recovery=archived)
        doc = item.owner()
        if doc and archived:
            doc.confirm(key[1])
        if doc and not archived and self.canvas.doc is doc and doc.version == key[1] and not doc.before:
            self.canvas.attach(None)
        return not self.saves.failed

    def leave(self):
        self.saves.poll(self.say)
        if self.saves.pending:
            self.say("正在保存，完成后请再次关闭 / Saving · close again when complete")
            return False
        if self.saves.failed and not self.resolve_failed_save():
            return False
        if self.canvas.doc and self.canvas.doc.dirty:
            self.stash()
            self.say("正在保存，完成后请再次关闭 / Saving · close again when complete")
            return False
        if self.tasks.current or self.queue:
            if QMessageBox.question(self, "Manga Remake", "取消剩余任务并退出？ / Cancel remaining tasks?") != QMessageBox.StandardButton.Yes:
                return False
            self.queue.clear()
            self.tasks.cancel()
        self.saves.pool.shutdown(wait=False)
        return True
