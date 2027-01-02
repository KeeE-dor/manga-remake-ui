"""ConfigV2 field bindings, 4-tab Rust-parity settings page, and desktop preferences."""
from __future__ import annotations

from dataclasses import replace
from enum import Enum
from typing import Callable

from PyQt6.QtCore import QEvent, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QBoxLayout,
    QSizePolicy,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..domain import config as schema
from ..storage.files import config_dict
from .anim import AnimationDriver, TooltipController
from .theme import ACCENT_PRESETS, DARK_PALETTE, MONO_FONT, Palette, get_palette
from .status_bar import _ElidedLabel
from .widgets import (
    AnimatedComboBox,
    SegmentedControl,
    SettingCard,
    SettingSlider,
    StatusPill,
    StepperControl,
    SubTabBar,
    ToggleSwitch,
)

Translator = Callable[[str, str], str]

GROUPS = {
    "matching": (
        "匹配 · 需重新配对",
        "Matching · match again",
        {
            "raw_recursive": "递归底图",
            "top_recursive": "递归顶图",
            "matcher_id": "特征模型",
            "use_hungarian_matching": "一对一匹配",
        },
    ),
    "align": (
        "对齐及预处理 · 重算对齐",
        "Alignment · recompute alignment",
        {
            "algorithm_id": "对齐方法",
            "local_alignment": "局部对齐校正",
            "align_review_mae_threshold": "复核 MAE 阈值",
            "roma_warp_mode": "变形方式",
            "roma_nonrigid_strength": "非刚性强度",
            "align_resample_filter": "重采样",
            "top_tone_match": "色调匹配",
            "top_denoise": "图像去噪",
            "top_sharpen": "锐化",
        },
    ),
    "mask": (
        "蒙版 · 重新分割",
        "Mask · recompute segmentation",
        {
            "model_id": "生成方式",
            "mask_coverage": "覆盖范围",
            "apex_zoom_recheck": "局部放大复检",
            "mask_expand_px": "扩边像素",
            "small_text_enhancement": "小字增强检测",
            "tiled_inference": "小图也分块",
            "tile_size": "块边长",
            "tile_overlap": "重叠",
            "roma_refine": "对齐细化",
        },
    ),
    "output": (
        "输出 · 重新导出",
        "Output · export again",
        {
            "exporter_id": "导出方式",
            "output_format": "图像格式",
            "jpeg_quality": "JPEG 质量",
            "png_compress_level": "PNG 压缩",
            "conflict_policy": "冲突偏好（覆盖仍需确认）",
            "overwrite_existing_remake": "覆盖同名文件",
        },
    ),
    "resource": (
        "设备 · 重建推理会话",
        "Device · reload sessions",
        {
            "use_gpu_directml": "使用 GPU 加速",
            "koharu_light": "轻量版面检测",
            "koharu_percent": "检测比例",
        },
    ),
}

OPTIONS = dict(
    matcher_id=schema.SUPPORTED_MATCHER_IDS,
    algorithm_id=schema.SUPPORTED_ALIGN_IDS,
    model_id=schema.SUPPORTED_MASK_IDS,
    exporter_id=schema.SUPPORTED_EXPORTER_IDS,
)

EDITOR_KEYS = (
    ("undo", "撤销", "Undo", "Ctrl+Z", "撤销上一笔。"),
    ("redo", "重做", "Redo", "Ctrl+Y", "恢复刚撤销的笔画。"),
    ("save_as", "工程另存为", "Save MRP as", "Ctrl+Shift+S", "另存为新的 MRP 文件。"),
    ("swap_ink", "切换画笔黑白", "Swap brush white/black", "X", "在涂白（显示顶图）和涂黑（显示底图）之间一键切换。"),
    ("smaller", "缩小画笔", "Smaller brush", "[", ""),
    ("larger", "放大画笔", "Larger brush", "]", ""),
    ("overlay", "显示或隐藏蒙版", "Mask overlay", "\\", "红色区域表示蒙版范围。"),
    ("fit", "适应窗口", "Reset view", "0", "让整页居中显示。"),
)
_SHORTCUT_DEFAULTS = EDITOR_KEYS
_FIXED_SHORTCUTS = (
    ("Space", "切换三图（仅编辑页）", "Cycle three images (editor only)"),
    ("← / → / ↑ / ↓", "上一页 / 下一页", "Previous / Next page"),
    ("Esc", "返回重嵌页", "Back to matching"),
)

_ENUM_CN_LABELS: dict[tuple[type[Enum], Enum], str] = {
    (schema.RomaWarpMode, schema.RomaWarpMode.AUTO): "自动",
    (schema.RomaWarpMode, schema.RomaWarpMode.GLOBAL_HOMOGRAPHY): "整页透视变换",
    (schema.RomaWarpMode, schema.RomaWarpMode.PANEL_AFFINE): "按分格变形",
    (schema.RomaWarpMode, schema.RomaWarpMode.SMOOTH_NON_RIGID): "局部变形",
    (schema.NonRigidStrength, schema.NonRigidStrength.GENTLE): "柔和",
    (schema.NonRigidStrength, schema.NonRigidStrength.BALANCED): "均衡",
    (schema.NonRigidStrength, schema.NonRigidStrength.TIGHT): "紧贴",
    (schema.AlignResampleFilter, schema.AlignResampleFilter.LANCZOS4): "Lanczos4（锐利）",
    (schema.AlignResampleFilter, schema.AlignResampleFilter.CUBIC): "Bicubic（平滑）",
    (schema.TopToneMatchMode, schema.TopToneMatchMode.OFF): "关闭",
    (schema.TopToneMatchMode, schema.TopToneMatchMode.AUTO): "自动",
    (schema.TopToneMatchMode, schema.TopToneMatchMode.GENTLE): "轻度",
    (schema.TopToneMatchMode, schema.TopToneMatchMode.STRONG): "强",
    (schema.TopDenoiseLevel, schema.TopDenoiseLevel.OFF): "关闭",
    (schema.TopDenoiseLevel, schema.TopDenoiseLevel.AUTO): "自动",
    (schema.TopDenoiseLevel, schema.TopDenoiseLevel.LIGHT): "轻度",
    (schema.TopDenoiseLevel, schema.TopDenoiseLevel.MEDIUM): "中度",
    (schema.TopDenoiseLevel, schema.TopDenoiseLevel.STRONG): "强",
    (schema.TopSharpenLevel, schema.TopSharpenLevel.OFF): "关闭",
    (schema.TopSharpenLevel, schema.TopSharpenLevel.LIGHT): "轻度",
    (schema.TopSharpenLevel, schema.TopSharpenLevel.MEDIUM): "中度",
    (schema.TopSharpenLevel, schema.TopSharpenLevel.STRONG): "强",
    (schema.MaskExpandLevel, schema.MaskExpandLevel.COMPACT): "紧凑",
    (schema.MaskExpandLevel, schema.MaskExpandLevel.STANDARD): "标准",
    (schema.MaskExpandLevel, schema.MaskExpandLevel.WIDE): "宽松",
    (schema.MaskCoverageMode, schema.MaskCoverageMode.TEXT_ONLY): "仅覆盖文字",
    (schema.MaskCoverageMode, schema.MaskCoverageMode.PLAIN_BUBBLE): "覆盖整个纯色气泡",
    (schema.OutputFormat, schema.OutputFormat.PNG): "PNG",
    (schema.OutputFormat, schema.OutputFormat.JPG): "JPEG",
    (schema.OutputFormat, schema.OutputFormat.WEBP): "WebP",
    (schema.ConflictPolicy, schema.ConflictPolicy.FAIL_ON_CONFLICT): "遇冲突中断",
    (schema.ConflictPolicy, schema.ConflictPolicy.SAVE_NEW_VERSION): "另存新版本",
    (schema.ConflictPolicy, schema.ConflictPolicy.OVERWRITE): "覆盖前确认",
}


class ChoiceBox(AnimatedComboBox):
    """Settings dropdown with animated 160 ms ease-out pull-out."""

    def wheelEvent(self, event) -> None:
        # Leave scrolling to the settings page or the open popup list.
        event.ignore()


_MOUSE_BUTTON_NAMES = {
    Qt.MouseButton.BackButton: "MouseBack",
    Qt.MouseButton.ForwardButton: "MouseForward",
}
_MOUSE_TOKENS = frozenset(_MOUSE_BUTTON_NAMES.values())
_MODIFIER_KEYS = frozenset({
    Qt.Key.Key_Control,
    Qt.Key.Key_Shift,
    Qt.Key.Key_Alt,
    Qt.Key.Key_Meta,
    Qt.Key.Key_AltGr,
})


def format_mouse_shortcut(button: Qt.MouseButton, modifiers: Qt.KeyboardModifier) -> str:
    name = _MOUSE_BUTTON_NAMES.get(button)
    if not name:
        return ""
    parts: list[str] = []
    if modifiers & Qt.KeyboardModifier.ControlModifier:
        parts.append("Ctrl")
    if modifiers & Qt.KeyboardModifier.ShiftModifier:
        parts.append("Shift")
    if modifiers & Qt.KeyboardModifier.AltModifier:
        parts.append("Alt")
    parts.append(name)
    return "+".join(parts)


def normalize_mouse_shortcut(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    tokens = [part.strip() for part in raw.split("+") if part.strip()]
    if not tokens:
        return ""
    btn_map = {name.lower(): name for name in _MOUSE_TOKENS}
    btn = btn_map.get(tokens[-1].lower())
    if not btn:
        return ""
    mod_set = {tok.lower() for tok in tokens[:-1]}
    parts = [label for key, label in (("ctrl", "Ctrl"), ("shift", "Shift"), ("alt", "Alt")) if key in mod_set]
    parts.append(btn)
    return "+".join(parts)


def is_mouse_shortcut(text: str) -> bool:
    return bool(normalize_mouse_shortcut(text))


class ShortcutEdit(QKeySequenceEdit):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mouse_binding = ""
        self._line_edit = self.findChild(QLineEdit)
        if self._line_edit is not None:
            self._line_edit.installEventFilter(self)
        self.keySequenceChanged.connect(self._on_seq_changed)

    def _sync_mouse_text(self) -> None:
        if self._mouse_binding and self._line_edit is not None and self._line_edit.text() != self._mouse_binding:
            self._line_edit.setText(self._mouse_binding)

    def _on_seq_changed(self, seq: QKeySequence) -> None:
        if not seq.isEmpty():
            self._mouse_binding = ""
        elif self._mouse_binding:
            self._sync_mouse_text()

    def binding(self) -> str:
        return self._mouse_binding or self.keySequence().toString()

    def set_binding(self, spec: str) -> None:
        mouse = normalize_mouse_shortcut(spec)
        if mouse:
            self._mouse_binding = mouse
            super().setKeySequence(QKeySequence())
            self._sync_mouse_text()
            self.keySequenceChanged.emit(QKeySequence())
        else:
            self._mouse_binding = ""
            super().setKeySequence(QKeySequence(spec or ""))

    def _capture_mouse(self, event) -> bool:
        spec = format_mouse_shortcut(event.button(), event.modifiers())
        if not spec:
            return False
        self.set_binding(spec)
        self.clearFocus()
        event.accept()
        return True

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._capture_mouse(event):
            return
        super().mousePressEvent(event)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self._line_edit:
            etype = event.type()
            if etype == QEvent.Type.MouseButtonPress and self._capture_mouse(event):
                return True
            if etype in (QEvent.Type.FocusOut, QEvent.Type.FocusIn, QEvent.Type.Paint):
                self._sync_mouse_text()
        return super().eventFilter(obj, event)

    def focusOutEvent(self, event) -> None:  # noqa: N802
        super().focusOutEvent(event)
        self._sync_mouse_text()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.clearFocus()
            event.accept()
            return
        if event.key() not in _MODIFIER_KEYS:
            self._mouse_binding = ""
        super().keyPressEvent(event)


def _accent_swatch_icon(color_hex: str) -> QIcon:
    pix = QPixmap(14, 14)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color_hex))
    painter.drawEllipse(2, 2, 10, 10)
    painter.end()
    return QIcon(pix)


def combo(items, value) -> QComboBox:
    box = ChoiceBox()
    box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    for item in items:
        if len(item) == 3:
            label, data, icon = item
            box.addItem(icon, label, data)
        else:
            label, data = item
            box.addItem(label, data)
    box.setCurrentIndex(max(0, box.findData(value)))
    return box


def _option_label(alg_id: str, tr: Translator | None) -> str:
    en = {
        schema.AlgorithmId.MASK_HYBRID_TEXT_BUBBLE: "Smart (Legacy)",
        schema.AlgorithmId.MASK_APEX_D1: "Smart (apexD1)",
        schema.AlgorithmId.MASK_BLANK_PROJECT: "Blank Mask",
        schema.AlgorithmId.MASK_FULL_TOP: "Full Top",
    }.get(alg_id, alg_id.split(".")[-1].replace("_", " ").title())
    cn = {
        schema.AlgorithmId.MASK_HYBRID_TEXT_BUBBLE: "智能识别（原版）",
        schema.AlgorithmId.MASK_APEX_D1: "智能识别（apexD1 新版）",
        schema.AlgorithmId.MASK_BLANK_PROJECT: "空白蒙版",
        schema.AlgorithmId.MASK_FULL_TOP: "完全覆盖",
    }.get(alg_id, schema.UI_LABELS.get(alg_id, en))
    return tr(cn, en) if tr else cn


def _enum_label(member: Enum, tr: Translator | None) -> str:
    en = member.name.replace("_", " ").title()
    cn = _ENUM_CN_LABELS.get((type(member), member), en)
    return tr(cn, en) if tr else en


class _DetectionScale(SettingSlider):
    def _on_track(self, raw):
        snapped = round(raw / 5) * 5
        if snapped != raw:
            self.setValue(snapped)
        super()._on_track(snapped)


def control(key: str, value, palette: Palette | None = None, tr: Translator | None = None) -> QWidget:
    pal = palette or DARK_PALETTE
    if key == "koharu_percent":
        field = _DetectionScale(pal, unit="%")
        values = schema.KOHARU_PERCENTAGES
        field.setRange(values[0], values[-1])
        field.setSingleStep(values.step)
        field.setValue(value)
        return field
    if key in OPTIONS:
        if key == "model_id":
            ids = (schema.AlgorithmId.MASK_HYBRID_TEXT_BUBBLE,
                   schema.AlgorithmId.MASK_APEX_D1,
                   schema.AlgorithmId.MASK_BLANK_PROJECT, schema.AlgorithmId.MASK_FULL_TOP)
        else:
            ids = sorted(OPTIONS[key])
        return combo([(_option_label(i, tr), i) for i in ids], value)
    if isinstance(value, Enum):
        return combo([(_enum_label(i, tr), i.value) for i in type(value)], value.value)
    if isinstance(value, bool):
        field = ToggleSwitch(pal)
        field.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        field.setChecked(value)
        return field
    if key in ("jpeg_quality", "png_compress_level"):
        field = SettingSlider(pal, float_mode=False)
        field.setRange(1 if key == "jpeg_quality" else 0, 100 if key == "jpeg_quality" else 9)
        field.setSingleStep(1)
        field.setValue(int(value))
        return field
    if isinstance(value, float):
        field = StepperControl(pal, float_mode=True)
        field.setMinimumHeight(38)
        field.setMinimumWidth(164)
        if key == "align_review_mae_threshold":
            field.setDecimals(1)
            field.setRange(5.0, 80.0)
            field.setSingleStep(1.0)
        else:
            field.setDecimals(4)
            field.setRange(0.0, 10000.0)
            field.setSingleStep(1.0)
        field.setValue(value)
        return field
    field = StepperControl(pal, float_mode=False)
    field.setMinimumHeight(38)
    field.setMinimumWidth(164)
    field.setRange({"tile_size": 64}.get(key, 0), 65536)
    if key == "mask_expand_px":
        field.setRange(-64, 64)
    field.setValue(value)
    return field


def read(field):
    if isinstance(field, (QComboBox, SegmentedControl)):
        return field.currentData()
    if isinstance(field, QCheckBox):
        return field.isChecked()
    if isinstance(field, ShortcutEdit):
        return field.binding()
    if isinstance(field, QKeySequenceEdit):
        return field.keySequence().toString()
    return field.value()


class _CenteredScrollArea(QScrollArea):
    """Scroll area that horizontally centers its content up to max_width."""

    def __init__(self, body: QWidget, *, max_width: int = 860, side_margin: int = 28, parent: QWidget | None = None):
        super().__init__(parent)
        self._body = body
        self._max_width = max_width
        self._side_margin = side_margin
        self._container = QWidget(self)
        outer = QHBoxLayout(self._container)
        outer.setContentsMargins(side_margin, 0, side_margin, 0)
        outer.setSpacing(0)
        outer.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        outer.addWidget(body)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidget(self._container)

    def _sync_body_width(self) -> None:
        avail = max(320, self.viewport().width() - self._side_margin * 2)
        target = min(self._max_width, avail)
        if self._body.width() != target or self._body.minimumWidth() != target:
            self._body.setFixedWidth(target)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._sync_body_width()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._sync_body_width()


def _normalize_mask_mode(cfg):
    """Represent legacy manual overrides through the mask model selector."""
    if not cfg.mask.manual_mode:
        return cfg
    mask = replace(cfg.mask, model_id=schema.AlgorithmId.MASK_BLANK_PROJECT, manual_mode=False)
    return replace(cfg, mask=mask)


class Controls(QWidget):
    """4-tab settings workbench matching Rust v1.1.0 while preserving ConfigV2 bindings."""

    importRequested = pyqtSignal()
    resetRequested = pyqtSignal()
    themePreviewRequested = pyqtSignal(str, str)
    openLogsRequested = pyqtSignal()
    clearCacheRequested = pyqtSignal()
    pickOutputRequested = pyqtSignal()
    savePlanRequested = pyqtSignal()
    openMrpRequested = pyqtSignal()

    def __init__(
        self,
        cfg,
        ui: dict,
        tr: Translator,
        palette: Palette | None = None,
        *,
        logs_dir: str = "",
        output_dir: str = "",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.cfg = _normalize_mask_mode(cfg)
        self._tr = tr
        self._palette = palette or get_palette(ui.get("theme", "dark"), ui.get("color"))
        self.fields: dict[tuple[str, str], QWidget] = {}
        self.desktop: dict[str, QWidget] = {}
        self._cards: list[SettingCard] = []
        self._field_rows: dict[QWidget, QWidget] = {}
        self._scroll_areas: list[QScrollArea] = []
        self._section_labels: list[QLabel] = []
        self._shortcut_pills: list[StatusPill] = []
        self._muted_labels: list[QLabel] = []

        self._init_config_fields()

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self._header_frame, self.header = self._build_header(tr)
        root.addWidget(self._header_frame)
        self.validation = QLabel()
        self.validation.setWordWrap(True)
        self.validation.hide()
        root.addWidget(self.validation)

        self.stack = QStackedWidget(self)
        self.stack.addWidget(self._wrap_scroll(self._build_general_tab(tr, ui, logs_dir)))
        self.stack.addWidget(self._wrap_scroll(self._build_matching_tab(tr)))
        self.stack.addWidget(self._wrap_scroll(self._build_align_tab(tr)))
        self.stack.addWidget(self._wrap_scroll(self._build_mask_tab(tr)))
        self.stack.addWidget(self._wrap_scroll(self._build_export_tab(tr, output_dir)))
        self.stack.addWidget(self._wrap_scroll(self._build_shortcuts_tab(tr, ui)))
        root.addWidget(self.stack, 1)

        self.tab_bar.currentChanged.connect(self.stack.setCurrentIndex)
        self._bind_dependent_states()
        self._sync_dependent_states()
        self.apply_palette(self._palette)

    def _init_config_fields(self) -> None:
        for section, (_cn, _en, names) in GROUPS.items():
            section_cfg = getattr(self.cfg, section)
            for key in names:
                self.fields[section, key] = control(
                    key, getattr(section_cfg, key), self._palette, self._tr
                )
        size = self.fields["mask", "tile_size"]
        size.valueChanged.connect(self._limit_overlap)
        self._limit_overlap(size.value())
        # Keep legacy configuration bindings, without exposing obsolete controls.
        for key in ("small_text_enhancement", "tiled_inference", "tile_size", "tile_overlap"):
            self.fields["mask", key].setParent(self)
            self.fields["mask", key].hide()
        conflict_field = self.fields["output", "conflict_policy"]
        conflict_field.setParent(self)
        conflict_field.hide()

    def _limit_overlap(self, size):
        self.fields["mask", "tile_overlap"].setRange(0, max(0, int(size) // 2 - 1))

    def _build_header(self, tr: Translator) -> tuple[QFrame, QHBoxLayout]:
        frame = QFrame(self)
        frame.setObjectName("settingsHeader")
        bar = QHBoxLayout(frame)
        bar.setContentsMargins(24, 12, 24, 0)
        bar.setSpacing(12)

        self.tab_bar = SubTabBar(self._palette, frame, show_bottom_line=False)
        for cn, en in (
            ("通用", "General"),
            ("匹配", "Matching"),
            ("对齐", "Alignment"),
            ("蒙版", "Mask"),
            ("导出", "Export"),
            ("快捷键", "Shortcuts"),
        ):
            self.tab_bar.add_tab(tr(cn, en))

        self.import_btn = QPushButton(tr("导入设置", "Import settings"), frame)
        self.import_btn.setProperty("variant", "ghost")
        self.import_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.import_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_btn.clicked.connect(self.importRequested.emit)
        self.reset_btn = QPushButton(tr("重置", "Reset"), frame)
        self.reset_btn.setProperty("variant", "ghost")
        self.reset_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_btn.setToolTip(tr("恢复默认设置，保留当前文件夹。", "Restore default settings, keeping current folders."))
        self.reset_btn.clicked.connect(self.resetRequested.emit)


        bar.addWidget(self.tab_bar, 1)
        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 10)
        actions.setSpacing(8)
        actions.addStretch()
        actions.addWidget(self.import_btn)
        actions.addWidget(self.reset_btn)
        bar.addLayout(actions)
        return frame, bar

    def resizeEvent(self, event):
        super().resizeEvent(event)
        direction = QBoxLayout.Direction
        self.header.setDirection(direction.TopToBottom if self.width() < 780 else direction.LeftToRight)

    def _wrap_scroll(self, body: QWidget) -> QScrollArea:
        area = _CenteredScrollArea(body, max_width=860, side_margin=28, parent=self)
        self._scroll_areas.append(area)
        return area

    def bind_animation(self, driver: AnimationDriver, tooltips: TooltipController) -> None:
        self.tab_bar.bind_driver(driver)
        for card_idx, card in enumerate(self._cards):
            for row_idx, row in enumerate(card._rows):
                if row._title.toolTip().strip():
                    tooltips.register(row._title, f"setting_{card_idx}_{row_idx}")
        for name, widget in (("logs_path", self.logs_path_label), ("output_dir", self.output_dir_label)):
            tooltips.register(widget, f"setting_{name}")
        for area in self._scroll_areas:
            area.verticalScrollBar().valueChanged.connect(tooltips.cancel)
            area.verticalScrollBar().valueChanged.connect(driver.close_active_dropdown)

    def _make_page_layout(
        self,
        hero_title: str,
        hero_subtitle: str = "",
        *,
        action: QWidget | None = None,
    ) -> tuple[QWidget, QVBoxLayout]:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 26, 0, 72)
        layout.setSpacing(24)

        hero_row = QHBoxLayout()
        hero_row.setContentsMargins(0, 0, 0, 4)
        hero_row.setSpacing(16)
        hero_text = QVBoxLayout()
        hero_text.setContentsMargins(0, 0, 0, 0)
        hero_text.setSpacing(6)
        title_lbl = QLabel(hero_title, page)
        title_lbl.setObjectName("settingsHeroTitle")
        hero_text.addWidget(title_lbl)
        if hero_subtitle:
            sub_lbl = QLabel(hero_subtitle, page)
            sub_lbl.setObjectName("settingsHeroSub")
            sub_lbl.setWordWrap(True)
            hero_text.addWidget(sub_lbl)
        hero_row.addLayout(hero_text, 1)
        if action is not None:
            hero_row.addWidget(action, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(hero_row)
        return page, layout

    def _add_group(
        self,
        layout: QVBoxLayout,
        title: str,
        rows: list[tuple[str, QWidget, str]],
    ) -> SettingCard:
        group = QVBoxLayout()
        group.setSpacing(10)
        heading = QLabel(title, self)
        heading.setObjectName("settingsGroupTitle")
        self._section_labels.append(heading)
        group.addWidget(heading)

        card = SettingCard(self._palette, self, spacious=True)
        for row_title, widget, tooltip in rows:
            row = card.add_row(row_title, widget, tooltip)
            self._field_rows[widget] = row
        self._cards.append(card)
        group.addWidget(card)
        layout.addLayout(group)
        return card

    def _set_field_enabled(self, field: QWidget, enabled: bool) -> None:
        row = self._field_rows.get(field)
        if row is not None:
            row.setEnabled(enabled)
        else:
            field.setEnabled(enabled)

    def _bind_dependent_states(self) -> None:
        for key in ("use_gpu_directml", "koharu_light"):
            self.fields["resource", key].toggled.connect(self._sync_dependent_states)
        self.fields["mask", "model_id"].currentIndexChanged.connect(self._sync_dependent_states)
        self.fields["mask", "roma_refine"].toggled.connect(self._sync_dependent_states)
        self.fields["mask", "small_text_enhancement"].toggled.connect(self._sync_dependent_states)
        self.fields["mask", "tiled_inference"].toggled.connect(self._sync_dependent_states)
        self.fields["output", "output_format"].currentIndexChanged.connect(self._sync_dependent_states)

    def _sync_dependent_states(self, *_args) -> None:

        roma_on = bool(read(self.fields["mask", "roma_refine"]))
        self._set_field_enabled(self.fields["align", "roma_warp_mode"], roma_on)
        self._set_field_enabled(self.fields["align", "roma_nonrigid_strength"], roma_on)

        mask_model = str(read(self.fields["mask", "model_id"]) or "")
        is_legacy_mask = mask_model == schema.AlgorithmId.MASK_HYBRID_TEXT_BUBBLE
        is_apex_mask = mask_model == schema.AlgorithmId.MASK_APEX_D1
        self._set_field_enabled(self.fields["mask", "mask_coverage"], is_legacy_mask)
        self._set_field_enabled(self.fields["mask", "apex_zoom_recheck"], is_apex_mask)
        self._set_field_enabled(self.fields["mask", "mask_expand_px"], is_legacy_mask or is_apex_mask)

        cpu_layout = not read(self.fields["resource", "use_gpu_directml"])
        light = self.fields["resource", "koharu_light"]
        self._set_field_enabled(light, cpu_layout)
        self._set_field_enabled(self.fields["resource", "koharu_percent"], cpu_layout and read(light))
        enhance = bool(read(self.fields["mask", "small_text_enhancement"]))
        self._set_field_enabled(self.fields["mask", "tiled_inference"], enhance)
        tiled_on = enhance and bool(read(self.fields["mask", "tiled_inference"]))
        self._set_field_enabled(self.fields["mask", "tile_size"], tiled_on)
        self._set_field_enabled(self.fields["mask", "tile_overlap"], tiled_on)

        fmt = str(read(self.fields["output", "output_format"]) or "").lower()
        self._set_field_enabled(self.fields["output", "jpeg_quality"], fmt == "jpg")
        self._set_field_enabled(self.fields["output", "png_compress_level"], fmt == "png")

    def _make_path_action_row(
        self, path_text: str, btn_text: str, signal: pyqtSignal
    ) -> tuple[QWidget, QLabel]:
        wrap = QWidget(self)
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)
        label = _ElidedLabel(wrap)
        label.setText(path_text)
        label.setToolTip(path_text)
        label.setMinimumWidth(48)
        wrap.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        label.setObjectName("subtle")
        self._muted_labels.append(label)
        btn = QPushButton(btn_text, wrap)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(signal.emit)
        row.addWidget(label, 1)
        row.addWidget(btn)
        return wrap, label

    def _emit_theme_preview(self) -> None:
        theme = str(read(self.desktop["theme"]) or "dark")
        color = str(read(self.desktop["color"]) or "blue")
        self.themePreviewRequested.emit(theme, color)

    def _build_general_tab(self, tr: Translator, ui: dict, logs_dir: str) -> QWidget:
        page, layout = self._make_page_layout(tr("通用", "General"))

        theme_box = SegmentedControl(
            [
                (tr("浅色", "Light"), "light", "sun"),
                (tr("深色", "Dark"), "dark", "moon"),
                (tr("跟随系统", "System"), "system", "monitor"),
            ],
            ui.get("theme", "dark"),
            self._palette,
            self,
        )
        lang_box = combo([("简体中文", "zh"), ("English", "en")], ui.get("language", "zh"))
        accent_mode = "dark" if self._palette.dark else "light"
        color_box = combo(
            [
                (tr("珊瑚粉", "Coral"), "coral", _accent_swatch_icon(ACCENT_PRESETS["coral"][accent_mode][0])),
                (tr("经典蓝", "Blue"), "blue", _accent_swatch_icon(ACCENT_PRESETS["blue"][accent_mode][0])),
                (tr("鸢尾紫", "Iris"), "iris", _accent_swatch_icon(ACCENT_PRESETS["iris"][accent_mode][0])),
                (tr("天青蓝", "Sky"), "sky", _accent_swatch_icon(ACCENT_PRESETS["sky"][accent_mode][0])),
                (tr("翡翠绿", "Jade"), "jade", _accent_swatch_icon(ACCENT_PRESETS["jade"][accent_mode][0])),
            ],
            ui.get("color", "blue" if ui.get("theme") == "light" else "coral"),
        )
        auto_save = ToggleSwitch(self._palette, self)
        auto_save.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        auto_save.setChecked(bool(ui.get("auto_save", True)))
        self.desktop["theme"] = theme_box
        self.desktop["auto_save"] = auto_save
        self.desktop["language"] = lang_box
        self.desktop["color"] = color_box
        theme_box.currentIndexChanged.connect(self._emit_theme_preview)
        color_box.currentIndexChanged.connect(self._emit_theme_preview)

        self._add_group(
            layout,
            tr("外观", "Interface"),
            [
                (tr("主题", "Theme"), theme_box, ""),
                (tr("界面语言", "Language"), lang_box, tr("重启后生效。", "Takes effect after restart.")),
                (tr("高亮颜色", "Accent color"), color_box, tr("用于按钮和选中项。", "Used for buttons and selected items.")),
            ],
        )
        self._add_group(
            layout,
            tr("编辑器", "Editor"),
            [
                (
                    tr("切页自动保存", "Auto-save on page switch"),
                    auto_save,
                    tr("在编辑器切换页面时自动保存当前页修改，关闭后切页前会先询问。", "Automatically save edits when switching pages in the editor. Ask first when off."),
                ),
            ],
        )

        self._field_rows[theme_box]._title.setToolTip(
            tr("选择“跟随系统”后，应用会随系统切换浅色和深色主题。", "Use your system’s light or dark theme.")
        )
        self._field_rows[lang_box]._title.setToolTip(
            tr("只更改菜单和提示的语言。", "Change the language of menus and messages.")
        )
        self._add_group(
            layout,
            tr("硬件加速", "Compute Device"),
            [
                (tr("使用 GPU 加速", "Use GPU acceleration"), self.fields["resource", "use_gpu_directml"],
                 tr("关闭后仅使用 CPU。", "Turn off to use only the CPU.")),
            ],
        )

        self._add_group(
            layout, tr("CPU 版面检测", "CPU layout detection"),
            [
                (tr("轻量版面检测", "Lightweight layout detection"), self.fields["resource", "koharu_light"],
                 tr("关闭 GPU 加速后可用。", "Available in CPU mode.")),
                (tr("检测比例", "Detection scale"), self.fields["resource", "koharu_percent"],
                 tr("按原图缩小，长边最多 1920 像素。比例过低可能漏掉小字。", "Up to 1920 px on the long edge. Lower scales may miss small text.")),
            ],
        )

        logs_row, self.logs_path_label = self._make_path_action_row(
            logs_dir or tr("默认日志目录", "Default logs directory"),
            tr("打开文件夹", "Open folder"),
            self.openLogsRequested,
        )
        clear_btn = QPushButton(tr("清理缓存", "Clear cache"), self)
        clear_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_btn.clicked.connect(self.clearCacheRequested.emit)
        self._add_group(
            layout,
            tr("日志与缓存", "Maintenance"),
            [
                (tr("日志文件夹", "Open logs folder"), logs_row, ""),
                (tr("本地缓存", "Local cache"), clear_btn, tr("清除缩略图、匹配特征和临时处理结果。", "Clear thumbnail and stage inference caches.")),
            ],
        )
        layout.addStretch(1)
        return page

    def _build_matching_tab(self, tr: Translator) -> QWidget:
        page, layout = self._make_page_layout(tr("匹配", "Matching"))
        self._add_group(
            layout,
            tr("扫描范围", "Scanning"),
            [
                (tr("扫描底图子文件夹", "Scan base subfolders"), self.fields["matching", "raw_recursive"], ""),
                (tr("扫描顶图子文件夹", "Scan translation subfolders"), self.fields["matching", "top_recursive"], ""),
            ],
        )
        self._add_group(
            layout,
            tr("按相似度匹配", "Page Matching"),
            [
                (tr("匹配模型", "Matcher model"), self.fields["matching", "matcher_id"], tr("根据画面内容判断两页是否相似。", "Visual backbone for page matching.")),
                (tr("一对一匹配", "One-to-one assignment"), self.fields["matching", "use_hungarian_matching"], tr("每张顶图最多匹配一张底图。", "Use Hungarian optimal 1-to-1 matching.")),
            ],
        )
        layout.addStretch(1)
        return page

    def _build_align_tab(self, tr: Translator) -> QWidget:
        page, layout = self._make_page_layout(tr("对齐", "Alignment"))
        self._add_group(
            layout,
            tr("对齐方式", "Geometric Alignment"),
            [
                (tr("初步对齐", "Pre-align mode"), self.fields["align", "algorithm_id"], tr("先让顶图和底图大致重合。", "Geometric pre-alignment transform.")),
                (tr("局部对齐校正", "Local alignment correction"), self.fields["align", "local_alignment"],
                 tr("初步对齐后，校正画面中的细微偏移。", "Correct small offsets after initial alignment.")),
                (tr("RoMa 精细对齐", "RoMa refine"), self.fields["mask", "roma_refine"],
                 tr("校正局部变形。纯 CPU 测试中每页多用约 9～18 秒。",
                    "Correct local distortion. Added about 9–18 seconds per page in CPU-only tests.")),
                (tr("变形方式", "Warp mode"), self.fields["align", "roma_warp_mode"], tr("可按整页、分格或局部调整顶图。", "Select global, panel-affine, or non-rigid warp.")),
                (tr("局部贴合强度", "Non-rigid strength"), self.fields["align", "roma_nonrigid_strength"], tr("强度越高，局部细节越贴近底图。", "Control local non-rigid warp tightness.")),
                (tr("对齐误差上限", "Review MAE threshold"), self.fields["align", "align_review_mae_threshold"], tr("平均绝对误差（MAE）超过此值时，提示复核。", "Flag pages for review above this MAE.")),
            ],
        )
        self._add_group(
            layout,
            tr("画面调整", "Image Adjustments"),
            [
                (tr("灰度匹配", "Tone match"), self.fields["align", "top_tone_match"], tr("让顶图的明暗接近底图，适用于黑白页。", "Match tonal distribution between top and base.")),
                (tr("图像去噪", "Image denoise"), self.fields["align", "top_denoise"],
                 tr("锐化前平滑顶图噪点。自动按平坦区域的噪声选择关闭、轻度或中度。", "Reduce noise before sharpening. Auto selects off, light or medium.")),
                (tr("文字锐化", "Text sharpen"), self.fields["align", "top_sharpen"], tr("让对齐后的文字边缘更清晰。", "Sharpen text edges after alignment resampling.")),
                (tr("插值方式", "Resample filter"), self.fields["align", "align_resample_filter"], tr("影响缩放和变形后的清晰度。", "Affects sharpness after resizing and warping.")),
            ],
        )
        layout.addStretch(1)
        return page

    def _build_mask_tab(self, tr: Translator) -> QWidget:
        page, layout = self._make_page_layout(
            tr("蒙版", "Mask"),
            tr("蒙版内使用顶图，其他区域保留底图。", "Configure text/bubble segmentation, expansion, and tiled inference."),
        )
        self._add_group(
            layout,
            tr("生成蒙版", "Segmentation"),
            [
                (tr("生成方式", "Mask model"), self.fields["mask", "model_id"], tr("可切换原版混合方案（旧 Koharu + CTD）或新版 apexD1 单模型方案。", "Switch between legacy hybrid (Koharu + CTD) and single-model apexD1.")),
                (tr("覆盖范围", "Bubble mask strategy"), self.fields["mask", "mask_coverage"], tr("仅原版方案生效：覆盖整个气泡时，也会替换气泡内的背景。", "Legacy mode only: text-only mask or full plain-bubble coverage.")),
                (tr("局部放大复检", "Local zoom recheck"), self.fields["mask", "apex_zoom_recheck"], tr("仅 apexD1 新版生效：对残差漏检区做局部放大复检（约多用 0.2 秒/页），默认关闭。", "apexD1 only: run residual-gated local zoom recheck (~0.2s/page extra); off by default.")),
                (tr("蒙版扩边（像素）", "Mask expansion (px)"), self.fields["mask", "mask_expand_px"], tr("在自动蒙版上调整：正数扩张，负数收缩，0 保持原样。收缩可能露出原文。", "Adjust automatic coverage: positive expands, negative shrinks, 0 preserves it. Shrinking may expose original text.")),
            ],
        )
        layout.addStretch(1)
        return page

    def _build_export_tab(self, tr: Translator, output_dir: str) -> QWidget:
        page, layout = self._make_page_layout(tr("导出", "Export"))
        self._add_group(
            layout,
            tr("文件格式", "Output Format"),
            [
                (tr("导出方式", "Export mode"), self.fields["output", "exporter_id"], ""),
                (tr("图片格式", "Image format"), self.fields["output", "output_format"], tr("用于导出的图片和预览图。", "Image encoding format.")),
                (tr("JPEG 质量", "JPEG quality"), self.fields["output", "jpeg_quality"], tr("数值越高，画质越好，文件通常也越大。", "JPEG quality (1-100).")),
                (tr("PNG 压缩级别", "PNG compression"), self.fields["output", "png_compress_level"], tr("压缩越强，保存越慢。画质不变。", "PNG lossless compression level (0-9).")),
                (
                    tr("覆盖同名文件", "Overwrite existing files"),
                    self.fields["output", "overwrite_existing_remake"],
                    tr(
                        "关闭后，批量导出会跳过同名文件。",
                        "Overwrite existing output files when enabled; skip them when disabled.",
                    ),
                ),
            ],
        )

        # Retain the sidebar synchronization target without a duplicate settings row.
        self.output_dir_label = QLabel(output_dir, self)
        self.output_dir_label.hide()
        layout.addStretch(1)
        return page

    def _build_shortcuts_tab(self, tr: Translator, ui: dict) -> QWidget:
        reset_all_btn = QPushButton(tr("恢复默认", "Reset defaults"), self)
        reset_all_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        reset_all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        reset_all_btn.clicked.connect(self._reset_all_shortcuts)
        page, layout = self._make_page_layout(
            tr("快捷键", "Shortcuts"),
            tr(
                "点击输入框，再按下快捷键或鼠标侧键。按 Esc 取消。",
                "Click to record (supports MouseBack / MouseForward), Esc to cancel · Arrow keys and Esc are fixed.",
            ),
            action=reset_all_btn,
        )

        editable_rows: list[tuple[str, QWidget, str]] = []
        for key, cn, en, default, tip_cn in _SHORTCUT_DEFAULTS:
            edit = ShortcutEdit(self)
            edit.setMinimumWidth(140)
            edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            edit.setMaximumSequenceLength(1)
            edit.set_binding(str(ui.get(key, default) or default))
            edit.keySequenceChanged.connect(self._check_shortcuts)
            self.desktop[key] = edit

            wrap = QWidget(self)
            wrap.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            row = QHBoxLayout(wrap)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(10)
            reset_btn = QPushButton(tr("重置", "Reset"), wrap)
            reset_btn.setProperty("variant", "compact")
            reset_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            reset_btn.clicked.connect(
                lambda _checked=False, k=key, d=default: self.desktop[k].set_binding(d)
            )
            row.addWidget(edit, 1)
            row.addWidget(reset_btn)
            editable_rows.append((tr(cn, en), wrap, tr(tip_cn, en)))

        self._add_group(layout, tr("编辑器", "Editor"), editable_rows)

        fixed_rows: list[tuple[str, QWidget, str]] = []
        for seq_text, cn, en in _FIXED_SHORTCUTS:
            pill = StatusPill(seq_text, "neutral", self._palette, self)
            pill.setStyleSheet(f"{pill.styleSheet()} font-family: {MONO_FONT};")
            self._shortcut_pills.append(pill)
            fixed_rows.append((tr(cn, en), pill, ""))
        self._add_group(layout, tr("固定快捷键", "Fixed"), fixed_rows)

        layout.addStretch(1)
        return page

    def _check_shortcuts(self):
        keys = [read(self.desktop[key]) for key, *_ in _SHORTCUT_DEFAULTS]
        reserved = {"Left", "Right", "Up", "Down", "Esc", "Space"}
        invalid = not all(keys) or len(set(keys)) != len(keys) or bool(reserved.intersection(keys))
        self.show_error(self._tr("快捷键不能为空、重复或与固定快捷键冲突。", "Empty, duplicate or reserved shortcut.") if invalid else "")
        return not invalid

    def show_error(self, message):
        self.validation.setText(message)
        self.validation.setVisible(bool(message))

    def _reset_all_shortcuts(self) -> None:
        for key, _cn, _en, default, _tip in _SHORTCUT_DEFAULTS:
            self.desktop[key].set_binding(default)

    def set_output_dir(self, path: str) -> None:
        self.output_dir_label.setText(
            path or self._tr("使用侧栏的输出文件夹", "Not set (uses sidebar output)")
        )

        self.output_dir_label.setToolTip(self.output_dir_label.text())

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.validation.setStyleSheet(
            f"background:{palette.heat_low_bg}; color:{palette.heat_low_text}; padding:8px 24px;"
        )
        self.tab_bar.apply_palette(palette)
        for card in self._cards:
            card.apply_palette(palette)
        for pill in self._shortcut_pills:
            pill.apply_palette(palette)
            pill.setStyleSheet(f"{pill.styleSheet()} font-family: {MONO_FONT};")
        color_box = self.desktop.get("color")
        if isinstance(color_box, QComboBox):
            mode = "dark" if palette.dark else "light"
            for idx in range(color_box.count()):
                key = str(color_box.itemData(idx) or "")
                if key in ACCENT_PRESETS:
                    color_box.setItemIcon(idx, _accent_swatch_icon(ACCENT_PRESETS[key][mode][0]))

    def apply_config(self, cfg: schema.ConfigV2) -> None:
        """Silently synchronize all bound ConfigV2 widgets without emitting change signals."""
        self.cfg = _normalize_mask_mode(cfg)
        for (section, key), field in self.fields.items():
            val = getattr(getattr(self.cfg, section), key)
            spin = getattr(field, "_spin", None)
            field.blockSignals(True)
            if spin is not None:
                spin.blockSignals(True)
            try:
                if key == "tile_overlap":
                    self._limit_overlap(cfg.mask.tile_size)
                if isinstance(field, (QComboBox, SegmentedControl)):
                    target = val.value if isinstance(val, Enum) else val
                    idx = field.findData(target)
                    if idx < 0 and target is not val:
                        idx = field.findData(val)
                    if idx >= 0:
                        field.setCurrentIndex(idx)
                elif isinstance(field, QCheckBox):
                    checked = bool(val)
                    field.setChecked(checked)
                    if isinstance(field, ToggleSwitch):
                        field._pos = 1.0 if checked else 0.0
                        field.update()
                else:
                    field.setValue(val)
            finally:
                if spin is not None:
                    spin.blockSignals(False)
                field.blockSignals(False)
        self._sync_dependent_states()

    def values(self, paths):
        state = config_dict(self.cfg)
        for (section, key), field in self.fields.items():
            state[section][key] = read(field)
        state["matching"].update(raw_dir=paths[0], candidate_dir=paths[1])
        state["output"].update(output_root=paths[2] or None)
        ui = {key: read(box) for key, box in self.desktop.items()}
        state["resource"]["allow_cpu_fallback"] = True
        ui["palette_version"] = 2
        if not self._check_shortcuts():
            raise ValueError("快捷键不能为空或重复 / Duplicate or empty shortcut")
        cfg = schema.load_config_dict(state)
        return cfg, ui
