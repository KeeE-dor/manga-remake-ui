"""ConfigV2 field bindings, 4-tab Rust-parity settings page, and desktop preferences."""
from __future__ import annotations

from enum import Enum
from typing import Callable

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import (
    QCheckBox,
    QBoxLayout,
    QSizePolicy,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..domain import config as schema
from ..storage.files import config_dict
from .anim import AnimationDriver, TooltipController
from .theme import DARK_PALETTE, MONO_FONT, Palette, get_palette
from .status_bar import _ElidedLabel
from .widgets import AnimatedComboBox, SettingCard, StatusPill, StepperControl, SubTabBar, ToggleSwitch

Translator = Callable[[str, str], str]

GROUPS = {
    "matching": (
        "匹配 · 需重新配对",
        "Matching · match again",
        {
            "raw_recursive": "递归底图",
            "top_recursive": "递归顶图",
            "matcher_id": "特征模型",
            "similar_threshold": "相似度阈值",
            "use_hungarian_matching": "一对一分配",
        },
    ),
    "align": (
        "对齐及预处理 · 重算对齐",
        "Alignment · recompute alignment",
        {
            "algorithm_id": "对齐方法",
            "align_review_mae_threshold": "复核 MAE 阈值",
            "roma_warp_mode": "变形方式",
            "roma_nonrigid_strength": "非刚性强度",
            "align_resample_filter": "重采样",
            "top_tone_match": "色调匹配",
            "top_sharpen": "锐化",
        },
    ),
    "mask": (
        "蒙版 · 重新分割",
        "Mask · recompute segmentation",
        {
            "model_id": "蒙版模型",
            "mask_coverage": "覆盖范围",
            "mask_expand": "扩张",
            "tiled_inference": "分块推理",
            "tile_size": "块边长",
            "tile_overlap": "重叠",
            "roma_refine": "对齐细化",
            "koharu_layout": "版面检测",
            "manual_mode": "手动蒙版",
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
            "overwrite_existing_remake": "覆盖已存在文件",
        },
    ),
    "resource": (
        "设备 · 重建推理会话",
        "Device · reload sessions",
        {
            "use_gpu_directml": "优先 GPU",
            "allow_cpu_fallback": "允许 CPU 回退",
        },
    ),
}

OPTIONS = dict(
    matcher_id=schema.SUPPORTED_MATCHER_IDS,
    algorithm_id=schema.SUPPORTED_ALIGN_IDS,
    model_id=schema.SUPPORTED_MASK_IDS,
    exporter_id=schema.SUPPORTED_EXPORTER_IDS,
)

_SHORTCUT_DEFAULTS = (
    ("preview", "预览 / 三图切换", "Preview / Toggle view", "Space", "画布三图对比或进入编辑预览"),
    ("export", "导出 / 保存", "Export / Save", "Ctrl+S", "导出选中页或在编辑器保存工程"),
    ("match", "开始配对", "Start matching", "Ctrl+M", "扫描底图与汉化目录并执行配对"),
)

EDITOR_KEYS = (
    ("undo", "撤销", "Undo", "Ctrl+Z", "撤销上一次画笔编辑"),
    ("redo", "重做", "Redo", "Ctrl+Y", "重做上一次撤销"),
    ("save_as", "另存工程", "Save MRP as", "Ctrl+Shift+S", "另存为新的 MRP 文件"),
    ("smaller", "缩小画笔", "Smaller brush", "[", "减小画笔半径"),
    ("larger", "放大画笔", "Larger brush", "]", "增大画笔半径"),
    ("overlay", "蒙版叠加", "Mask overlay", "\\", "切换红色蒙版预览"),
    ("fit", "重置视图", "Reset view", "0", "重置缩放和平移"),
)
_SHORTCUT_DEFAULTS += EDITOR_KEYS
_FIXED_SHORTCUTS = (
    ("← / → / ↑ / ↓", "上一页 / 下一页", "Previous / Next page"),
    ("Esc", "返回重嵌页", "Back to matching"),
)

_ENUM_CN_LABELS: dict[tuple[type[Enum], Enum], str] = {
    (schema.RomaWarpMode, schema.RomaWarpMode.AUTO): "自动选择",
    (schema.RomaWarpMode, schema.RomaWarpMode.GLOBAL_HOMOGRAPHY): "全局单应性",
    (schema.RomaWarpMode, schema.RomaWarpMode.PANEL_AFFINE): "分格仿射",
    (schema.RomaWarpMode, schema.RomaWarpMode.SMOOTH_NON_RIGID): "平滑非刚性",
    (schema.NonRigidStrength, schema.NonRigidStrength.GENTLE): "柔和",
    (schema.NonRigidStrength, schema.NonRigidStrength.BALANCED): "均衡",
    (schema.NonRigidStrength, schema.NonRigidStrength.TIGHT): "紧贴",
    (schema.AlignResampleFilter, schema.AlignResampleFilter.LANCZOS4): "Lanczos4（锐利）",
    (schema.AlignResampleFilter, schema.AlignResampleFilter.CUBIC): "Bicubic（平滑）",
    (schema.TopToneMatchMode, schema.TopToneMatchMode.OFF): "关闭",
    (schema.TopToneMatchMode, schema.TopToneMatchMode.AUTO): "自动",
    (schema.TopToneMatchMode, schema.TopToneMatchMode.GENTLE): "轻度",
    (schema.TopToneMatchMode, schema.TopToneMatchMode.STRONG): "强力",
    (schema.TopSharpenLevel, schema.TopSharpenLevel.OFF): "关闭",
    (schema.TopSharpenLevel, schema.TopSharpenLevel.LIGHT): "轻度",
    (schema.TopSharpenLevel, schema.TopSharpenLevel.MEDIUM): "中度",
    (schema.TopSharpenLevel, schema.TopSharpenLevel.STRONG): "强力",
    (schema.MaskExpandLevel, schema.MaskExpandLevel.COMPACT): "紧凑",
    (schema.MaskExpandLevel, schema.MaskExpandLevel.STANDARD): "标准",
    (schema.MaskExpandLevel, schema.MaskExpandLevel.WIDE): "宽松",
    (schema.MaskCoverageMode, schema.MaskCoverageMode.TEXT_ONLY): "仅文字区域",
    (schema.MaskCoverageMode, schema.MaskCoverageMode.PLAIN_BUBBLE): "完整纯色气泡",
    (schema.OutputFormat, schema.OutputFormat.PNG): "PNG",
    (schema.OutputFormat, schema.OutputFormat.JPG): "JPEG",
    (schema.OutputFormat, schema.OutputFormat.WEBP): "WebP",
    (schema.ConflictPolicy, schema.ConflictPolicy.FAIL_ON_CONFLICT): "遇冲突中断",
    (schema.ConflictPolicy, schema.ConflictPolicy.SAVE_NEW_VERSION): "另存新版本",
    (schema.ConflictPolicy, schema.ConflictPolicy.OVERWRITE): "覆盖前确认",
}


class ChoiceBox(AnimatedComboBox):
    """Settings dropdown with animated 160 ms ease-out pull-out."""


class ShortcutEdit(QKeySequenceEdit):
    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.clearFocus()
            event.accept()
            return
        super().keyPressEvent(event)


def combo(items, value) -> QComboBox:
    box = ChoiceBox()
    for label, data in items:
        box.addItem(label, data)
    box.setCurrentIndex(max(0, box.findData(value)))
    return box


def _option_label(alg_id: str, tr: Translator | None) -> str:
    en = alg_id.split(".")[-1].replace("_", " ").title()
    cn = schema.UI_LABELS.get(alg_id, en)
    return tr(cn, en) if tr else cn


def _enum_label(member: Enum, tr: Translator | None) -> str:
    en = member.name.replace("_", " ").title()
    cn = _ENUM_CN_LABELS.get((type(member), member), en)
    return tr(cn, en) if tr else en


def control(key: str, value, palette: Palette | None = None, tr: Translator | None = None) -> QWidget:
    if key in OPTIONS:
        return combo([(_option_label(i, tr), i) for i in sorted(OPTIONS[key])], value)
    if isinstance(value, Enum):
        return combo([(_enum_label(i, tr), i.value) for i in type(value)], value.value)
    if isinstance(value, bool):
        field = ToggleSwitch(palette or DARK_PALETTE)
        field.setChecked(value)
        return field
    if isinstance(value, float):
        field = StepperControl(palette or DARK_PALETTE, float_mode=True)
        field.setDecimals(4)
        field.setRange(0.0, 1.0 if key == "similar_threshold" else 10000.0)
        field.setSingleStep(0.05 if key == "similar_threshold" else 1.0)
        field.setValue(value)
        return field
    field = StepperControl(palette or DARK_PALETTE, float_mode=False)
    hi = {"jpeg_quality": 100, "png_compress_level": 9}.get(key, 65536)
    field.setRange(1 if key == "jpeg_quality" else 0, hi)
    field.setValue(value)
    return field


def read(field):
    if isinstance(field, QComboBox):
        return field.currentData()
    if isinstance(field, QCheckBox):
        return field.isChecked()
    if isinstance(field, QKeySequenceEdit):
        return field.keySequence().toString()
    return field.value()


class Controls(QWidget):
    """4-tab settings workbench matching Rust v1.1.0 while preserving ConfigV2 bindings."""

    importRequested = pyqtSignal()
    saveRequested = pyqtSignal()
    themePreviewRequested = pyqtSignal(str, str)
    reduceMotionChanged = pyqtSignal(bool)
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
        self.cfg = cfg
        self._tr = tr
        self._palette = palette or get_palette(ui.get("theme", "dark"), ui.get("color", "blue"))
        self.fields: dict[tuple[str, str], QWidget] = {}
        self.desktop: dict[str, QWidget] = {}
        self._cards: list[SettingCard] = []
        self._scroll_areas: list[QScrollArea] = []
        self._section_labels: list[QLabel] = []
        self._shortcut_pills: list[StatusPill] = []
        self._muted_labels: list[QLabel] = []

        self._init_config_fields()

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 0)
        root.setSpacing(18)
        self.header = self._build_header(tr)
        root.addLayout(self.header)
        self.validation = QLabel()
        self.validation.setWordWrap(True)
        self.validation.hide()
        root.addWidget(self.validation)

        self.stack = QStackedWidget(self)
        self.stack.addWidget(self._wrap_scroll(self._build_general_tab(tr, ui, logs_dir)))
        self.stack.addWidget(self._wrap_scroll(self._build_remake_tab(tr)))
        self.stack.addWidget(self._wrap_scroll(self._build_export_tab(tr, output_dir)))
        self.stack.addWidget(self._wrap_scroll(self._build_shortcuts_tab(tr, ui)))
        root.addWidget(self.stack, 1)

        self.tab_bar.currentChanged.connect(self.stack.setCurrentIndex)
        self.apply_palette(self._palette)

    def _init_config_fields(self) -> None:
        for section, (_cn, _en, names) in GROUPS.items():
            section_cfg = getattr(self.cfg, section)
            for key in names:
                self.fields[section, key] = control(
                    key, getattr(section_cfg, key), self._palette, self._tr
                )
        conflict_field = self.fields["output", "conflict_policy"]
        conflict_field.setParent(self)
        conflict_field.hide()

    def _build_header(self, tr: Translator) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(12)

        self.tab_bar = SubTabBar(self._palette, self)
        for cn, en in (
            ("常规", "General"),
            ("重嵌", "Remake"),
            ("导出与命名", "Export & Naming"),
            ("快捷键", "Shortcuts"),
        ):
            self.tab_bar.add_tab(tr(cn, en))

        self.import_btn = QPushButton(tr("导入设置副本", "Import copy"), self)
        self.import_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_btn.clicked.connect(self.importRequested.emit)

        self.save_btn = QPushButton(tr("保存设置", "Save settings"), self)
        self.save_btn.setProperty("variant", "primary")
        self.save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_btn.clicked.connect(self.saveRequested.emit)

        bar.addWidget(self.tab_bar, 1)
        actions = QHBoxLayout()
        actions.addStretch()
        actions.addWidget(self.import_btn)
        actions.addWidget(self.save_btn)
        bar.addLayout(actions)
        return bar

    def resizeEvent(self, event):
        super().resizeEvent(event)
        direction = QBoxLayout.Direction
        self.header.setDirection(direction.TopToBottom if self.width() < 780 else direction.LeftToRight)

    def _wrap_scroll(self, body: QWidget) -> QScrollArea:
        container = QWidget(self)
        outer = QHBoxLayout(container)
        outer.setContentsMargins(0, 0, 8, 0)
        outer.setSpacing(0)
        body.setMaximumWidth(1180)
        outer.addWidget(body, 1)
        outer.addStretch(0)

        area = QScrollArea(self)
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidget(container)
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

    def _make_page_layout(self) -> tuple[QWidget, QVBoxLayout]:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 96)
        layout.setSpacing(20)
        return page, layout

    def _add_group(
        self,
        layout: QVBoxLayout,
        title: str,
        rows: list[tuple[str, QWidget, str]],
    ) -> SettingCard:
        group = QVBoxLayout()
        group.setSpacing(8)
        heading = QLabel(title, self)
        heading.setObjectName("sectionTitle")
        self._section_labels.append(heading)
        group.addWidget(heading)

        card = SettingCard(self._palette, self)
        for row_title, widget, tooltip in rows:
            card.add_row(row_title, widget, tooltip)
        self._cards.append(card)
        group.addWidget(card)
        layout.addLayout(group)
        return card

    def _make_path_action_row(
        self, path_text: str, btn_text: str, signal: pyqtSignal
    ) -> tuple[QWidget, QLabel]:
        wrap = QWidget(self)
        row = QHBoxLayout(wrap)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        label = _ElidedLabel(wrap)
        label.setText(path_text)
        label.setToolTip(path_text)
        label.setMinimumWidth(48)
        wrap.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        label.setObjectName("subtle")
        self._muted_labels.append(label)
        btn = QPushButton(btn_text, wrap)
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
        page, layout = self._make_page_layout()

        theme_box = combo(
            [(tr("深色", "Dark"), "dark"), (tr("浅色", "Light"), "light")],
            ui.get("theme", "dark"),
        )
        auto_save = ToggleSwitch(self._palette, self)
        auto_save.setChecked(bool(ui.get("auto_save", True)))
        lang_box = combo([("中文", "zh"), ("English", "en")], ui.get("language", "zh"))
        zoom_box = combo([(f"{z}%", z) for z in (100, 125, 150, 175, 200)], ui.get("zoom", 100))
        color_box = combo(
            [
                (tr("默认蓝", "Blue"), "blue"),
                (tr("鸢尾紫 (Iris)", "Iris"), "iris"),
                (tr("天青 (Sky)", "Sky"), "sky"),
                (tr("翡翠 (Jade)", "Jade"), "jade"),
            ],
            ui.get("color", "blue"),
        )
        reduce_motion = ToggleSwitch(self._palette, self)
        reduce_motion.setChecked(bool(ui.get("reduce_motion", False)))
        self.desktop["theme"] = theme_box
        self.desktop["auto_save"] = auto_save
        self.desktop["language"] = lang_box
        self.desktop["zoom"] = zoom_box
        self.desktop["color"] = color_box
        self.desktop["reduce_motion"] = reduce_motion
        theme_box.currentIndexChanged.connect(self._emit_theme_preview)
        color_box.currentIndexChanged.connect(self._emit_theme_preview)
        reduce_motion.toggled.connect(self.reduceMotionChanged.emit)

        self._add_group(
            layout,
            tr("外观", "Appearance"),
            [
                (tr("界面主题", "Theme"), theme_box, tr("立即预览深色或浅色工作台主题", "Preview dark or light workbench theme")),
                (tr("切页自动保存", "Auto-save on page switch"), auto_save, tr("在编辑器切页时自动保存恢复副本，关闭后会先询问", "Save a recovery copy when switching pages in the editor. Ask first when off.")),
                (tr("界面语言", "Language"), lang_box, tr("保存后重启生效", "Takes effect after restart")),
                (tr("界面缩放", "Zoom"), zoom_box, tr("调整界面字体与控件缩放比例", "Scale UI typography and controls")),
                (tr("强调色", "Accent color"), color_box, tr("切换主题主色与激活态高亮", "Switch primary accent and active highlights")),
                (tr("减少动效", "Reduce motion"), reduce_motion, tr("关闭弹簧滑动、下拉展开与提示淡入动画，操作仍立即生效", "Disable spring slides, dropdown pull-outs, and tooltip fades while keeping immediate interaction")),
            ],
        )

        self.split_switch = ToggleSwitch(self._palette, self)
        self.split_switch.setChecked(bool(ui.get("split", False)))
        self._add_group(
            layout,
            tr("设备与扫描", "Device & Scanning"),
            [
                (tr("使用 GPU 加速", "Use GPU acceleration"), self.fields["resource", "use_gpu_directml"], tr("优先使用 CUDA / DirectML 进行推理", "Prefer GPU inference when available")),
                (tr("允许 CPU 回退", "Allow CPU fallback"), self.fields["resource", "allow_cpu_fallback"], tr("GPU 不可用时自动回退至 CPU", "Fall back to CPU if GPU initialization fails")),
                (tr("底图包含子目录", "Scan base subfolders"), self.fields["matching", "raw_recursive"], tr("递归扫描底图目录下的子文件夹", "Recursively scan base image subfolders")),
                (tr("顶图包含子目录", "Scan translation subfolders"), self.fields["matching", "top_recursive"], tr("递归扫描汉化顶图目录下的子文件夹", "Recursively scan translation subfolders")),
                (tr("自动拆页", "Auto split spreads"), self.split_switch, tr("匹配前自动将跨页双页图拆分为单页", "Split double-page spreads automatically before matching")),
            ],
        )

        logs_row, self.logs_path_label = self._make_path_action_row(
            logs_dir or tr("默认日志目录", "Default logs directory"),
            tr("打开目录", "Open folder"),
            self.openLogsRequested,
        )
        clear_btn = QPushButton(tr("清理缓存", "Clear cache"), self)
        clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_btn.clicked.connect(self.clearCacheRequested.emit)
        self._add_group(
            layout,
            tr("日志与维护", "Logs & Maintenance"),
            [
                (tr("打开日志目录", "Open logs folder"), logs_row, tr("打开结构化日志与诊断文件目录", "Open structured logs directory")),
                (tr("清理缓存", "Clear cache"), clear_btn, tr("释放缩略图与阶段推理内存/磁盘缓存", "Clear thumbnail and stage inference caches")),
            ],
        )
        layout.addStretch(1)
        return page

    def _build_remake_tab(self, tr: Translator) -> QWidget:
        page, layout = self._make_page_layout()
        self._add_group(
            layout,
            tr("图像预处理", "Image Preprocessing"),
            [
                (tr("黑白页色阶对齐", "Tone match"), self.fields["align", "top_tone_match"], tr("使顶图与底图黑白灰阶分布保持一致", "Match tonal distribution between top and base")),
                (tr("文字边缘锐化", "Text sharpen"), self.fields["align", "top_sharpen"], tr("增强对齐重采样后的嵌字边缘清晰度", "Sharpen text edges after alignment resampling")),
                (tr("重采样插值", "Resample filter"), self.fields["align", "align_resample_filter"], tr("图像缩放与形变时使用的插值核", "Interpolation kernel for resampling")),
            ],
        )
        self._add_group(
            layout,
            tr("匹配", "Matching"),
            [
                (tr("匹配模型", "Matcher model"), self.fields["matching", "matcher_id"], tr("用于跨版本页面配对的视觉特征提取器", "Visual backbone for page matching")),
                (tr("相似度阈值", "Similarity threshold"), self.fields["matching", "similar_threshold"], tr("低于该阈值的配对将标记为需复核", "Pairs below threshold require manual review")),
                (tr("一对一分配", "One-to-one assignment"), self.fields["matching", "use_hungarian_matching"], tr("启用匈牙利算法全局最优一对一配对", "Use Hungarian optimal 1-to-1 matching")),
            ],
        )
        self._add_group(
            layout,
            tr("对齐", "Alignment"),
            [
                (tr("预对齐模式", "Pre-align mode"), self.fields["align", "algorithm_id"], tr("几何粗对齐阶段使用的变换算法", "Geometric pre-alignment transform")),
                (tr("对齐复核 MAE 阈值", "Review MAE threshold"), self.fields["align", "align_review_mae_threshold"], tr("对齐像素误差超过此阈值时提示复核", "Flag pages for review above this MAE")),
                (tr("RoMa 精细对齐", "RoMa refine"), self.fields["mask", "roma_refine"], tr("使用 RoMa 稠密匹配优化局部形变", "Refine alignment locally with RoMa")),
                (tr("形变策略", "Warp mode"), self.fields["align", "roma_warp_mode"], tr("控制全局单应性、分格仿射或非刚性形变", "Select global, panel-affine, or non-rigid warp")),
                (tr("非刚性贴合强度", "Non-rigid strength"), self.fields["align", "roma_nonrigid_strength"], tr("调节局部弹性形变的平滑与贴合程度", "Control local non-rigid warp tightness")),
            ],
        )
        self._add_group(
            layout,
            tr("蒙版与分割", "Mask & Segmentation"),
            [
                (tr("蒙版模型", "Mask model"), self.fields["mask", "model_id"], tr("分割嵌字与气泡区域的主模型", "Segmentation model for text and bubbles")),
                (tr("气泡蒙版策略", "Bubble mask strategy"), self.fields["mask", "mask_coverage"], tr("仅文字区域或完整纯色气泡区域", "Text-only mask or full plain-bubble coverage")),
                (tr("蒙版外扩范围", "Mask expansion"), self.fields["mask", "mask_expand"], tr("向外扩展蒙版边缘以覆盖抗锯齿与描边", "Dilate mask edges to cover anti-aliasing")),
                (tr("手动模式", "Manual mode"), self.fields["mask", "manual_mode"], tr("跳过自动分割，仅生成空白可编辑蒙版", "Skip automatic segmentation for manual painting")),
                (tr("版面检测", "Layout detection"), self.fields["mask", "koharu_layout"], tr("启用 Koharu 版面检测定位气泡与文字块", "Detect panels, bubbles, and text blocks")),
                (tr("分块推理", "Tiled inference"), self.fields["mask", "tiled_inference"], tr("对超高分辨率长图按图块切分推理", "Run tiled segmentation on oversized pages")),
                (tr("分块边长", "Tile size"), self.fields["mask", "tile_size"], tr("分块推理的单个正方形图块边长（>= 64）", "Square tile edge length (>= 64)")),
                (tr("分块重叠", "Tile overlap"), self.fields["mask", "tile_overlap"], tr("相邻分块重叠像素（须小于分块边长一半）", "Overlap pixels (< tile_size / 2)")),
            ],
        )
        layout.addStretch(1)
        return page

    def _build_export_tab(self, tr: Translator, output_dir: str) -> QWidget:
        page, layout = self._make_page_layout()
        self._add_group(
            layout,
            tr("导出", "Export"),
            [
                (tr("导出模式", "Export mode"), self.fields["output", "exporter_id"], tr("选择直接图片、原生 PSD 或分层目录", "Direct image, native PSD, or layered folder")),
                (tr("图片导出格式", "Image format"), self.fields["output", "output_format"], tr("直接导出或预览图的编码格式", "Image encoding format")),
                (tr("JPEG 质量", "JPEG quality"), self.fields["output", "jpeg_quality"], tr("JPEG 编码压缩质量（1–100）", "JPEG quality (1-100)")),
                (tr("PNG 压缩级别", "PNG compression"), self.fields["output", "png_compress_level"], tr("PNG 无损压缩等级（0–9）", "PNG lossless compression level (0-9)")),
                (
                    tr("覆盖已存在文件", "Overwrite existing files"),
                    self.fields["output", "overwrite_existing_remake"],
                    tr(
                        "开启后导出遇到同名旧文件直接覆盖；关闭时自动跳过已有文件",
                        "Overwrite existing output files when enabled; skip them when disabled",
                    ),
                ),
            ],
        )

        initial_out = output_dir or self.cfg.output.output_root or tr("未设置（沿用侧栏输出目录）", "Not set (uses sidebar output)")
        out_row, self.output_dir_label = self._make_path_action_row(
            initial_out,
            tr("选择...", "Browse..."),
            self.pickOutputRequested,
        )
        save_plan_btn = QPushButton(tr("保存匹配计划", "Save match plan"), self)
        save_plan_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        save_plan_btn.clicked.connect(self.savePlanRequested.emit)
        open_mrp_btn = QPushButton(tr("打开 MRP 工程", "Open MRP project"), self)
        open_mrp_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        open_mrp_btn.clicked.connect(self.openMrpRequested.emit)

        self._add_group(
            layout,
            tr("工程与计划", "Project & Plan"),
            [
                (tr("默认输出目录", "Default output folder"), out_row, tr("当前配置或工作区默认导出目录", "Default export output directory")),
                (tr("保存匹配计划", "Save match plan"), save_plan_btn, tr("将当前页面配对决策导出为 JSON 计划", "Save current pairing plan to JSON")),
                (tr("打开 MRP 工程", "Open MRP project"), open_mrp_btn, tr("载入已保存的 .mrp 工程文件进行复核编辑", "Open a saved .mrp project file")),
            ],
        )
        layout.addStretch(1)
        return page

    def _build_shortcuts_tab(self, tr: Translator, ui: dict) -> QWidget:
        page, layout = self._make_page_layout()

        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(0, 0, 0, 0)
        self._shortcut_hint = QLabel(
            tr(
                "点击按键修改，Esc 取消 · 方向键翻页、Esc 关闭固定不可改",
                "Click to record shortcut, Esc to cancel · Arrow keys and Esc are fixed",
            ),
            self,
        )
        self._shortcut_hint.setWordWrap(True)
        self._shortcut_hint.setObjectName("muted")
        self._muted_labels.append(self._shortcut_hint)
        reset_all_btn = QPushButton(tr("恢复默认", "Reset defaults"), self)
        reset_all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        reset_all_btn.clicked.connect(self._reset_all_shortcuts)
        top_bar.addWidget(self._shortcut_hint, 1)
        top_bar.addWidget(reset_all_btn)
        layout.addLayout(top_bar)

        editable_rows: list[tuple[str, QWidget, str]] = []
        for key, cn, en, default, tip_cn in _SHORTCUT_DEFAULTS:
            edit = ShortcutEdit(QKeySequence(ui.get(key, default)), self)
            edit.setMinimumWidth(110)
            edit.setMaximumSequenceLength(1)
            edit.keySequenceChanged.connect(self._check_shortcuts)
            self.desktop[key] = edit

            wrap = QWidget(self)
            row = QHBoxLayout(wrap)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            reset_btn = QPushButton(tr("重置", "Reset"), wrap)
            reset_btn.setProperty("variant", "compact")
            reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            reset_btn.clicked.connect(
                lambda _checked=False, k=key, d=default: self.desktop[k].setKeySequence(QKeySequence(d))
            )
            row.addWidget(edit)
            row.addWidget(reset_btn)
            editable_rows.append((tr(cn, en), wrap, tr(tip_cn, en)))

        self._add_group(layout, tr("全局快捷键", "Global shortcuts"), editable_rows[:3])
        self._add_group(layout, tr("编辑快捷键", "Editor shortcuts"), editable_rows[3:])

        fixed_rows: list[tuple[str, QWidget, str]] = []
        for seq_text, cn, en in _FIXED_SHORTCUTS:
            pill = StatusPill(seq_text, "neutral", self._palette, self)
            pill.setStyleSheet(f"{pill.styleSheet()} font-family: {MONO_FONT};")
            self._shortcut_pills.append(pill)
            fixed_rows.append((tr(cn, en), pill, ""))
        self._add_group(layout, tr("固定快捷键", "Fixed Shortcuts"), fixed_rows)

        layout.addStretch(1)
        return page

    def _check_shortcuts(self):
        keys = [read(self.desktop[key]) for key, *_ in _SHORTCUT_DEFAULTS]
        reserved = {"Left", "Right", "Up", "Down", "Esc"}
        invalid = not all(keys) or len(set(keys)) != len(keys) or bool(reserved.intersection(keys))
        self.show_error(self._tr("快捷键不能为空、重复或占用固定键。", "Empty, duplicate or reserved shortcut.") if invalid else "")
        return not invalid

    def show_error(self, message):
        self.validation.setText(message)
        self.validation.setVisible(bool(message))

    def _reset_all_shortcuts(self) -> None:
        for key, _cn, _en, default, _tip in _SHORTCUT_DEFAULTS:
            self.desktop[key].setKeySequence(QKeySequence(default))

    def set_output_dir(self, path: str) -> None:
        self.output_dir_label.setText(
            path or self._tr("未设置（沿用侧栏输出目录）", "Not set (uses sidebar output)")
        )

        self.output_dir_label.setToolTip(self.output_dir_label.text())

    def set_logs_dir(self, path: str) -> None:
        self.logs_path_label.setText(path or self._tr("默认日志目录", "Default logs directory"))

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.validation.setStyleSheet(
            f"background:{palette.heat_low_bg}; color:{palette.heat_low_text}; padding:6px; border-radius:6px;"
        )
        self.tab_bar.apply_palette(palette)
        for card in self._cards:
            card.apply_palette(palette)
        for label in self._section_labels:
            label.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        for label in self._muted_labels:
            label.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        for pill in self._shortcut_pills:
            pill.apply_palette(palette)
            pill.setStyleSheet(f"{pill.styleSheet()} font-family: {MONO_FONT};")

    def apply_config(self, cfg: schema.ConfigV2) -> None:
        """Silently synchronize all bound ConfigV2 widgets without emitting change signals."""
        self.cfg = cfg
        for (section, key), field in self.fields.items():
            val = getattr(getattr(cfg, section), key)
            spin = getattr(field, "_spin", None)
            field.blockSignals(True)
            if spin is not None:
                spin.blockSignals(True)
            try:
                if isinstance(field, QComboBox):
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

    def values(self, paths):
        state = config_dict(self.cfg)
        for (section, key), field in self.fields.items():
            state[section][key] = read(field)
        state["matching"].update(raw_dir=paths[0], candidate_dir=paths[1])
        state["output"].update(output_root=paths[2] or None)
        ui = {key: read(box) for key, box in self.desktop.items()}
        ui["split"] = self.split_switch.isChecked()
        if not self._check_shortcuts():
            raise ValueError("快捷键不能为空或重复 / Duplicate or empty shortcut")
        cfg = schema.load_config_dict(state)
        return cfg, ui
