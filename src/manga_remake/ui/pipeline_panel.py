"""Pipeline Management Workbench UI (P13.1, P13.2, P13.3, P13.5)."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Sequence

import numpy as np
from PyQt6.QtCore import QMimeData, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QDrag, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..domain.config import ConfigV2, MaskExpandLevel, TopSharpenLevel
from ..domain.errors import PipelineStage
from ..domain.types import PageLayers, PageOutcome, StageReport
from ..pipeline.manager import (
    ABComparison,
    DependencyInfo,
    InputSourceInfo,
    OutputConsumerInfo,
    PIPELINE_GROUPS,
    PageDiagnostics,
    PresetEntry,
    PresetStore,
    RecomputePlan,
    StageSummary,
    SubOperationSummary,
    analyze_reorder,
    apply_reorder,
    build_ab_diff_overlay,
    describe_dependencies,
    diagnose_page_outcome,
    inspect_pipeline,
    legal_reorder_positions,
    plan_recompute_cost,
)
from ..pipeline.plan import BUILTINS, TEMPLATE, apply_preset, compile_plan
from ..pipeline.stage import StageSpec
from ..storage.files import log
from .controls import ChoiceBox
from .status_bar import _ElidedLabel
from .dispatch import FileJobs
from .table import qimage
from .theme import DARK_PALETTE, MONO_FONT, Palette
from .widgets import SettingCard, StatusPill, SubTabBar, ToggleSwitch

Translator = Callable[[str, str], str]

_MIME_STAGE_SLOT = "application/x-manga-remake-stage-slot"
_ROLE_ITEM_KIND = Qt.ItemDataRole.UserRole + 1
_ROLE_STAGE_SLOT = Qt.ItemDataRole.UserRole + 2
_ROLE_PAGE_INDEX = Qt.ItemDataRole.UserRole + 3
_SPLITTER_BREAKPOINT = 820

_SHARPEN_CHOICES: tuple[tuple[str, str, str], ...] = (
    ("off", "关闭", "Off"),
    ("light", "轻度", "Light"),
    ("medium", "中度", "Medium"),
    ("strong", "强力", "Strong"),
)

_EXPAND_CHOICES: tuple[tuple[str, str, str], ...] = (
    ("Compact", "紧凑", "Compact"),
    ("Standard", "标准", "Standard"),
    ("Wide", "宽松", "Wide"),
)

_EXPAND_WIRE: dict[MaskExpandLevel, str] = {
    MaskExpandLevel.COMPACT: "Compact",
    MaskExpandLevel.STANDARD: "Standard",
    MaskExpandLevel.WIDE: "Wide",
}


def _lookup_impl_version(slot: str, impl: str) -> str:
    for meta in BUILTINS.describe():
        if meta["slot"] == slot and meta["implementation"] == impl:
            return str(meta["version"])
    return "1"


def _set_active_prop(btn: QPushButton, active: bool) -> None:
    btn.setProperty("active", "true" if active else "false")
    btn.style().unpolish(btn)
    btn.style().polish(btn)


def _compact_combo(box: ChoiceBox, min_chars: int = 8) -> ChoiceBox:
    box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(min_chars)
    box.setMinimumWidth(0)
    return box


def _cache_badge_meta(status: str, tr: Translator) -> tuple[str, str]:
    mapping = {
        "hit": (tr("缓存命中", "Cache hit"), "high"),
        "computed": (tr("已计算", "Computed"), "accent"),
        "bypass": (tr("直通", "Bypass"), "neutral"),
        "recompute": (tr("将重算", "Recompute"), "mid"),
        "idle": (tr("未运行", "Idle"), "neutral"),
    }
    return mapping.get(status, (tr("未运行", "Idle"), "neutral"))


def _device_badge_meta(enabled: bool, device: str | None) -> tuple[str, str]:
    if not enabled:
        return "passthrough", "neutral"
    if not device:
        return "--", "neutral"
    low = device.lower()
    tone = "high" if ("cuda" in low or "dml" in low or "gpu" in low) else "neutral"
    return device, tone


def _pair_badge_meta(pair_status: str, tr: Translator) -> tuple[str, str]:
    mapping = {
        "confirmed": (tr("已配对", "Confirmed"), "high"),
        "needs_review": (tr("配对待复核", "Needs review"), "mid"),
        "unpaired": (tr("未配对", "Unpaired"), "low"),
        "unmatched": (tr("未匹配", "Unmatched"), "low"),
        "rejected": (tr("已拒绝", "Rejected"), "low"),
        "excluded": (tr("已排除", "Excluded"), "neutral"),
    }
    return mapping.get(pair_status, (tr("未知配对", "Unknown"), "neutral"))


def _fmt_int(value: int | None) -> str:
    return f"{value:,}" if value is not None else "--"


def _fmt_bool(value: bool | None, tr: Translator) -> str:
    if value is None:
        return "--"
    return tr("是", "Yes") if value else tr("否", "No")


def _combine_side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    h = max(left.shape[0], right.shape[0])
    w_l, w_r = left.shape[1], right.shape[1]
    divider = 2
    canvas = np.full((h, w_l + divider + w_r, 3), 36, dtype=np.uint8)
    canvas[: left.shape[0], :w_l] = left
    canvas[: right.shape[0], w_l + divider :] = right
    return canvas


def _page_name_from_pair(pair: Any) -> str:
    if pair is None:
        return ""
    raw = getattr(pair, "raw", None)
    if raw is not None and getattr(raw, "relative_path", ""):
        return str(raw.relative_path)
    dec = getattr(pair, "decision", pair)
    raw_page = getattr(dec, "raw_page", None)
    if raw_page is not None and getattr(raw_page, "relative_path", ""):
        return str(raw_page.relative_path)
    return ""


def _wrap_scroll(body: QWidget, parent: QWidget | None = None) -> QScrollArea:
    body.setMinimumWidth(0)
    area = QScrollArea(parent)
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(body)
    return area


class _FlowWrapBar(QWidget):
    """Compact wrapping bar so controls never clip at 690x540 or 200% zoom."""

    def __init__(self, gap: int = 6, row_gap: int = 6, parent: QWidget | None = None):
        super().__init__(parent)
        self._widgets: list[QWidget] = []
        self._gap = gap
        self._row_gap = row_gap
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def add_widget(self, widget: QWidget) -> None:
        widget.setParent(self)
        self._widgets.append(widget)
        self._relayout()

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._compute(max(120, width), apply=False)

    def sizeHint(self) -> QSize:  # noqa: N802
        w = max(240, self.width())
        return QSize(w, self._compute(w, apply=False))

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(120, 30)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._relayout()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._relayout()

    def _relayout(self) -> None:
        w = self.width() if self.width() > 0 else 480
        h = self._compute(w, apply=True)
        if self.minimumHeight() != h or self.maximumHeight() != h:
            self.setFixedHeight(h)
            self.updateGeometry()

    def _compute(self, width: int, *, apply: bool) -> int:
        x, y, row_h = 0, 0, 0
        for widget in self._widgets:
            if widget.isHidden():
                continue
            sz = widget.sizeHint()
            w = min(max(sz.width(), widget.minimumWidth()), max(1, width))
            h = max(26, sz.height())
            if x > 0 and x + w > width:
                x, y, row_h = 0, y + row_h + self._row_gap, 0
            if apply:
                widget.setGeometry(x, y, w, h)
            x += w + self._gap
            row_h = max(row_h, h)
        return max(28, y + row_h)


class _PresetNameDialog(QDialog):
    """Lightweight modal prompt for saving or duplicating a preset."""

    def __init__(
        self,
        title: str,
        initial_name: str,
        tr: Translator,
        *,
        show_persist: bool = False,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(320)
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        label = QLabel(tr("预设名称", "Preset name"), self)
        self.name_edit = QLineEdit(initial_name, self)
        self.name_edit.selectAll()
        layout.addWidget(label)
        layout.addWidget(self.name_edit)

        self.persist_check: QCheckBox | None = None
        if show_persist:
            self.persist_check = QCheckBox(
                tr("同时保存到当前设置（持久化）", "Also persist into current settings"),
                self,
            )
            self.persist_check.setChecked(True)
            layout.addWidget(self.persist_check)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> tuple[str, bool]:
        persist = self.persist_check.isChecked() if self.persist_check is not None else False
        return self.name_edit.text().strip(), persist


class _StageRowWidget(QFrame):
    """Interactive stage row inside `PipelineStageList`."""

    toggleRequested = pyqtSignal(str, bool)
    implChanged = pyqtSignal(str, str)
    sharpenLevelChanged = pyqtSignal(str)
    maskExpandChanged = pyqtSignal(str)

    def __init__(
        self,
        summary: StageSummary,
        cfg: ConfigV2,
        tr: Translator,
        palette: Palette,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.summary = summary
        self._tr = tr
        self._palette = palette
        self._syncing = True
        self._selected = False
        self._legal_drop = False
        self._drop_hover = False
        self.setObjectName("stageRowCard")
        self.setMinimumWidth(0)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        self.toggle: ToggleSwitch | None = None
        self.lock_pill: StatusPill | None = None
        self.sharpen_combo: ChoiceBox | None = None
        self.expand_combo: ChoiceBox | None = None

        root.addLayout(self._build_top_line(summary))
        root.addLayout(self._build_mid_line(summary, cfg))
        self.sub_label = _ElidedLabel(self)
        self.sub_label.setObjectName("muted")
        self._update_sub_text(summary)
        root.addWidget(self.sub_label)

        self._syncing = False
        self.apply_palette(palette)

    def _build_top_line(self, summary: StageSummary) -> QHBoxLayout:
        line = QHBoxLayout()
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(8)
        if summary.optional:
            self.toggle = ToggleSwitch(self._palette, self)
            self.toggle.setChecked(summary.enabled)
            self.toggle.toggled.connect(self._on_toggle)
            line.addWidget(self.toggle)
        else:
            self.lock_pill = StatusPill(self._tr("必需", "Locked"), "neutral", self._palette, self)
            self.lock_pill.setToolTip(summary.lock_reason or self._tr("必需阶段不可禁用", "Required stage"))
            line.addWidget(self.lock_pill)

        self.title_label = _ElidedLabel(self)
        self.title_label.setObjectName("subTitle")
        self.title_label.setText(self._tr(summary.title_cn, summary.title_en))
        self.title_label.setToolTip(f"{self._tr(summary.title_cn, summary.title_en)} ({summary.slot})")
        line.addWidget(self.title_label, 1)

        self.slot_label = QLabel(summary.slot, self)
        self.slot_label.setObjectName("mono")
        line.addWidget(self.slot_label)

        badge_text, badge_tone = _cache_badge_meta(summary.cache_status, self._tr)
        self.cache_pill = StatusPill(badge_text, badge_tone, self._palette, self)
        line.addWidget(self.cache_pill)
        return line

    def _build_mid_line(self, summary: StageSummary, cfg: ConfigV2) -> QHBoxLayout:
        line = QHBoxLayout()
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(6)

        self.impl_combo = _compact_combo(ChoiceBox(self), 10)
        impls = summary.available_implementations or (summary.implementation,)
        for impl in impls:
            self.impl_combo.addItem(impl, impl)
        idx = self.impl_combo.findData(summary.implementation)
        if idx < 0:
            self.impl_combo.addItem(summary.implementation, summary.implementation)
            idx = self.impl_combo.count() - 1
        self.impl_combo.setCurrentIndex(idx)
        self.impl_combo.setEnabled(len(impls) > 1)
        self.impl_combo.currentIndexChanged.connect(self._on_impl_changed)
        line.addWidget(self.impl_combo, 1)

        if summary.slot == "enhance.sharpen":
            self.sharpen_combo = _compact_combo(ChoiceBox(self), 5)
            for key, cn, en in _SHARPEN_CHOICES:
                self.sharpen_combo.addItem(self._tr(cn, en), key)
            cur = cfg.align.top_sharpen.name.lower()
            self.sharpen_combo.setCurrentIndex(max(0, self.sharpen_combo.findData(cur)))
            self.sharpen_combo.currentIndexChanged.connect(self._on_sharpen_changed)
            line.addWidget(self.sharpen_combo)
        elif summary.slot == "mask.coverage":
            self.expand_combo = _compact_combo(ChoiceBox(self), 5)
            for wire, cn, en in _EXPAND_CHOICES:
                self.expand_combo.addItem(self._tr(cn, en), wire)
            cur_wire = _EXPAND_WIRE.get(cfg.mask.mask_expand, "Standard")
            self.expand_combo.setCurrentIndex(max(0, self.expand_combo.findData(cur_wire)))
            self.expand_combo.currentIndexChanged.connect(self._on_expand_changed)
            line.addWidget(self.expand_combo)

        dev_text, dev_tone = _device_badge_meta(summary.enabled, summary.last_device)
        self.device_pill = StatusPill(dev_text, dev_tone, self._palette, self)
        line.addWidget(self.device_pill)

        ms_text = f"{summary.last_elapsed_ms:.1f} ms" if summary.last_elapsed_ms is not None else "--"
        self.time_label = QLabel(ms_text, self)
        self.time_label.setObjectName("mono")
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        line.addWidget(self.time_label)
        return line

    def _update_sub_text(self, summary: StageSummary) -> None:
        parts = [p for p in (summary.params_summary, summary.lock_reason if summary.required_locked else "") if p]
        text = " · ".join(parts) if parts else self._tr("默认参数", "Default params")
        self.sub_label.setText(text)
        self.sub_label.setToolTip(text)

    def update_summary(self, summary: StageSummary, cfg: ConfigV2) -> None:
        self._syncing = True
        try:
            self.summary = summary
            if self.toggle is not None:
                self.toggle.setChecked(summary.enabled)
            elif self.lock_pill is not None:
                self.lock_pill.setToolTip(summary.lock_reason or self._tr("必需阶段不可禁用", "Required stage"))
            badge_text, badge_tone = _cache_badge_meta(summary.cache_status, self._tr)
            self.cache_pill.setText(badge_text)
            self.cache_pill.set_tone(badge_tone, self._palette)

            impls = summary.available_implementations or (summary.implementation,)
            self.impl_combo.clear()
            for impl in impls:
                self.impl_combo.addItem(impl, impl)
            idx = self.impl_combo.findData(summary.implementation)
            if idx < 0:
                self.impl_combo.addItem(summary.implementation, summary.implementation)
                idx = self.impl_combo.count() - 1
            self.impl_combo.setCurrentIndex(idx)
            self.impl_combo.setEnabled(len(impls) > 1)

            if self.sharpen_combo is not None:
                cur = cfg.align.top_sharpen.name.lower()
                self.sharpen_combo.setCurrentIndex(max(0, self.sharpen_combo.findData(cur)))
            if self.expand_combo is not None:
                cur_wire = _EXPAND_WIRE.get(cfg.mask.mask_expand, "Standard")
                self.expand_combo.setCurrentIndex(max(0, self.expand_combo.findData(cur_wire)))

            dev_text, dev_tone = _device_badge_meta(summary.enabled, summary.last_device)
            self.device_pill.setText(dev_text)
            self.device_pill.set_tone(dev_tone, self._palette)
            ms_text = f"{summary.last_elapsed_ms:.1f} ms" if summary.last_elapsed_ms is not None else "--"
            self.time_label.setText(ms_text)
            self._update_sub_text(summary)
        finally:
            self._syncing = False

    def _on_toggle(self, checked: bool) -> None:
        if not self._syncing:
            self.toggleRequested.emit(self.summary.slot, bool(checked))

    def _on_impl_changed(self, _index: int) -> None:
        if self._syncing:
            return
        impl = self.impl_combo.currentData()
        if isinstance(impl, str) and impl != self.summary.implementation:
            self.implChanged.emit(self.summary.slot, impl)

    def _on_sharpen_changed(self, _index: int) -> None:
        if self._syncing or self.sharpen_combo is None:
            return
        level = self.sharpen_combo.currentData()
        if isinstance(level, str):
            self.sharpenLevelChanged.emit(level)

    def _on_expand_changed(self, _index: int) -> None:
        if self._syncing or self.expand_combo is None:
            return
        wire = self.expand_combo.currentData()
        if isinstance(wire, str):
            self.maskExpandChanged.emit(wire)

    def set_interactive_enabled(self, enabled: bool) -> None:
        if self.toggle is not None:
            self.toggle.setEnabled(enabled)
        self.impl_combo.setEnabled(enabled and self.impl_combo.count() > 1)
        if self.sharpen_combo is not None:
            self.sharpen_combo.setEnabled(enabled)
        if self.expand_combo is not None:
            self.expand_combo.setEnabled(enabled)

    def set_visual_state(self, *, selected: bool | None = None, legal_drop: bool | None = None, drop_hover: bool | None = None) -> None:
        if selected is not None:
            self._selected = selected
        if legal_drop is not None:
            self._legal_drop = legal_drop
        if drop_hover is not None:
            self._drop_hover = drop_hover
        self.setProperty("legalDrop", "true" if self._legal_drop else "false")
        self.setProperty("dropHover", "true" if self._drop_hover else "false")
        self._apply_card_style()

    def _apply_card_style(self) -> None:
        p = self._palette
        if self._drop_hover:
            bg, border = p.bg_hover, f"2px solid {p.accent}"
        elif self._legal_drop:
            bg, border = p.bg_card, f"1px dashed {p.accent}"
        elif self._selected:
            bg, border = p.bg_hover, f"1px solid {p.accent}"
        else:
            bg, border = p.bg_card, f"1px solid {p.border}"
        self.setStyleSheet(
            f"QFrame#stageRowCard {{ background-color: {bg}; border: {border}; border-radius: 10px; }}"
        )

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self._apply_card_style()
        if self.toggle is not None:
            self.toggle.apply_palette(palette)
        if self.lock_pill is not None:
            self.lock_pill.apply_palette(palette)
        self.cache_pill.apply_palette(palette)
        self.device_pill.apply_palette(palette)
        self.title_label.setStyleSheet(f"color: {palette.text_main}; font-weight: 600; background: transparent;")
        self.slot_label.setStyleSheet(
            f"color: {palette.text_subtle}; font-family: {MONO_FONT}; background: transparent;"
        )
        self.time_label.setStyleSheet(
            f"color: {palette.text_muted}; font-family: {MONO_FONT}; background: transparent;"
        )
        self.sub_label.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")


class PipelineStageList(QListWidget):
    """Grouped stage list enforcing legal drag-and-drop reorder zones."""

    stageSelected = pyqtSignal(str)
    stageMoveRequested = pyqtSignal(str, int)
    illegalDropRejected = pyqtSignal(str, int)

    def __init__(self, palette: Palette, parent: QWidget | None = None):
        super().__init__(parent)
        self._palette = palette
        self._row_widgets: dict[str, _StageRowWidget] = {}
        self._group_labels: list[QLabel] = []
        self._slot_signature: tuple[tuple[str, str, bool], ...] = ()
        self._legal_positions_fn: Callable[[str], tuple[int, ...]] = lambda _s: ()
        self._dragging_slot: str | None = None
        self._legal_indices: set[int] = set()

        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSpacing(4)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(False)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        self.currentItemChanged.connect(self._on_current_item_changed)

    def set_legal_positions_provider(self, fn: Callable[[str], tuple[int, ...]]) -> None:
        self._legal_positions_fn = fn

    def rebuild(
        self,
        summaries: Sequence[StageSummary],
        cfg: ConfigV2,
        page_index_by_slot: dict[str, int],
        tr: Translator,
        selected_slot: str | None,
        *,
        on_toggle: Callable[[str, bool], Any],
        on_impl: Callable[[str, str], Any],
        on_sharpen: Callable[[str], Any],
        on_expand: Callable[[str], Any],
        busy: bool = False,
    ) -> str | None:
        signature = tuple((s.group, s.slot, s.optional) for s in summaries)
        if signature == self._slot_signature and self._row_widgets:
            return self._update_in_place(summaries, cfg, page_index_by_slot, selected_slot, busy)
        self._slot_signature = signature
        self.blockSignals(True)
        self.clear()
        self._row_widgets.clear()
        self._group_labels.clear()
        by_group: dict[str, list[StageSummary]] = {}
        for summary in summaries:
            by_group.setdefault(summary.group, []).append(summary)
        selected_item = first_stage_item = None
        for group_key, cn, en in PIPELINE_GROUPS:
            group_items = by_group.get(group_key, [])
            if not group_items:
                continue
            self._add_group_header(tr(cn, en))
            for summary in group_items:
                item, row = self._add_stage_item(
                    summary, cfg, page_index_by_slot.get(summary.slot), tr,
                    on_toggle=on_toggle, on_impl=on_impl, on_sharpen=on_sharpen, on_expand=on_expand,
                )
                row.set_interactive_enabled(not busy)
                first_stage_item = first_stage_item or item
                if summary.slot == selected_slot:
                    selected_item = item
        active = selected_item or first_stage_item
        active_slot = active.data(_ROLE_STAGE_SLOT) if active is not None else None
        if active is not None:
            self.setCurrentItem(active)
            self._sync_selection_highlight(active_slot)
        self.blockSignals(False)
        return active_slot

    def _update_in_place(
        self,
        summaries: Sequence[StageSummary],
        cfg: ConfigV2,
        page_index_by_slot: dict[str, int],
        selected_slot: str | None,
        busy: bool,
    ) -> str | None:
        by_slot = {s.slot: s for s in summaries}
        active_item: QListWidgetItem | None = None
        first_stage_item: QListWidgetItem | None = None
        for i in range(self.count()):
            item = self.item(i)
            if item is None or item.data(_ROLE_ITEM_KIND) != "stage":
                continue
            slot = item.data(_ROLE_STAGE_SLOT)
            summary = by_slot.get(slot)
            row = self._row_widgets.get(slot)
            if summary is None or row is None:
                continue
            item.setData(_ROLE_PAGE_INDEX, page_index_by_slot.get(slot))
            row.update_summary(summary, cfg)
            row.set_interactive_enabled(not busy)
            item.setSizeHint(QSize(0, max(82, row.sizeHint().height())))
            if first_stage_item is None:
                first_stage_item = item
            if slot == selected_slot:
                active_item = item

        target = active_item or first_stage_item
        if target is not None:
            self.blockSignals(True)
            self.setCurrentItem(target)
            self.blockSignals(False)
            active_slot = str(target.data(_ROLE_STAGE_SLOT))
            self._sync_selection_highlight(active_slot)
            return active_slot
        return None

    def _add_group_header(self, title: str) -> None:
        item = QListWidgetItem(self)
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        item.setData(_ROLE_ITEM_KIND, "group")
        wrap = QWidget(self)
        lay = QHBoxLayout(wrap)
        lay.setContentsMargins(6, 6, 6, 2)
        lbl = QLabel(title, wrap)
        lbl.setObjectName("sectionTitle")
        lbl.setStyleSheet(f"color: {self._palette.text_muted}; font-weight: 600; background: transparent;")
        lay.addWidget(lbl)
        self._group_labels.append(lbl)
        item.setSizeHint(QSize(0, max(24, wrap.sizeHint().height())))
        self.addItem(item)
        self.setItemWidget(item, wrap)

    def _add_stage_item(
        self,
        summary: StageSummary,
        cfg: ConfigV2,
        page_idx: int | None,
        tr: Translator,
        *,
        on_toggle: Callable[[str, bool], Any],
        on_impl: Callable[[str, str], Any],
        on_sharpen: Callable[[str], Any],
        on_expand: Callable[[str], Any],
    ) -> tuple[QListWidgetItem, _StageRowWidget]:
        item = QListWidgetItem(self)
        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsDragEnabled)
        item.setData(_ROLE_ITEM_KIND, "stage")
        item.setData(_ROLE_STAGE_SLOT, summary.slot)
        item.setData(_ROLE_PAGE_INDEX, page_idx)
        row = _StageRowWidget(summary, cfg, tr, self._palette, self)
        row.toggleRequested.connect(on_toggle)
        row.implChanged.connect(on_impl)
        row.sharpenLevelChanged.connect(on_sharpen)
        row.maskExpandChanged.connect(on_expand)
        item.setSizeHint(QSize(0, max(82, row.sizeHint().height())))
        self.addItem(item)
        self.setItemWidget(item, row)
        self._row_widgets[summary.slot] = row
        return item, row

    def row_widget(self, slot: str) -> _StageRowWidget | None:
        return self._row_widgets.get(slot)

    def selected_slot(self) -> str | None:
        item = self.currentItem()
        if item is None or item.data(_ROLE_ITEM_KIND) != "stage":
            return None
        slot = item.data(_ROLE_STAGE_SLOT)
        return str(slot) if isinstance(slot, str) else None

    def set_busy(self, busy: bool) -> None:
        self.setDragEnabled(not busy)
        for row in self._row_widgets.values():
            row.set_interactive_enabled(not busy)

    def _on_current_item_changed(self, current: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        if current is None or current.data(_ROLE_ITEM_KIND) != "stage":
            return
        slot = current.data(_ROLE_STAGE_SLOT)
        if isinstance(slot, str):
            self._sync_selection_highlight(slot)
            self.stageSelected.emit(slot)

    def _sync_selection_highlight(self, active_slot: str | None) -> None:
        for slot, row in self._row_widgets.items():
            row.set_visual_state(selected=(slot == active_slot))

    def _clear_drag_highlights(self) -> None:
        self._dragging_slot = None
        self._legal_indices.clear()
        for row in self._row_widgets.values():
            row.set_visual_state(legal_drop=False, drop_hover=False)

    def _highlight_legal_rows(self, hover_page_idx: int | None = None) -> None:
        for i in range(self.count()):
            item = self.item(i)
            if item is None or item.data(_ROLE_ITEM_KIND) != "stage":
                continue
            slot = item.data(_ROLE_STAGE_SLOT)
            page_idx = item.data(_ROLE_PAGE_INDEX)
            row = self._row_widgets.get(slot)
            if row is None:
                continue
            is_legal = isinstance(page_idx, int) and page_idx in self._legal_indices
            is_hover = is_legal and hover_page_idx is not None and page_idx == hover_page_idx
            row.set_visual_state(legal_drop=is_legal, drop_hover=is_hover)

    def startDrag(self, _supported_actions) -> None:  # noqa: N802
        item = self.currentItem()
        if item is None or item.data(_ROLE_ITEM_KIND) != "stage":
            return
        slot = item.data(_ROLE_STAGE_SLOT)
        if not isinstance(slot, str):
            return
        src_page_idx = item.data(_ROLE_PAGE_INDEX)
        legal = set(self._legal_positions_fn(slot))
        if isinstance(src_page_idx, int):
            legal.discard(src_page_idx)
        self._dragging_slot = slot
        self._legal_indices = legal
        self._highlight_legal_rows()

        mime = QMimeData()
        mime.setData(_MIME_STAGE_SLOT, slot.encode("utf-8"))
        drag = QDrag(self)
        drag.setMimeData(mime)
        try:
            drag.exec(Qt.DropAction.MoveAction)
        finally:
            self._clear_drag_highlights()

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasFormat(_MIME_STAGE_SLOT):
            event.acceptProposedAction()
            return
        event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if not event.mimeData().hasFormat(_MIME_STAGE_SLOT):
            event.ignore()
            return
        item = self.itemAt(event.position().toPoint())
        page_idx = item.data(_ROLE_PAGE_INDEX) if item is not None else None
        hover_idx = page_idx if isinstance(page_idx, int) and page_idx in self._legal_indices else None
        self._highlight_legal_rows(hover_idx)
        event.acceptProposedAction()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self._highlight_legal_rows(None)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        if not event.mimeData().hasFormat(_MIME_STAGE_SLOT):
            event.ignore()
            return
        raw = bytes(event.mimeData().data(_MIME_STAGE_SLOT)).decode("utf-8", errors="ignore")
        item = self.itemAt(event.position().toPoint())
        target_idx = item.data(_ROLE_PAGE_INDEX) if item is not None else None
        legal = set(self._legal_indices)
        self._clear_drag_highlights()
        if not raw:
            event.ignore()
            return
        if not isinstance(target_idx, int) or target_idx not in legal:
            event.ignore()
            self.illegalDropRejected.emit(raw, target_idx if isinstance(target_idx, int) else -1)
            return
        event.acceptProposedAction()
        self.stageMoveRequested.emit(raw, target_idx)

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.setStyleSheet(
            f"QListWidget {{ background: transparent; border: none; outline: 0; }}"
            f"QListWidget::item {{ background: transparent; border: none; }}"
            f"QListWidget::item:selected {{ background: transparent; }}"
        )
        for lbl in self._group_labels:
            lbl.setStyleSheet(f"color: {palette.text_muted}; font-weight: 600; background: transparent;")
        for i in range(self.count()):
            item = self.item(i)
            widget = self.itemWidget(item) if item is not None else None
            if isinstance(widget, _StageRowWidget):
                widget.apply_palette(palette)
                item.setSizeHint(QSize(0, max(82, widget.sizeHint().height())))


class _DependencyTab(QWidget):
    """Tab 0: stage metadata, dependencies, legal reorder info, and live sub-ops editor."""

    subOpChanged = pyqtSignal(str, str)

    def __init__(self, tr: Translator, palette: Palette, parent: QWidget | None = None):
        super().__init__(parent)
        self._tr = tr
        self._palette = palette
        self._syncing = False
        self._busy = False
        self._cards: list[QFrame] = []
        self._section_labels: list[QLabel] = []
        self._value_labels: list[tuple[QLabel, bool, bool]] = []
        self._subop_combos: list[ChoiceBox] = []

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 4, 4, 24)
        self._layout.setSpacing(12)
        self._empty_label = self._info_label(
            tr("选择左侧阶段查看依赖与子操作", "Select a stage on the left to inspect"),
            muted=True,
        )
        self._layout.addWidget(self._empty_label)
        self._layout.addStretch(1)

    def _clear(self) -> None:
        self._cards.clear()
        self._section_labels.clear()
        self._value_labels.clear()
        self._subop_combos.clear()
        while self._layout.count():
            item = self._layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _add_section(self, title: str, card: QFrame) -> None:
        heading = QLabel(title, self)
        heading.setObjectName("sectionTitle")
        heading.setStyleSheet(f"color: {self._palette.text_muted}; background: transparent;")
        self._section_labels.append(heading)
        self._cards.append(card)
        self._layout.addWidget(heading)
        self._layout.addWidget(card)

    def _info_label(self, text: str, *, mono: bool = False, muted: bool = False) -> QLabel:
        lbl = QLabel(text, self)
        lbl.setWordWrap(True)
        lbl.setMinimumWidth(0)
        self._style_info_label(lbl, mono=mono, muted=muted)
        self._value_labels.append((lbl, mono, muted))
        return lbl

    def _style_info_label(self, lbl: QLabel, *, mono: bool, muted: bool) -> None:
        color = self._palette.text_muted if muted else self._palette.text_main
        font = f"font-family: {MONO_FONT};" if mono else ""
        lbl.setStyleSheet(f"color: {color}; {font} background: transparent;")

    def update_stage(
        self,
        summary: StageSummary | None,
        dep: DependencyInfo | None,
        legal_indices: tuple[int, ...],
        page_specs: Sequence[StageSpec],
    ) -> None:
        self._syncing = True
        self._clear()
        if summary is None or dep is None:
            self._empty_label = self._info_label(
                self._tr("选择左侧阶段查看依赖与子操作", "Select a stage on the left to inspect"),
                muted=True,
            )
            self._layout.addWidget(self._empty_label)
            self._layout.addStretch(1)
            self._syncing = False
            return

        self._build_meta_section(summary, legal_indices, page_specs)
        self._build_io_section(dep)
        self._build_downstream_section(dep)
        self._build_subops_section(summary.sub_operations)
        self._layout.addStretch(1)
        self._syncing = False

    def _build_meta_section(
        self,
        summary: StageSummary,
        legal_indices: tuple[int, ...],
        page_specs: Sequence[StageSpec],
    ) -> None:
        card = SettingCard(self._palette, self)
        title = f"{self._tr(summary.title_cn, summary.title_en)} ({summary.slot})"
        card.add_row(self._tr("阶段", "Stage"), self._info_label(title, mono=True))
        card.add_row(self._tr("坐标空间", "Coord space"), self._info_label(summary.coord_space, mono=True))
        group_text = summary.reorder_group or self._tr("固定（不可重排）", "Fixed (non-reorderable)")
        card.add_row(self._tr("重排分组", "Reorder group"), self._info_label(group_text, mono=True))
        if summary.lock_reason:
            card.add_row(self._tr("锁定说明", "Lock reason"), self._info_label(summary.lock_reason, muted=True))

        if len(legal_indices) > 1:
            names = [f"#{i} ({page_specs[i].stage_id})" for i in legal_indices if 0 <= i < len(page_specs)]
            order_text = ", ".join(names)
        elif summary.reorder_group:
            order_text = self._tr("当前串行组内仅 1 个阶段，保持原位", "Single stage in serial group; fixed position")
        else:
            order_text = summary.lock_reason or self._tr("固定拓扑边界，禁止跨阶段移动", "Fixed topology boundary")
        card.add_row(self._tr("合法重排位置", "Legal reorder positions"), self._info_label(order_text, muted=len(legal_indices) <= 1))
        self._add_section(self._tr("阶段元信息", "Stage Metadata"), card)

    def _build_io_section(self, dep: DependencyInfo) -> None:
        in_card = SettingCard(self._palette, self)
        if not dep.input_sources:
            in_card.add_row(self._tr("输入", "Inputs"), self._info_label("--", muted=True))
        for src in dep.input_sources:
            detail = f"{src.producer} · {src.port_type} · {src.coord_space}"
            if src.effective_bypass_source:
                detail += self._tr(
                    f"  [直通源: {src.effective_bypass_source}]",
                    f"  [Bypass -> {src.effective_bypass_source}]",
                )
            in_card.add_row(src.port_name, self._info_label(detail, mono=True))
        self._add_section(self._tr("输入来源", "Input Sources"), in_card)

        out_card = SettingCard(self._palette, self)
        if not dep.output_consumers:
            out_card.add_row(self._tr("输出", "Outputs"), self._info_label("--", muted=True))
        for out in dep.output_consumers:
            target = ", ".join(out.consumers) if out.consumers else self._tr("终态输出", "Terminal output")
            out_card.add_row(out.port_name, self._info_label(target, mono=True))
        self._add_section(self._tr("输出消费方", "Output Consumers"), out_card)

    def _build_downstream_section(self, dep: DependencyInfo) -> None:
        card = SettingCard(self._palette, self)
        downstream = ", ".join(dep.downstream_slots) if dep.downstream_slots else self._tr("无下游阶段", "None")
        card.add_row(self._tr("下游阶段", "Downstream"), self._info_label(downstream, mono=True))
        card.add_row(
            self._tr("影响范围", "Affected pages"),
            self._info_label(self._tr(dep.affected_summary_cn, dep.affected_summary_en)),
        )
        self._add_section(self._tr("下游影响", "Downstream Impact"), card)

    def _build_subops_section(self, sub_ops: Sequence[SubOperationSummary]) -> None:
        card = SettingCard(self._palette, self)
        if not sub_ops:
            card.add_row(
                self._tr("子操作", "Sub-operations"),
                self._info_label(self._tr("该阶段无独立子操作槽位", "No configurable sub-ops"), muted=True),
            )
            self._add_section(self._tr("子操作配置", "Sub-operations"), card)
            return

        for sub in sub_ops:
            wrap = QWidget(card)
            row = QHBoxLayout(wrap)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            box = _compact_combo(ChoiceBox(wrap), 8)
            impls = sub.available_impls or ("builtin",)
            for impl in impls:
                box.addItem(impl, impl)
            idx = box.findData(sub.current_impl)
            if idx < 0:
                box.addItem(sub.current_impl, sub.current_impl)
                idx = box.count() - 1
            box.setCurrentIndex(idx)
            box.setEnabled((not self._busy) and len(impls) > 1)
            box.currentIndexChanged.connect(
                lambda _i, op=sub.op_slot, c=box: self._on_subop_changed(op, c)
            )
            self._subop_combos.append(box)
            row.addWidget(box, 1)

            rec = sub.last_op_record
            meta = f"{rec.get('status', 'ok')} · {float(rec.get('ms', 0.0)):.1f} ms" if rec else "--"
            row.addWidget(self._info_label(meta, mono=True, muted=True))
            card.add_row(sub.op_slot, wrap)
        self._add_section(self._tr("子操作配置", "Sub-operations"), card)

    def _on_subop_changed(self, op_slot: str, combo: ChoiceBox) -> None:
        if self._syncing:
            return
        impl = combo.currentData()
        if isinstance(impl, str):
            self.subOpChanged.emit(op_slot, impl)

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        for box in self._subop_combos:
            box.setEnabled((not busy) and box.count() > 1)

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        for lbl in self._section_labels:
            lbl.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        for lbl, mono, muted in self._value_labels:
            self._style_info_label(lbl, mono=mono, muted=muted)
        for card in self._cards:
            if hasattr(card, "apply_palette"):
                card.apply_palette(palette)


class _ABCompareTab(QWidget):
    """Tab 1: read-only A/B comparison controls, metrics, stage diff table, and preview."""

    runRequested = pyqtSignal()
    adoptRequested = pyqtSignal(str)
    clearRequested = pyqtSignal()

    def __init__(self, tr: Translator, palette: Palette, parent: QWidget | None = None):
        super().__init__(parent)
        self._tr = tr
        self._palette = palette
        self._busy = False
        self._mode = "diff"
        self._comparison: ABComparison | None = None
        self._outcome_a: PageOutcome | None = None
        self._outcome_b: PageOutcome | None = None
        self._preview_jobs = FileJobs(self)
        self.destroyed.connect(self._preview_jobs.close)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._submit_preview)
        self._section_labels: list[QLabel] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 4, 24)
        layout.setSpacing(12)

        self._build_selector_card(layout)
        self._build_summary_card(layout)
        self._build_stage_table(layout)
        self._build_preview_card(layout)
        layout.addStretch(1)
        self.apply_palette(palette)

    def _build_selector_card(self, layout: QVBoxLayout) -> None:
        self.selector_card = SettingCard(self._palette, self)
        self.combo_a = _compact_combo(ChoiceBox(self), 10)
        self.combo_b = _compact_combo(ChoiceBox(self), 10)
        self.selector_card.add_row(self._tr("方案 A", "Scheme A"), self.combo_a)
        self.selector_card.add_row(self._tr("方案 B", "Scheme B"), self.combo_b)
        layout.addWidget(self.selector_card)

        self.action_bar = _FlowWrapBar(6, 6, self)
        self.btn_run = QPushButton(self._tr("开始对比", "Run A/B"), self.action_bar)
        self.btn_run.setProperty("variant", "primary")
        self.btn_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_run.clicked.connect(self.runRequested.emit)

        self.btn_adopt_a = QPushButton(self._tr("采用 A", "Adopt A"), self.action_bar)
        self.btn_adopt_a.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_adopt_a.setEnabled(False)
        self.btn_adopt_a.clicked.connect(lambda: self.adoptRequested.emit("a"))

        self.btn_adopt_b = QPushButton(self._tr("采用 B", "Adopt B"), self.action_bar)
        self.btn_adopt_b.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_adopt_b.setEnabled(False)
        self.btn_adopt_b.clicked.connect(lambda: self.adoptRequested.emit("b"))

        self.btn_clear = QPushButton(self._tr("清除", "Clear"), self.action_bar)
        self.btn_clear.setProperty("variant", "ghost")
        self.btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clear.clicked.connect(self.clearRequested.emit)

        for btn in (self.btn_run, self.btn_adopt_a, self.btn_adopt_b, self.btn_clear):
            self.action_bar.add_widget(btn)
        layout.addWidget(self.action_bar)

    def _build_summary_card(self, layout: QVBoxLayout) -> None:
        self.summary_card = QFrame(self)
        self.summary_card.setObjectName("card")
        box = QVBoxLayout(self.summary_card)
        box.setContentsMargins(12, 10, 12, 10)
        self.summary_label = QLabel(
            self._tr(
                "选择两组方案并点击「开始对比」以只读方式比较当前页覆盖率、耗时与像素差异。",
                "Choose A and B then click Run A/B to compare coverage, timings, and diffs read-only.",
            ),
            self.summary_card,
        )
        self.summary_label.setWordWrap(True)
        box.addWidget(self.summary_label)
        layout.addWidget(self.summary_card)

    def _build_stage_table(self, layout: QVBoxLayout) -> None:
        head = QLabel(self._tr("逐阶段对比", "Per-stage Comparison"), self)
        head.setObjectName("sectionTitle")
        self._section_labels.append(head)
        layout.addWidget(head)

        self.stage_table = QTableWidget(0, 6, self)
        self.stage_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.stage_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.stage_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.stage_table.verticalHeader().setVisible(False)
        self.stage_table.setMinimumHeight(130)
        self.stage_table.setMaximumHeight(240)
        self.stage_table.setHorizontalHeaderLabels([
            self._tr("阶段", "Stage"),
            self._tr("算法 A", "Algo A"),
            self._tr("算法 B", "Algo B"),
            self._tr("耗时 A", "Time A"),
            self._tr("耗时 B", "Time B"),
            self._tr("缓存 A/B", "Cache A/B"),
        ])
        hdr = self.stage_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, 6):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.stage_table)

    def _build_preview_card(self, layout: QVBoxLayout) -> None:
        head = QLabel(self._tr("视觉对比预览", "Visual Comparison Preview"), self)
        head.setObjectName("sectionTitle")
        self._section_labels.append(head)
        layout.addWidget(head)

        self.mode_bar = _FlowWrapBar(6, 6, self)
        self.mode_buttons: dict[str, QPushButton] = {}
        modes = (
            ("a", "A", "A"),
            ("b", "B", "B"),
            ("side_by_side", "并排 A|B", "Side-by-side A|B"),
            ("diff", "差异", "Diff"),
        )
        for key, cn, en in modes:
            btn = QPushButton(self._tr(cn, en), self.mode_bar)
            btn.setProperty("variant", "compact")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, k=key: self.set_preview_mode(k))
            self.mode_buttons[key] = btn
            self.mode_bar.add_widget(btn)

        overlay_wrap = QWidget(self.mode_bar)
        ov_lay = QHBoxLayout(overlay_wrap)
        ov_lay.setContentsMargins(6, 0, 0, 0)
        ov_lay.setSpacing(6)
        self.overlay_label = QLabel(self._tr("蒙版叠加", "Mask overlay"), overlay_wrap)
        self.overlay_toggle = ToggleSwitch(self._palette, overlay_wrap)
        self.overlay_toggle.setChecked(True)
        self.overlay_toggle.toggled.connect(lambda _v: self._render_preview())
        ov_lay.addWidget(self.overlay_label)
        ov_lay.addWidget(self.overlay_toggle)
        self.mode_bar.add_widget(overlay_wrap)
        layout.addWidget(self.mode_bar)

        self.preview_frame = QFrame(self)
        self.preview_frame.setObjectName("card")
        pf_lay = QVBoxLayout(self.preview_frame)
        pf_lay.setContentsMargins(8, 8, 8, 8)
        self.preview_label = QLabel(self._tr("暂无对比预览", "No comparison preview"), self.preview_frame)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumHeight(180)
        self.preview_label.setWordWrap(True)
        pf_lay.addWidget(self.preview_label)
        layout.addWidget(self.preview_frame)
        self._sync_mode_buttons()

    def set_presets(self, presets: Sequence[PresetEntry]) -> None:
        cur_a, cur_b = self.combo_a.currentData(), self.combo_b.currentData()
        self.combo_a.blockSignals(True)
        self.combo_b.blockSignals(True)
        self.combo_a.clear()
        self.combo_b.clear()

        self.combo_a.addItem(self._tr("当前页面结果", "Current page outcome"), "__current_outcome__")
        self.combo_a.addItem(self._tr("当前流水线配置", "Current pipeline config"), "__current_cfg__")
        self.combo_b.addItem(self._tr("当前流水线配置", "Current pipeline config"), "__current_cfg__")
        for entry in presets:
            tag = self._tr("内置", "Built-in") if entry.source == "builtin" else self._tr("用户", "User")
            label = f"{entry.name} [{tag}]"
            self.combo_a.addItem(label, entry)
            self.combo_b.addItem(label, entry)

        self._restore_combo(self.combo_a, cur_a, 0)
        self._restore_combo(self.combo_b, cur_b, 0)
        self.combo_a.blockSignals(False)
        self.combo_b.blockSignals(False)

    @staticmethod
    def _restore_combo(box: ChoiceBox, prev_data: Any, fallback: int) -> None:
        if prev_data is not None:
            for i in range(box.count()):
                val = box.itemData(i)
                if val == prev_data or (
                    isinstance(val, PresetEntry)
                    and isinstance(prev_data, PresetEntry)
                    and val.preset_id == prev_data.preset_id
                ):
                    box.setCurrentIndex(i)
                    return
        box.setCurrentIndex(min(fallback, max(0, box.count() - 1)))

    def set_result(self, comp: ABComparison, outcome_a: PageOutcome, outcome_b: PageOutcome) -> None:
        self._comparison = comp
        self._outcome_a = outcome_a
        self._outcome_b = outcome_b
        self.btn_adopt_a.setEnabled(not self._busy)
        self.btn_adopt_b.setEnabled(not self._busy)

        first_diff = comp.first_diff_stage or self._tr("无差异", "None")
        self.summary_label.setText(
            self._tr(
                f"A ({comp.label_a}): 覆盖 {comp.mask_px_a:,} px ({comp.coverage_pct_a:.2f}%) · 耗时 {comp.elapsed_ms_a:.1f} ms · 缓存命中 {comp.cache_hits_a}\n"
                f"B ({comp.label_b}): 覆盖 {comp.mask_px_b:,} px ({comp.coverage_pct_b:.2f}%) · 耗时 {comp.elapsed_ms_b:.1f} ms · 缓存命中 {comp.cache_hits_b}\n"
                f"蒙版差异: {comp.mask_diff_px:,} px（仅 A: {comp.only_a_px:,} / 仅 B: {comp.only_b_px:,}） · 成图差异: {comp.result_diff_px:,} px · 首个分歧阶段: {first_diff}",
                f"A ({comp.label_a}): {comp.mask_px_a:,} px ({comp.coverage_pct_a:.2f}%) · {comp.elapsed_ms_a:.1f} ms · {comp.cache_hits_a} hit(s)\n"
                f"B ({comp.label_b}): {comp.mask_px_b:,} px ({comp.coverage_pct_b:.2f}%) · {comp.elapsed_ms_b:.1f} ms · {comp.cache_hits_b} hit(s)\n"
                f"Mask diff: {comp.mask_diff_px:,} px (A only: {comp.only_a_px:,} / B only: {comp.only_b_px:,}) · Result diff: {comp.result_diff_px:,} px · First diff: {first_diff}",
            )
        )
        self._populate_stage_table(comp)
        self._render_preview()

    def _populate_stage_table(self, comp: ABComparison) -> None:
        self.stage_table.setRowCount(len(comp.stage_rows))
        p = self._palette
        for r_idx, row in enumerate(comp.stage_rows):
            t_a = f"{row.elapsed_ms_a:.1f} ms" if row.elapsed_ms_a is not None else "--"
            t_b = f"{row.elapsed_ms_b:.1f} ms" if row.elapsed_ms_b is not None else "--"
            c_a = "hit" if row.cache_hit_a else ("run" if row.cache_hit_a is False else "-")
            c_b = "hit" if row.cache_hit_b else ("run" if row.cache_hit_b is False else "-")
            vals = (row.slot, row.algorithm_a, row.algorithm_b, t_a, t_b, f"{c_a} / {c_b}")
            for c_idx, text in enumerate(vals):
                cell = QTableWidgetItem(text)
                if row.differs:
                    cell.setBackground(QBrush(QColor(p.heat_mid_bg)))
                    cell.setForeground(QBrush(QColor(p.heat_mid_text)))
                self.stage_table.setItem(r_idx, c_idx, cell)

    def clear_result(self) -> None:
        self._comparison = None
        self._outcome_a = None
        self._outcome_b = None
        self._cancel_preview()
        self.btn_adopt_a.setEnabled(False)
        self.btn_adopt_b.setEnabled(False)
        self.stage_table.setRowCount(0)
        self.preview_label.setPixmap(QPixmap())
        self.preview_label.setText(self._tr("暂无对比预览", "No comparison preview"))
        self.summary_label.setText(
            self._tr(
                "选择两组方案并点击「开始对比」以只读方式比较当前页覆盖率、耗时与像素差异。",
                "Choose A and B then click Run A/B to compare coverage, timings, and diffs read-only.",
            )
        )

    def set_preview_mode(self, mode: str) -> None:
        if mode not in self.mode_buttons:
            return
        self._mode = mode
        self._sync_mode_buttons()
        self._render_preview()

    def _sync_mode_buttons(self) -> None:
        for key, btn in self.mode_buttons.items():
            _set_active_prop(btn, key == self._mode)

    def _cancel_preview(self):
        self._preview_timer.stop()
        self._preview_jobs.cancel("ab_preview")

    def _render_preview(self) -> None:
        self._cancel_preview()
        self.preview_label.clear()
        if self._outcome_a is not None and self._outcome_b is not None:
            self._preview_timer.start(16)

    def _submit_preview(self):
        if self._outcome_a is None or self._outcome_b is None:
            return
        la, lb = self._outcome_a.layers, self._outcome_b.layers
        if la is None or lb is None:
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.setText(self._tr("至少一侧未生成图像图层，无法渲染对比预览。", "Missing image layers on one side."))
            return
        if la.base.shape != lb.base.shape:
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.setText(self._tr("A/B 图像尺寸不一致，无法叠加对比。", "A/B image dimensions differ."))
            return

        overlay = self.overlay_toggle.isChecked()
        mode = self._mode
        width = max(120, self.preview_label.width() - 8)
        height = max(160, min(360, int(width * 0.75)))

        def prepare(stop):
            if stop.is_set():
                return None
            rgb = _ABCompareTab._compose_preview_rgb(la, lb, mode, overlay)
            if stop.is_set():
                return None
            image = qimage(np.ascontiguousarray(rgb, dtype=np.uint8))
            return image.scaled(width, height, Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation)

        def display(image):
            if image is not None:
                self.preview_label.setPixmap(QPixmap.fromImage(image))

        self._preview_jobs.submit("ab_preview", prepare, display)

    def fail(self, exc, task):
        log("warning", "ab_preview_failed", reason=type(exc).__name__)
        self.preview_label.setText(self._tr("对比预览生成失败", "Comparison preview failed"))

    @staticmethod
    def _compose_preview_rgb(la: PageLayers, lb: PageLayers, mode: str, overlay: bool) -> np.ndarray:
        if mode == "a":
            if overlay:
                return build_ab_diff_overlay(la, lb, "overlay_a")
            return la.flattened if la.flattened is not None else la.base
        if mode == "b":
            if overlay:
                return build_ab_diff_overlay(la, lb, "overlay_b")
            return lb.flattened if lb.flattened is not None else lb.base
        if mode == "side_by_side":
            left = build_ab_diff_overlay(la, lb, "overlay_a") if overlay else (la.flattened if la.flattened is not None else la.base)
            right = build_ab_diff_overlay(la, lb, "overlay_b") if overlay else (lb.flattened if lb.flattened is not None else lb.base)
            return _combine_side_by_side(left, right)
        return build_ab_diff_overlay(la, lb, "diff")

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._outcome_a is not None and event.size().width() != event.oldSize().width():
            self._cancel_preview()
            self._preview_timer.start(80)

    def set_busy(self, busy: bool, *, allow_adopt: bool | None = None) -> None:
        self._busy = busy
        self.btn_run.setEnabled(not busy)
        self.combo_a.setEnabled(not busy)
        self.combo_b.setEnabled(not busy)
        can_adopt = (not busy) if allow_adopt is None else allow_adopt
        has_res = self._comparison is not None
        self.btn_adopt_a.setEnabled(can_adopt and has_res)
        self.btn_adopt_b.setEnabled(can_adopt and has_res)

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.selector_card.apply_palette(palette)
        self.overlay_toggle.apply_palette(palette)
        self.overlay_label.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        self.summary_label.setStyleSheet(f"color: {palette.text_main}; background: transparent;")
        self.preview_label.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        for lbl in self._section_labels:
            lbl.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        if self._comparison is not None:
            self._populate_stage_table(self._comparison)


class _DiagnosticsTab(QWidget):
    """Tab 2: per-page diagnostics, empty-mask root cause, and workflow jump buttons."""

    openPairingRequested = pyqtSignal()
    openEditorRequested = pyqtSignal()
    dryRunRequested = pyqtSignal()

    def __init__(self, tr: Translator, palette: Palette, parent: QWidget | None = None):
        super().__init__(parent)
        self._tr = tr
        self._palette = palette
        self._section_labels: list[QLabel] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 4, 24)
        layout.setSpacing(12)

        self._build_page_header(layout)
        self._build_cause_card(layout)
        self._build_evidence_card(layout)
        self._build_actions(layout)
        layout.addStretch(1)

        self.set_diagnostics(None, "")
        self.apply_palette(palette)

    def _build_page_header(self, layout: QVBoxLayout) -> None:
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(8)
        self.page_label = _ElidedLabel(self)
        self.page_label.setObjectName("subTitle")
        self.pair_pill = StatusPill(self._tr("未选择", "None"), "neutral", self._palette, self)
        bar.addWidget(self.page_label, 1)
        bar.addWidget(self.pair_pill)
        layout.addLayout(bar)

    def _build_cause_card(self, layout: QVBoxLayout) -> None:
        self.cause_card = QFrame(self)
        self.cause_card.setObjectName("card")
        box = QVBoxLayout(self.cause_card)
        box.setContentsMargins(12, 10, 12, 10)
        box.setSpacing(6)

        top = QHBoxLayout()
        self.status_pill = StatusPill(self._tr("未运行", "Idle"), "neutral", self._palette, self)
        self.code_label = QLabel("--", self.cause_card)
        self.code_label.setObjectName("mono")
        top.addWidget(self.status_pill)
        top.addWidget(self.code_label)
        top.addStretch(1)
        box.addLayout(top)

        self.reason_label = QLabel(self._tr("运行页面或选择已有结果后显示诊断结论。", "Run or select a page to inspect diagnostics."), self.cause_card)
        self.reason_label.setWordWrap(True)
        box.addWidget(self.reason_label)

        self.missing_label = QLabel("", self.cause_card)
        self.missing_label.setWordWrap(True)
        self.missing_label.hide()
        box.addWidget(self.missing_label)
        layout.addWidget(self.cause_card)

    def _build_evidence_card(self, layout: QVBoxLayout) -> None:
        head = QLabel(self._tr("证据明细", "Diagnostic Evidence"), self)
        head.setObjectName("sectionTitle")
        self._section_labels.append(head)
        layout.addWidget(head)

        self.evidence_card = SettingCard(self._palette, self)
        self._ev_labels: dict[str, QLabel] = {}
        rows = (
            ("route", self._tr("实际路线", "Actual route")),
            ("objs", self._tr("底图 / 顶图检测数量", "Base / Top detections")),
            ("prior", self._tr("所用先验", "Prior signal")),
            ("valid", self._tr("对齐有效区", "Aligned valid bounds")),
            ("output", self._tr("输出覆盖像素", "Output coverage")),
        )
        for key, title in rows:
            lbl = QLabel("--", self.evidence_card)
            lbl.setWordWrap(True)
            lbl.setObjectName("mono")
            self._ev_labels[key] = lbl
            self.evidence_card.add_row(title, lbl)
        layout.addWidget(self.evidence_card)

    def _build_actions(self, layout: QVBoxLayout) -> None:
        self.action_bar = _FlowWrapBar(6, 6, self)
        self.btn_open_pairing = QPushButton(self._tr("打开手动配对", "Manual Pairing"), self.action_bar)
        self.btn_open_pairing.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open_pairing.clicked.connect(self.openPairingRequested.emit)

        self.btn_open_editor = QPushButton(self._tr("前往编辑器复核", "Open in Editor"), self.action_bar)
        self.btn_open_editor.setProperty("variant", "primary")
        self.btn_open_editor.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open_editor.clicked.connect(self.openEditorRequested.emit)

        self.btn_rerun_page = QPushButton(self._tr("重新试运行", "Re-run Page"), self.action_bar)
        self.btn_rerun_page.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_rerun_page.clicked.connect(self.dryRunRequested.emit)

        for btn in (self.btn_open_pairing, self.btn_open_editor, self.btn_rerun_page):
            self.action_bar.add_widget(btn)
        layout.addWidget(self.action_bar)

    def set_diagnostics(self, diag: PageDiagnostics | None, page_name: str = "") -> None:
        self.page_label.setText(page_name or self._tr("未选择页面", "No page selected"))
        self.page_label.setToolTip(page_name)
        if diag is None:
            self.pair_pill.setText(self._tr("未选择", "None"))
            self.pair_pill.set_tone("neutral", self._palette)
            self.status_pill.setText(self._tr("未运行", "Idle"))
            self.status_pill.set_tone("neutral", self._palette)
            self.code_label.setText("--")
            self.reason_label.setText(
                self._tr("运行页面或选择已有结果后显示诊断结论。", "Run or select a page to inspect diagnostics.")
            )
            self.missing_label.clear()
            self.missing_label.hide()
            for lbl in self._ev_labels.values():
                lbl.setText("--")
            return

        pair_text, pair_tone = _pair_badge_meta(diag.pair_status, self._tr)
        self.pair_pill.setText(pair_text)
        self.pair_pill.set_tone(pair_tone, self._palette)

        st_text, st_tone = self._diag_status_meta(diag)
        self.status_pill.setText(st_text)
        self.status_pill.set_tone(st_tone, self._palette)
        self.code_label.setText(diag.reason_code)
        self.reason_label.setText(self._tr(diag.reason_cn, diag.reason_en))

        if diag.missing_stats:
            missing_txt = self._tr("缺失统计字段：", "Missing stats: ") + ", ".join(diag.missing_stats)
            self.missing_label.setText(missing_txt)
            self.missing_label.show()
        else:
            self.missing_label.clear()
            self.missing_label.hide()

        self._ev_labels["route"].setText(
            f"{diag.actual_route or '--'}  (align: {diag.align_route or '--'})"
        )
        self._ev_labels["objs"].setText(f"{_fmt_int(diag.raw_objs)} / {_fmt_int(diag.top_objs)}")
        self._ev_labels["prior"].setText(
            f"{_fmt_bool(diag.prior_used, self._tr)} · {_fmt_int(diag.prior_px)} px "
            f"(in_valid: {_fmt_int(diag.prior_in_valid_px)} px)"
        )
        self._ev_labels["valid"].setText(f"{diag.valid_pct:.2f}%" if diag.valid_pct is not None else "--")
        self._ev_labels["output"].setText(
            f"mask={_fmt_int(diag.mask_px)} px · oob={_fmt_int(diag.oob_px)} px · "
            f"rooms={_fmt_int(diag.rooms)} · ink={_fmt_int(diag.recovered_ink_px)} · "
            f"oob_plain={_fmt_int(diag.oob_plain_px)}"
        )

    def _diag_status_meta(self, diag: PageDiagnostics) -> tuple[str, str]:
        if diag.reason_code == "inference_failure":
            return self._tr("推理失败 / 降级", "Inference failure"), "low"
        if diag.reason_code == "manual_blank":
            return self._tr("手动空白工程", "Manual blank"), "neutral"
        if diag.reason_code == "undetermined":
            return self._tr("空蒙版 · 原因未确定", "Empty · Undetermined"), "mid"
        if diag.is_empty_mask:
            return self._tr("空蒙版 · 需复核", "Empty · Needs review"), "mid"
        if diag.needs_review:
            return self._tr("需人工复核", "Needs review"), "mid"
        return self._tr("正常覆盖", "Normal coverage"), "high"

    def set_busy(self, busy: bool) -> None:
        self.btn_rerun_page.setEnabled(not busy)

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.pair_pill.apply_palette(palette)
        self.status_pill.apply_palette(palette)
        self.evidence_card.apply_palette(palette)
        self.page_label.setStyleSheet(f"color: {palette.text_main}; font-weight: 600; background: transparent;")
        self.code_label.setStyleSheet(
            f"color: {palette.text_subtle}; font-family: {MONO_FONT}; background: transparent;"
        )
        self.reason_label.setStyleSheet(f"color: {palette.text_main}; background: transparent;")
        self.missing_label.setStyleSheet(
            f"background-color: {palette.heat_mid_bg}; color: {palette.heat_mid_text}; "
            f"border-radius: 6px; padding: 4px 8px; font-family: {MONO_FONT};"
        )
        for lbl in self._section_labels:
            lbl.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        for lbl in self._ev_labels.values():
            lbl.setStyleSheet(f"color: {palette.text_main}; font-family: {MONO_FONT}; background: transparent;")


class PipelinePanel(QWidget):
    """Unified Pipeline Management view for stage control, ordering, A/B compare, and diagnostics."""

    configChanged = pyqtSignal(object, str)
    presetSelected = pyqtSignal(object)
    presetSaveRequested = pyqtSignal(str, bool)
    presetDuplicateRequested = pyqtSignal(object, str)
    presetImportRequested = pyqtSignal()
    presetExportRequested = pyqtSignal()
    resetDefaultRequested = pyqtSignal()
    dryRunRequested = pyqtSignal()
    abCompareRequested = pyqtSignal(object, object, str, str)
    adoptConfigRequested = pyqtSignal(object, str)
    openPairingRequested = pyqtSignal()
    openEditorRequested = pyqtSignal()

    def __init__(
        self,
        tr: Translator | None = None,
        palette: Palette | None = None,
        parent: QWidget | None = None,
        *, initial_presets: Sequence[PresetEntry] | None = None,
    ):
        super().__init__(parent)
        self._tr: Translator = tr or (lambda cn, _en: cn)
        self._palette = palette or DARK_PALETTE
        self._syncing = False
        self._busy = False
        self._allow_config_when_busy = False
        self._cfg = ConfigV2()
        self._baseline_cfg: ConfigV2 | None = None
        self._reports: tuple[StageReport, ...] = ()
        self._pairs: tuple[Any, ...] = ()
        self._edited_count = 0
        self._presets: list[PresetEntry] = []
        self._active_preset_id: str | None = None
        self._custom_page_specs: tuple[StageSpec, ...] | None = None
        self._active_specs: list[StageSpec] = []
        self._summaries: list[StageSummary] = []
        self._summary_by_slot: dict[str, StageSummary] = {}
        self._selected_slot: str | None = None
        self._last_sharpen_level = "medium"
        self._ab_cfg_a: ConfigV2 | None = None
        self._ab_cfg_b: ConfigV2 | None = None
        self._ab_label_a = "A"
        self._ab_label_b = "B"

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(10)

        self._build_header(root)
        self._build_preset_bar(root)
        self._build_cost_banner(root)
        self._build_conflict_banner(root)
        self._build_body_splitter(root)
        self._expose_tab_aliases()

        self.set_state(self._cfg, presets=initial_presets)
        self.apply_palette(self._palette)

    def _build_header(self, root: QVBoxLayout) -> None:
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(10)
        self.title_label = QLabel(self._tr("流水线管理", "Pipeline"), self)
        self.title_label.setObjectName("pageTitle")
        self.digest_pill = StatusPill("Plan --------", "neutral", self._palette, self)
        bar.addWidget(self.title_label)
        bar.addWidget(self.digest_pill)
        bar.addStretch(1)
        root.addLayout(bar)

    def _build_preset_bar(self, root: QVBoxLayout) -> None:
        self.preset_bar = _FlowWrapBar(6, 6, self)
        self.preset_combo = _compact_combo(ChoiceBox(self.preset_bar), 12)
        self.preset_combo.setMinimumWidth(148)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_combo_changed)
        self.preset_bar.add_widget(self.preset_combo)

        self.btn_duplicate = self._bar_btn(self._tr("复制", "Duplicate"), self._on_duplicate_clicked)
        self.btn_save_preset = self._bar_btn(self._tr("保存预设", "Save preset"), self._on_save_clicked, primary=True)
        self.btn_import_preset = self._bar_btn(self._tr("导入", "Import"), self.presetImportRequested.emit)
        self.btn_export_preset = self._bar_btn(self._tr("导出", "Export"), self.presetExportRequested.emit)
        self.btn_reset_default = self._bar_btn(self._tr("恢复默认", "Reset"), self.resetDefaultRequested.emit)
        self.btn_dry_run = self._bar_btn(self._tr("试运行当前页", "Dry-run"), self.dryRunRequested.emit, primary=True)
        self.btn_ab_compare = self._bar_btn(self._tr("A/B 对比", "Compare A/B"), self._on_open_ab_tab)
        self.btn_filter = self._bar_btn(self._tr("对比度 +10%", "Contrast +10%"), self._toggle_filter)
        root.addWidget(self.preset_bar)

    def _toggle_filter(self):
        enabled = not any(row[0] == "enhance.filter" for row in self._cfg.operations)
        self._apply_override_and_emit(dict(slot="enhance.filter", implementation="builtin.contrast",
                                           version="1", enabled=enabled), "toggle:enhance.filter")

    def _bar_btn(self, label: str, slot_fn: Callable[[], Any], *, primary: bool = False) -> QPushButton:
        btn = QPushButton(label, self.preset_bar)
        if primary:
            btn.setProperty("variant", "primary")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(slot_fn)
        self.preset_bar.add_widget(btn)
        return btn

    def _build_cost_banner(self, root: QVBoxLayout) -> None:
        self.cost_banner = QFrame(self)
        self.cost_banner.setObjectName("costBanner")
        lay = QHBoxLayout(self.cost_banner)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(8)
        self.cost_pill = StatusPill(self._tr("成本预估", "Cost"), "neutral", self._palette, self.cost_banner)
        self.cost_label = QLabel("", self.cost_banner)
        self.cost_label.setWordWrap(True)
        self.cost_label.setMinimumWidth(0)
        lay.addWidget(self.cost_pill)
        lay.addWidget(self.cost_label, 1)
        root.addWidget(self.cost_banner)

    def _build_conflict_banner(self, root: QVBoxLayout) -> None:
        self.conflict_banner = QFrame(self)
        self.conflict_banner.setObjectName("conflictBanner")
        lay = QHBoxLayout(self.conflict_banner)
        lay.setContentsMargins(10, 6, 8, 6)
        lay.setSpacing(8)
        self.conflict_label = QLabel("", self.conflict_banner)
        self.conflict_label.setWordWrap(True)
        self.conflict_label.setMinimumWidth(0)
        self.btn_close_conflict = QPushButton("×", self.conflict_banner)
        self.btn_close_conflict.setProperty("variant", "ghost")
        self.btn_close_conflict.setFixedSize(24, 24)
        self.btn_close_conflict.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close_conflict.clicked.connect(self.clear_conflict)
        lay.addWidget(self.conflict_label, 1)
        lay.addWidget(self.btn_close_conflict)
        self.conflict_banner.hide()
        root.addWidget(self.conflict_banner)

    def _build_body_splitter(self, root: QVBoxLayout) -> None:
        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(6)
        self.splitter.addWidget(self._build_left_pane())
        self.splitter.addWidget(self._build_right_pane())
        self.splitter.setStretchFactor(0, 5)
        self.splitter.setStretchFactor(1, 5)
        root.addWidget(self.splitter, 1)

    def _build_left_pane(self) -> QFrame:
        left_pane = QFrame(self.splitter)
        left_pane.setObjectName("panel")
        left_pane.setMinimumWidth(0)
        l_lay = QVBoxLayout(left_pane)
        l_lay.setContentsMargins(10, 10, 10, 10)
        l_lay.setSpacing(8)

        l_head = QHBoxLayout()
        l_head.setContentsMargins(2, 0, 2, 0)
        l_head.setSpacing(6)
        self.stages_heading = QLabel(self._tr("流水线阶段", "Pipeline Stages"), left_pane)
        self.stages_heading.setObjectName("subTitle")
        self.btn_move_up = QPushButton(self._tr("↑ 上移", "↑ Up"), left_pane)
        self.btn_move_up.setProperty("variant", "compact")
        self.btn_move_up.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_move_up.clicked.connect(lambda: self._move_selected(-1))
        self.btn_move_down = QPushButton(self._tr("↓ 下移", "↓ Down"), left_pane)
        self.btn_move_down.setProperty("variant", "compact")
        self.btn_move_down.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_move_down.clicked.connect(lambda: self._move_selected(1))
        l_head.addWidget(self.stages_heading, 1)
        l_head.addWidget(self.btn_move_up)
        l_head.addWidget(self.btn_move_down)
        l_lay.addLayout(l_head)

        self.stage_list = PipelineStageList(self._palette, left_pane)
        self.stage_list.set_legal_positions_provider(self._legal_positions_for_slot)
        self.stage_list.stageSelected.connect(self._on_stage_selected)
        self.stage_list.stageMoveRequested.connect(self.try_move_stage)
        self.stage_list.illegalDropRejected.connect(self._on_illegal_drop)
        l_lay.addWidget(self.stage_list, 1)
        return left_pane

    def _build_right_pane(self) -> QFrame:
        right_pane = QFrame(self.splitter)
        right_pane.setObjectName("panel")
        right_pane.setMinimumWidth(0)
        r_lay = QVBoxLayout(right_pane)
        r_lay.setContentsMargins(12, 10, 12, 10)
        r_lay.setSpacing(8)

        self.inspector_tabs = SubTabBar(self._palette, right_pane)
        for cn, en in (
            ("依赖与子操作", "Dependencies & Sub-ops"),
            ("A/B 对比", "A/B Compare"),
            ("页面诊断", "Page Diagnostics"),
        ):
            self.inspector_tabs.add_tab(self._tr(cn, en))
        r_lay.addWidget(self.inspector_tabs)

        self.inspector_stack = QStackedWidget(right_pane)
        self._dep_tab = _DependencyTab(self._tr, self._palette, self)
        self._dep_tab.subOpChanged.connect(self._on_subop_changed)
        self._ab_tab = _ABCompareTab(self._tr, self._palette, self)
        self._ab_tab.runRequested.connect(self._on_run_ab)
        self._ab_tab.adoptRequested.connect(self._on_adopt_ab)
        self._ab_tab.clearRequested.connect(self.clear_ab_result)
        self._diag_tab = _DiagnosticsTab(self._tr, self._palette, self)
        self._diag_tab.openPairingRequested.connect(self.openPairingRequested.emit)
        self._diag_tab.openEditorRequested.connect(self.openEditorRequested.emit)
        self._diag_tab.dryRunRequested.connect(self.dryRunRequested.emit)

        self.inspector_stack.addWidget(_wrap_scroll(self._dep_tab, right_pane))
        self.inspector_stack.addWidget(_wrap_scroll(self._ab_tab, right_pane))
        self.inspector_stack.addWidget(_wrap_scroll(self._diag_tab, right_pane))
        self.inspector_tabs.currentChanged.connect(self.inspector_stack.setCurrentIndex)
        r_lay.addWidget(self.inspector_stack, 1)
        return right_pane

    def _expose_tab_aliases(self) -> None:
        self.ab_combo_a = self._ab_tab.combo_a
        self.ab_combo_b = self._ab_tab.combo_b
        self.btn_run_ab = self._ab_tab.btn_run
        self.btn_adopt_a = self._ab_tab.btn_adopt_a
        self.btn_adopt_b = self._ab_tab.btn_adopt_b
        self.btn_clear_ab = self._ab_tab.btn_clear
        self.ab_summary_label = self._ab_tab.summary_label
        self.ab_stage_table = self._ab_tab.stage_table
        self.ab_preview_label = self._ab_tab.preview_label
        self.ab_overlay_toggle = self._ab_tab.overlay_toggle
        self.ab_mode_buttons = self._ab_tab.mode_buttons

        self.diag_status_pill = self._diag_tab.status_pill
        self.diag_reason_label = self._diag_tab.reason_label
        self.diag_missing_label = self._diag_tab.missing_label
        self.btn_open_pairing = self._diag_tab.btn_open_pairing
        self.btn_open_editor = self._diag_tab.btn_open_editor
        self.btn_rerun_page = self._diag_tab.btn_rerun_page

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        orient = Qt.Orientation.Vertical if self.width() < _SPLITTER_BREAKPOINT else Qt.Orientation.Horizontal
        if self.splitter.orientation() != orient:
            self.splitter.setOrientation(orient)

    def set_state(
        self,
        cfg: ConfigV2,
        *,
        baseline_cfg: ConfigV2 | None = None,
        reports: Sequence[StageReport] | None = None,
        pairs: Sequence[Any] = (),
        edited_count: int = 0,
        current_pair: Any = None,
        current_outcome: PageOutcome | None = None,
        presets: Sequence[PresetEntry] | None = None,
        active_preset_id: str | None = None,
        page_specs: Sequence[StageSpec] | None = None,
    ) -> None:
        self._syncing = True
        try:
            self._cfg = cfg
            if cfg.align.top_sharpen != TopSharpenLevel.OFF:
                self._last_sharpen_level = cfg.align.top_sharpen.name.lower()
            self._baseline_cfg = baseline_cfg
            self._reports = tuple(reports or ())
            self._pairs = tuple(pairs)
            self._edited_count = max(0, int(edited_count))
            self._custom_page_specs = tuple(page_specs) if page_specs is not None else None
            if presets is not None:
                self._presets = list(presets)
            elif not self._presets:
                self._presets = PresetStore().list_presets()
            if active_preset_id is not None or presets is not None:
                self._active_preset_id = active_preset_id

            self._refresh_all_views()
            if current_pair is not None or current_outcome is not None:
                diag = diagnose_page_outcome(current_pair, current_outcome, cfg)
                self.set_diagnostics(diag, _page_name_from_pair(current_pair))
        finally:
            self._syncing = False

    def _safe_cfg_for_builtins(self, cfg: ConfigV2) -> ConfigV2:
        if self._custom_page_specs is None:
            return cfg
        return replace(cfg, stage_order=())

    def _compute_summaries_and_specs(self) -> tuple[list[StageSummary], list[StageSpec], RecomputePlan | None, str]:
        safe_cfg = self._safe_cfg_for_builtins(self._cfg)
        safe_base = self._safe_cfg_for_builtins(self._baseline_cfg) if self._baseline_cfg is not None else None
        plan = compile_plan(safe_cfg)
        recompute = plan_recompute_cost(safe_base, safe_cfg) if safe_base is not None else None
        base_summaries = inspect_pipeline(safe_cfg, reports=self._reports, baseline_cfg=safe_base)

        if self._custom_page_specs is None:
            svc = type("_Probe", (), {"requested_device": "auto" if safe_cfg.resource.use_gpu_directml else "cpu"})()
            graph = plan.build(svc, svc, safe_cfg)
            return base_summaries, list(graph.ordered_specs), recompute, plan.digest

        by_slot = {s.slot: s for s in base_summaries}
        rebuilt: list[StageSummary] = []
        if "match.pages" in by_slot:
            rebuilt.append(by_slot["match.pages"])
        for spec in self._custom_page_specs:
            if spec.stage_id in by_slot:
                base_s = by_slot[spec.stage_id]
                rebuilt.append(
                    replace(
                        base_s,
                        enabled=spec.enabled,
                        optional=spec.optional,
                        required_locked=not spec.optional,
                        lock_reason=spec.lock_reason or base_s.lock_reason,
                        inputs=spec.inputs,
                        outputs=spec.outputs,
                        passthrough=spec.passthrough,
                        coord_space=spec.coord_space,
                        reorder_group=spec.reorder_group,
                        serial_port=spec.serial_port,
                    )
                )
            else:
                rebuilt.append(self._synthetic_summary(spec))
        if "export" in by_slot:
            rebuilt.append(by_slot["export"])
        return rebuilt, list(self._custom_page_specs), recompute, plan.digest

    @staticmethod
    def _synthetic_summary(spec: StageSpec) -> StageSummary:
        return StageSummary(
            group="enhance",
            slot=spec.stage_id,
            title_cn=spec.stage_id,
            title_en=spec.stage_id,
            enabled=spec.enabled,
            optional=spec.optional,
            required_locked=not spec.optional,
            lock_reason=spec.lock_reason,
            implementation=spec.stage_id,
            available_implementations=(spec.stage_id,),
            params_summary="",
            last_elapsed_ms=None,
            last_device=None,
            cache_status="idle" if spec.enabled else "bypass",
            inputs=spec.inputs,
            outputs=spec.outputs,
            passthrough=spec.passthrough,
            coord_space=spec.coord_space,
            reorder_group=spec.reorder_group,
            serial_port=spec.serial_port,
            sub_operations=[],
        )

    def _refresh_all_views(self) -> None:
        summaries, specs, recompute, plan_digest = self._compute_summaries_and_specs()
        self._summaries = summaries
        self._summary_by_slot = {s.slot: s for s in summaries}
        self._active_specs = specs

        self.digest_pill.setText(f"Plan {plan_digest[:8]}")
        self.digest_pill.setToolTip(f"Plan digest: {plan_digest}")
        self._refresh_preset_combo(plan_digest)
        self._ab_tab.set_presets(self._presets)
        self._refresh_cost_banner(recompute)

        page_idx_map = {s.stage_id: i for i, s in enumerate(specs)}
        self._selected_slot = self.stage_list.rebuild(
            summaries,
            self._cfg,
            page_idx_map,
            self._tr,
            self._selected_slot,
            on_toggle=self.try_toggle_stage,
            on_impl=self._on_stage_impl_changed,
            on_sharpen=self._on_sharpen_level_changed,
            on_expand=self._on_mask_expand_changed,
            busy=(self._busy and not self._allow_config_when_busy),
        )
        self._refresh_move_buttons()
        self._refresh_dependency_inspector()

    def _refresh_preset_combo(self, plan_digest: str) -> None:
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        matched_idx = -1
        for idx, entry in enumerate(self._presets):
            tag = self._tr("内置", "Built-in") if entry.source == "builtin" else self._tr("用户", "User")
            self.preset_combo.addItem(f"{entry.name} [{tag}]", entry)
            if self._active_preset_id and entry.preset_id == self._active_preset_id:
                matched_idx = idx
            elif matched_idx < 0 and not self._active_preset_id and entry.digest == plan_digest:
                matched_idx = idx

        is_modified = matched_idx < 0 or self._presets[matched_idx].digest != plan_digest
        if is_modified:
            base_name = self._presets[matched_idx].name if matched_idx >= 0 else self._tr("自定义", "Custom")
            label = (
                self._tr(f"{base_name}（已修改）", f"{base_name} (Modified)")
                if matched_idx >= 0
                else self._tr("自定义配置", "Custom")
            )
            self.preset_combo.insertItem(0, label, None)
            self.preset_combo.setCurrentIndex(0)
        else:
            self.preset_combo.setCurrentIndex(matched_idx)
        self.preset_combo.blockSignals(False)

    def _refresh_cost_banner(self, recompute: RecomputePlan | None) -> None:
        if recompute is None:
            bypass_n = sum(1 for s in self._summaries if not s.enabled)
            self.cost_pill.setText(self._tr("当前计划", "Active Plan"))
            self.cost_pill.set_tone("neutral", self._palette)
            self.cost_label.setText(
                self._tr(
                    f"共 {len(self._summaries)} 个阶段（直通 {bypass_n} 个）。修改阶段或参数后将自动预估重算成本。",
                    f"{len(self._summaries)} stage(s) ({bypass_n} bypassed). Edit stages to preview recompute cost.",
                )
            )
            return
        if recompute.export_only:
            self.cost_pill.setText(self._tr("仅导出", "Export only"))
            self.cost_pill.set_tone("high", self._palette)
            self.cost_label.setText(
                self._tr(
                    f"仅导出参数变更：前序 {len(recompute.reused_stages)} 个阶段全部复用缓存，仅重跑 export。",
                    f"Export-only change: {len(recompute.reused_stages)} upstream stage(s) reused; re-running export only.",
                )
            )
            return
        if not recompute.recompute_stages:
            self.cost_pill.setText(self._tr("全部复用", "All cached"))
            self.cost_pill.set_tone("high", self._palette)
            self.cost_label.setText(
                self._tr(
                    f"与基线一致：复用 {len(recompute.reused_stages)} 阶段，直通 {len(recompute.bypassed_stages)} 阶段。",
                    f"Unchanged vs baseline: {len(recompute.reused_stages)} reused, {len(recompute.bypassed_stages)} bypassed.",
                )
            )
            return

        self.cost_pill.setText(self._tr("需重算", "Recompute"))
        self.cost_pill.set_tone("mid", self._palette)
        rec_names = ", ".join(recompute.recompute_stages)
        match_note = self._tr(" · 含匹配变更需重新配对", " · Matching affected") if recompute.match_affected else ""
        self.cost_label.setText(
            self._tr(
                f"将重算 {len(recompute.recompute_stages)} 阶段 ({rec_names}) · 复用 {len(recompute.reused_stages)} · 直通 {len(recompute.bypassed_stages)}{match_note}",
                f"Recompute {len(recompute.recompute_stages)} ({rec_names}) · Reused {len(recompute.reused_stages)} · Bypassed {len(recompute.bypassed_stages)}{match_note}",
            )
        )

    def _legal_positions_for_slot(self, slot: str) -> tuple[int, ...]:
        return legal_reorder_positions(self._active_specs, slot)

    def _describe_selected_deps(self, slot: str) -> DependencyInfo | None:
        if self._custom_page_specs is None:
            return describe_dependencies(
                self._cfg, slot, pairs=self._pairs, edited_count=self._edited_count
            )
        match_spec = StageSpec("match.pages", "1", PipelineStage.MATCH, ("raw_pages", "top_pages"), ("pair_decisions",), coord_space="batch")
        export_spec = StageSpec("export", "1", PipelineStage.EXPORT, ("layers",), ("exported_files",), coord_space="base_aligned")
        all_specs = [match_spec, *self._active_specs, export_spec]
        by_id = {s.stage_id: s for s in all_specs}
        if slot not in by_id:
            return None
        producers = {out: s for s in all_specs for out in s.outputs}
        port_types = {p: t for s in all_specs for p, t in s.port_types}
        consumers: dict[str, list[str]] = {}
        for s in all_specs:
            for inp in s.inputs:
                consumers.setdefault(inp, []).append(s.stage_id)
        target = by_id[slot]
        in_srcs = [
            InputSourceInfo(inp, producers[inp].stage_id if inp in producers else "external", port_types.get(inp, "any"),
                            producers[inp].coord_space if inp in producers else target.coord_space, None)
            for inp in target.inputs
        ]
        out_cons = [OutputConsumerInfo(out, tuple(consumers.get(out, ()))) for out in target.outputs]
        seen: set[str] = set()
        queue = [slot]
        while queue:
            cur = queue.pop(0)
            for out in by_id[cur].outputs:
                for nxt in consumers.get(out, ()):
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append(nxt)
        downstream = tuple(s.stage_id for s in all_specs if s.stage_id in seen)
        return DependencyInfo(slot, in_srcs, out_cons, downstream, len(self._pairs), f"将影响 {len(self._pairs)} 页", f"Affects {len(self._pairs)} page(s)")

    def _refresh_dependency_inspector(self) -> None:
        slot = self._selected_slot
        summary = self._summary_by_slot.get(slot) if slot else None
        dep = self._describe_selected_deps(slot) if (slot and summary) else None
        legal = self._legal_positions_for_slot(slot) if slot else ()
        self._dep_tab.update_stage(summary, dep, legal, self._active_specs)

    def _refresh_move_buttons(self) -> None:
        has_sel = self._selected_slot is not None and not (self._busy and not self._allow_config_when_busy)
        self.btn_move_up.setEnabled(has_sel)
        self.btn_move_down.setEnabled(has_sel)

    def _on_stage_selected(self, slot: str) -> None:
        self._selected_slot = slot
        self._refresh_move_buttons()
        self._refresh_dependency_inspector()

    def _apply_override_and_emit(self, override: dict[str, Any], reason: str) -> bool:
        try:
            new_cfg = apply_preset(
                self._cfg,
                {"schema_version": 1, "template": TEMPLATE, "overrides": [override]},
            )
            if self._custom_page_specs is None:
                compile_plan(new_cfg)
        except ValueError as exc:
            self.show_conflict(str(exc))
            self._syncing = True
            self._refresh_all_views()
            self._syncing = False
            return False

        self.clear_conflict()
        self._cfg = new_cfg
        if new_cfg.align.top_sharpen != TopSharpenLevel.OFF:
            self._last_sharpen_level = new_cfg.align.top_sharpen.name.lower()
        self._syncing = True
        self._refresh_all_views()
        self._syncing = False
        log("info", "pipeline_config_changed", reason=reason)
        self.configChanged.emit(new_cfg, reason)
        return True

    def try_toggle_stage(self, slot: str, enabled: bool) -> bool:
        summary = self._summary_by_slot.get(slot)
        if summary is None:
            return False
        if not summary.optional or summary.required_locked:
            if not enabled:
                msg = summary.lock_reason or self._tr(
                    f"必需阶段 '{slot}' 不可禁用", f"Required stage '{slot}' cannot be disabled"
                )
                self.show_conflict(msg)
                log("warning", "pipeline_stage_toggle_blocked", slot=slot)
                return False
            return True

        if slot == "enhance.sharpen":
            level = (
                self._last_sharpen_level if self._last_sharpen_level != "off" else "medium"
            ) if enabled else "off"
            override: dict[str, Any] = {"slot": "enhance.sharpen", "enabled": bool(enabled), "level": level}
        else:
            override = {
                "slot": slot,
                "implementation": summary.implementation,
                "version": _lookup_impl_version(slot, summary.implementation),
                "enabled": bool(enabled),
            }
        return self._apply_override_and_emit(override, f"toggle:{slot}")

    def _on_stage_impl_changed(self, slot: str, impl: str) -> None:
        if self._syncing:
            return
        override = {"slot": slot, "implementation": impl, "version": _lookup_impl_version(slot, impl)}
        self._apply_override_and_emit(override, f"impl:{slot}")

    def _on_sharpen_level_changed(self, level: str) -> None:
        if self._syncing:
            return
        override = {"slot": "enhance.sharpen", "enabled": level != "off", "level": level}
        self._apply_override_and_emit(override, "param:enhance.sharpen")

    def _on_mask_expand_changed(self, wire_name: str) -> None:
        if self._syncing:
            return
        summary = self._summary_by_slot.get("mask.coverage")
        if summary is None:
            return
        override = {
            "slot": "mask.coverage",
            "implementation": summary.implementation,
            "version": _lookup_impl_version("mask.coverage", summary.implementation),
            "params": {"mask_expand": wire_name},
        }
        self._apply_override_and_emit(override, "param:mask.expand")

    def _on_subop_changed(self, op_slot: str, impl: str) -> None:
        if self._syncing:
            return
        ver = "1" if impl == "builtin" else _lookup_impl_version(op_slot, impl)
        override = {"slot": op_slot, "implementation": impl, "version": ver}
        self._apply_override_and_emit(override, f"subop:{op_slot}")

    def _move_selected(self, delta: int) -> None:
        slot = self._selected_slot
        if not slot:
            return
        src_idx = next((i for i, s in enumerate(self._active_specs) if s.stage_id == slot), None)
        if src_idx is None:
            summary = self._summary_by_slot.get(slot)
            reason = (summary.lock_reason if summary and summary.lock_reason else self._tr(
                f"阶段 '{slot}' 不可调整顺序", f"Stage '{slot}' cannot be reordered"
            ))
            self.show_conflict(reason)
            return
        target = src_idx if not self._active_specs[src_idx].reorder_group else src_idx + delta
        self.try_move_stage(slot, target)

    def _on_illegal_drop(self, slot: str, target_idx: int) -> None:
        self.try_move_stage(slot, target_idx)

    def try_move_stage(self, slot: str, target_page_index: int) -> bool:
        summary = self._summary_by_slot.get(slot)
        src_idx = next((i for i, s in enumerate(self._active_specs) if s.stage_id == slot), None)
        if src_idx is None:
            msg = (summary.lock_reason if summary and summary.lock_reason else self._tr(
                f"阶段 '{slot}' 不属于可重排页内流水线", f"Stage '{slot}' is outside page pipeline"
            ))
            self.show_conflict(msg)
            return False

        decision = analyze_reorder(self._active_specs, slot, target_page_index)
        if not decision.allowed:
            self.show_conflict(self._tr(decision.reason_cn, decision.reason_en))
            log("warning", "pipeline_reorder_rejected", slot=slot, target=target_page_index)
            return False

        if target_page_index == src_idx:
            self.clear_conflict()
            return True

        specs_arg = self._custom_page_specs if self._custom_page_specs is not None else None
        new_cfg = apply_reorder(self._cfg, slot, target_page_index, specs=specs_arg)
        if self._custom_page_specs is not None:
            updated_specs = list(self._custom_page_specs)
            updated_specs.insert(target_page_index, updated_specs.pop(src_idx))
            self._custom_page_specs = tuple(updated_specs)

        self.clear_conflict()
        self._cfg = new_cfg
        self._selected_slot = slot
        self._syncing = True
        self._refresh_all_views()
        self._syncing = False
        log("info", "pipeline_stage_reordered", slot=slot, target=target_page_index)
        self.configChanged.emit(new_cfg, "reorder")
        return True

    def _on_preset_combo_changed(self, _index: int) -> None:
        if self._syncing:
            return
        entry = self.preset_combo.currentData()
        if isinstance(entry, PresetEntry):
            log("info", "pipeline_preset_selected", preset_id=entry.preset_id)
            self.presetSelected.emit(entry)

    def _on_save_clicked(self) -> None:
        cur = self.preset_combo.currentData()
        default_name = cur.name if isinstance(cur, PresetEntry) and not cur.readonly else "custom_preset"
        dlg = _PresetNameDialog(
            self._tr("保存流水线预设", "Save Pipeline Preset"),
            default_name,
            self._tr,
            show_persist=True,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name, persist = dlg.values()
        if not name:
            self.show_conflict(self._tr("预设名称不能为空", "Preset name cannot be empty"))
            return
        self.clear_conflict()
        self.presetSaveRequested.emit(name, persist)

    def _on_duplicate_clicked(self) -> None:
        cur = self.preset_combo.currentData()
        src = cur if isinstance(cur, PresetEntry) else None
        base_name = f"{src.name}_copy" if src is not None else "custom_copy"
        dlg = _PresetNameDialog(
            self._tr("复制预设", "Duplicate Preset"),
            base_name,
            self._tr,
            show_persist=False,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name, _ = dlg.values()
        if not name:
            self.show_conflict(self._tr("新预设名称不能为空", "New preset name cannot be empty"))
            return
        self.clear_conflict()
        self.presetDuplicateRequested.emit(src, name)

    def _on_open_ab_tab(self) -> None:
        self.inspector_tabs.set_current_index(1)

    def _resolve_ab_choice(self, combo: ChoiceBox) -> tuple[ConfigV2 | None, str]:
        data = combo.currentData()
        if data == "__current_outcome__":
            return None, combo.currentText()
        if data == "__current_cfg__":
            return self._cfg, combo.currentText()
        if isinstance(data, PresetEntry):
            base = self._baseline_cfg or self._cfg
            return PresetStore.apply_entry(data, base), data.name
        return self._cfg, combo.currentText()

    def _on_run_ab(self) -> None:
        try:
            cfg_a, label_a = self._resolve_ab_choice(self.ab_combo_a)
            cfg_b, label_b = self._resolve_ab_choice(self.ab_combo_b)
        except ValueError as exc:
            self.show_conflict(str(exc))
            return
        self.clear_conflict()
        log("info", "pipeline_ab_compare_requested", label_a=label_a, label_b=label_b)
        self.abCompareRequested.emit(cfg_a, cfg_b, label_a, label_b)

    def _on_adopt_ab(self, which: str) -> None:
        cfg = self._ab_cfg_a if which == "a" else self._ab_cfg_b
        label = self._ab_label_a if which == "a" else self._ab_label_b
        if cfg is None:
            return
        log("info", "pipeline_ab_adopted", side=which, label=label)
        self.adoptConfigRequested.emit(cfg, label)

    def set_ab_result(
        self,
        comparison: ABComparison,
        outcome_a: PageOutcome,
        outcome_b: PageOutcome,
        cfg_a: ConfigV2,
        cfg_b: ConfigV2,
    ) -> None:
        self._ab_cfg_a = cfg_a
        self._ab_cfg_b = cfg_b
        self._ab_label_a = comparison.label_a
        self._ab_label_b = comparison.label_b
        self._ab_tab.set_result(comparison, outcome_a, outcome_b)
        self.inspector_tabs.set_current_index(1)

    def clear_ab_result(self) -> None:
        self._ab_cfg_a = None
        self._ab_cfg_b = None
        self._ab_tab.clear_result()

    def set_diagnostics(self, diagnostics: PageDiagnostics | None, page_name: str = "") -> None:
        self._diag_tab.set_diagnostics(diagnostics, page_name)

    def set_busy(self, busy: bool, *, allow_config: bool = False) -> None:
        self._busy = bool(busy)
        self._allow_config_when_busy = bool(busy and allow_config)
        config_enabled = (not self._busy) or self._allow_config_when_busy
        for widget in (
            self.preset_combo,
            self.btn_duplicate,
            self.btn_save_preset,
            self.btn_import_preset,
            self.btn_export_preset,
            self.btn_reset_default,
        ):
            widget.setEnabled(config_enabled)
        self.btn_dry_run.setEnabled(not self._busy)
        self.stage_list.set_busy(not config_enabled)
        self._dep_tab.set_busy(not config_enabled)
        self._ab_tab.set_busy(self._busy, allow_adopt=config_enabled)
        self.btn_filter.setEnabled(not self._busy or allow_config)
        self._diag_tab.set_busy(self._busy)
        self._refresh_move_buttons()

    def show_conflict(self, message: str) -> None:
        self.conflict_label.setText(message)
        self.conflict_banner.setVisible(bool(message))
        if message:
            log("warning", "pipeline_conflict_shown", message=message)

    def clear_conflict(self) -> None:
        self.conflict_label.clear()
        self.conflict_banner.hide()

    def apply_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.digest_pill.apply_palette(palette)
        self.cost_pill.apply_palette(palette)
        self.cost_banner.setStyleSheet(
            f"QFrame#costBanner {{ background-color: {palette.bg_panel}; "
            f"border: 1px solid {palette.border}; border-radius: 10px; }}"
        )
        self.cost_label.setStyleSheet(f"color: {palette.text_muted}; background: transparent;")
        self.conflict_banner.setStyleSheet(
            f"QFrame#conflictBanner {{ background-color: {palette.heat_low_bg}; "
            f"border: 1px solid {palette.heat_low_text}; border-radius: 10px; }}"
        )
        self.conflict_label.setStyleSheet(
            f"color: {palette.heat_low_text}; font-weight: 600; background: transparent;"
        )
        self.splitter.setStyleSheet(
            f"QSplitter::handle {{ background-color: {palette.border}; border-radius: 2px; }}"
        )
        self.stages_heading.setStyleSheet(f"color: {palette.text_main}; background: transparent;")
        self.stage_list.apply_palette(palette)
        self.inspector_tabs.apply_palette(palette)
        self._dep_tab.apply_palette(palette)
        self._ab_tab.apply_palette(palette)
        self._diag_tab.apply_palette(palette)
