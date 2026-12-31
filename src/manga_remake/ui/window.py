"""Manga Remake · desktop workbench."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
from time import monotonic
from typing import Any
from uuid import uuid4
from weakref import ref

from PyQt6.QtCore import Qt, QTimer, QUrl
from PyQt6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..application.batch import preflight
from ..application.flow import Flow
from ..application.rename_top import apply_renames, plan_renames
from ..application.workflow import match_state, save_state
from ..domain.config import ConfigV2
from ..domain.errors import EngineError, PipelineStage
from ..domain.types import PageLayers, PageOutcome, StageReport, PageBusinessStatus, VersionGuard
from ..editor import Document
from ..editor.saves import Save
from ..engines.match import load_rgb
from ..export import ENCODERS, encode
from ..pipeline.manager import (
    PageDiagnostics,
    PresetEntry,
    PresetStore,
    changes_geometry_or_mask,
    compare_ab_outcomes,
    diagnose_page_outcome,
)
from ..pipeline.plan import compile_plan
from ..storage.files import atomic, digest, log, project_bytes, project_path, settings
from .anim import AnimationDriver, TooltipController
from .controls import Controls, EDITOR_KEYS, read
from .dispatch import FileJobs, Wakeup
from .editor import Editor, read_document
from .model import Pairs, PathCache, Preferences, Tasks, _PREVIEW_TASKS
from .pipeline_panel import PipelinePanel
from .pages import PageStore, ReadyPage, read_existing_project, read_saved
from .remake_view import RemakeView
from .sidebar import Folder, SidebarWidget
from .status_bar import StatusBarWidget
from .table import Candidates, MatchSortProxy, Table, qimage
from .theme import app_icon, apply_native_titlebar, build_stylesheet, get_palette


def button(label, action, primary=False):
    btn = QPushButton(label)
    btn.clicked.connect(lambda: action())
    if primary:
        btn.setObjectName("main")
    return btn


def row(layout, *widgets):
    bar = QHBoxLayout()
    layout.addLayout(bar)
    for widget in widgets:
        bar.addWidget(widget)


def scroll(widget):
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(widget)
    return area


@dataclass
class _ReplaceSave(Save):
    """Atomically replace an existing page MRP and exported image after verifying digests."""

    image_target: Path | None = None
    output_cfg: Any = None

    def write(self, token):
        data = project_bytes(
            self.layers, self.raw, self.top, saved=self.image_target, metadata=self.metadata
        )
        if not self.journaled:
            atomic(self.recovery, data)
            self.journaled = True
        token.check_cancelled(PipelineStage.EXPORT)
        if self.target:
            prev = digest(self.target) if self.target.is_file() else None
            atomic(self.target, data, previous=prev)
        if (
            self.image_target is not None
            and self.output_cfg is not None
            and not self.image_target.is_symlink()
            and self.image_target.is_file()
        ):
            ext = self.image_target.suffix.lstrip(".").lower()
            img_bytes = encode(self.layers.flattened, ext, self.output_cfg)
            atomic(self.image_target, img_bytes, previous=digest(self.image_target))
        return self.target or self.recovery


class Window(Editor, QMainWindow):
    def __init__(self, path, models=None, *, extensions=()):
        super().__init__()
        self.prefs = Preferences(path)
        self.path_cache = PathCache(self.prefs.path.parent / "last_paths.json")
        self._missing_plugin = None
        try:
            compile_plan(self.prefs.cfg)
        except ValueError as exc:
            if not any(name.startswith("local.") for _, name, _ in self.prefs.cfg.operations):
                raise
            self._missing_plugin = str(exc)
            self.prefs.cfg = replace(self.prefs.cfg, operations=(), stage_order=())
            self.prefs.ui.pop("active_preset_id", None)
        self.tasks = Tasks(models, extensions=extensions)
        self.files = FileJobs(self)
        self.pages = PageStore()
        self.active_page = None
        self._browse_direction = 1
        self.wakeup = Wakeup(self.tick)
        self._completing = False
        self.queue = deque()
        self.retry_batch = None
        self.seq = 0
        self.flow = Flow()
        self.pairs = Pairs()
        self.last = self.frame = self.result = None
        self.task_errors = {}
        self.saved_pages = set()
        self.failed_rows = set()
        self.identity = self.preview_key = None
        self.inspecting = False
        self.message = ""
        self._closing = False
        self._batch_edit_seq = 0
        self._batch_load_pending = False
        self._suppress_tab_auto_open = False
        self._waiting_batch_page_id = None
        self._batch_cfg = None
        self._batch_pending_pids = set()
        self._batch_project_paths = {}
        self._batch_image_paths = {}
        self._page_done_events = SimpleQueue()
        self._pipeline_seq = 0
        self._diag_keys = {}
        self._render_target = None
        self._canvas_cfg = None
        self._active_preset_id: str | None = self.prefs.ui.get("active_preset_id")
        self._selected_page_id = None
        self._page_reports: dict[Any, tuple[StageReport, ...]] = {}
        self._page_diagnostics: dict[Any, PageDiagnostics] = {}
        self._last_page_outcome: PageOutcome | None = None
        self.preset_store = PresetStore(self.prefs.path.parent / "presets")

        self._theme_mode = self.prefs.ui.get("theme", "dark")
        self._accent_color = self.prefs.ui.get("color", "blue")
        self.zoom = self.prefs.ui.get("zoom", 100) / 100
        self.palette = get_palette(self._theme_mode, self._accent_color)
        self.anim_driver = AnimationDriver(
            self, reduce_motion=bool(self.prefs.ui.get("reduce_motion", False))
        )
        self.tooltips = TooltipController(self, self.anim_driver, self.palette, self.zoom)

        self.setWindowTitle("manga-remake-py")
        self.setMinimumSize(690, 540)
        self.setWindowIcon(app_icon())
        self.resize(1440, 900)

        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.stack.setMinimumSize(320, 240)
        self.shell()
        self.home()
        self.editor()
        self.tooltips.register(self.title, "editor_title")
        self.configure(self.prefs.cfg, self.prefs.ui)
        self._init_pipeline_panel()
        if self._missing_plugin:
            self.pipeline_panel.show_conflict(self._missing_plugin)
        self._bind_path_watchers()
        self.apply_theme()
        self._bind_app_shortcuts()
        self._bind_ed_shortcuts()
        self.canvas.preview_on_space = self._app_shortcuts[0].key() == QKeySequence('Space')

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._show_progress)
        self.saves.on_complete = self.wakeup.post
        self.say(self.trx("选择底图与顶图目录，或拖放至输入框", "Choose or drop base and translation folders"))

    def _bind_path_watchers(self):
        for idx, field in enumerate(self.paths):
            field.folderDropped.connect(lambda path, i=idx: self._check_folder(i, path))
            field.textChanged.connect(lambda _, i=idx: self.files.cancel(f"folder_{i}"))
        for field in self.paths[:2]:
            field.textChanged.connect(self.invalidate)
        self.paths[2].textChanged.connect(self._on_output_dir_changed)

    def _check_folder(self, index, path):
        def apply(valid):
            log("info", "folder_drop_checked", field=index, valid=valid)
            if valid:
                self.paths[index].setText(path)
                if 0 <= index < len(PathCache.FOLDER_SLOTS):
                    self.path_cache.remember_folder(PathCache.FOLDER_SLOTS[index], str(path))
            else:
                self.say(self.trx("请选择有效目录", "Select a valid folder"))

        self.files.submit(f"folder_{index}", lambda _: bool(path) and Path(path).is_dir(), apply)

    def _bind_app_shortcuts(self):
        self._app_shortcuts = []
        for key, func in (("preview", self._preview_shortcut), ("export", self.export), ("match", self.match)):
            shortcut = QShortcut(QKeySequence(read(self.controls.desktop[key])), self)
            shortcut.activated.connect(lambda f=func: f() if self.stack.currentIndex() != 2 else None)
            self._app_shortcuts.append(shortcut)

    def _preview_shortcut(self):
        if self.stack.currentIndex() == 1:
            self.toggle_preview_layer()
        else:
            self.preview(browse=True)

    def _settings_saved(self, _result):
        for shortcut, key in zip(self._app_shortcuts, ("preview", "export", "match")):
            shortcut.setKey(QKeySequence(self.prefs.ui[key]))
        for key, *_ in EDITOR_KEYS:
            self._ed_shortcuts[key].setKey(QKeySequence(self.prefs.ui[key]))
        log("info", "desktop_settings_saved", theme=self._theme_mode, zoom=self.zoom)
        self.path_cache.remember_folders(
            dict(zip(PathCache.FOLDER_SLOTS, (p.text().strip() for p in self.paths)))
        )
        self.canvas.preview_on_space = self._app_shortcuts[0].key() == QKeySequence("Space")
        self.controls.show_error("")
        self.sync_pipeline_panel()
        self.say(self.trx("配置已保存", "Settings saved"))

    def trx(self, cn, en):
        return en if self.prefs.ui.get("language") == "en" else cn

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self.anim_driver.resume()
        apply_native_titlebar(self, dark=(self._theme_mode == "dark"))

    def hideEvent(self, event):  # noqa: N802
        self.anim_driver.pause()
        self.tooltips.cancel()
        super().hideEvent(event)

    def apply_theme(self, theme: str | None = None, color: str | None = None, zoom: float | None = None):
        if theme is not None:
            self._theme_mode = theme if theme in ("dark", "light") else "dark"
        if color is not None:
            self._accent_color = color
        if zoom is not None:
            scale = float(zoom)
            self.zoom = scale / 100.0 if scale > 10.0 else scale
        self.palette = get_palette(self._theme_mode, self._accent_color)
        log("info", "desktop_theme_changed", theme=self._theme_mode, accent=self._accent_color, zoom=self.zoom)
        self.setStyleSheet(build_stylesheet(self.palette, self.zoom))
        apply_native_titlebar(self, dark=(self._theme_mode == "dark"))
        if hasattr(self, "sidebar"):
            self.sidebar.apply_palette(self.palette)
        if hasattr(self, "status_bar"):
            self.status_bar.apply_palette(self.palette)
        if hasattr(self, "remake_view"):
            self.remake_view.apply_palette(self.palette)
        if hasattr(self, "editor_card"):
            self.apply_editor_palette(self.palette)
        if hasattr(self, "controls"):
            self.controls.apply_palette(self.palette)
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.apply_palette(self.palette)
        if hasattr(self, "tooltips"):
            self.tooltips.apply_palette(self.palette, self.zoom)

    def shell(self):
        wrap = QWidget()
        self.setCentralWidget(wrap)
        outer = QVBoxLayout(wrap)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        self.sidebar = SidebarWidget(self.trx, self.palette, wrap)
        self.sidebar.bind_driver(self.anim_driver)
        for button in (self.sidebar.menu_btn, *self.sidebar.nav_buttons):
            self.tooltips.register(button)
        for idx, card in enumerate(self.sidebar.folder_cards):
            self.tooltips.register(card, f"sidebar_folder_{idx}")
        body.addWidget(self.sidebar)
        body.addWidget(self.stack, 1)
        outer.addLayout(body, 1)

        self.status_bar = StatusBarWidget(self.trx, self.palette, wrap)
        outer.addWidget(self.status_bar)

        self.sidebar.tabSelected.connect(self.stack.setCurrentIndex)
        self.stack.currentChanged.connect(self._on_tab_changed)
        self.sidebar.pickFolderRequested.connect(self.pick_folder_index)

        self.paths = self.sidebar.paths
        cfg = self.prefs.cfg
        initial_paths = (cfg.matching.raw_dir, cfg.matching.candidate_dir, cfg.output.output_root)
        for field, slot, cfg_val in zip(self.paths, PathCache.FOLDER_SLOTS, initial_paths):
            cached = self.path_cache.get(slot)
            try:
                use_cached = bool(cached) and Path(cached).is_dir()
            except OSError:
                use_cached = False
            field.setText(cached if use_cached else (cfg_val or ""))

        self.info = self.status_bar.info
        self.stop = self.status_bar.stop
        self.status_bar.retryRequested.connect(self.retry)
        self.status_bar.pauseRequested.connect(self.pause)
        self.status_bar.detailsRequested.connect(self.details)
        self.status_bar.stopRequested.connect(self.tasks.cancel)

    def _on_tab_changed(self, idx: int):
        self.sidebar.set_current_tab(idx)
        self.tooltips.cancel()
        for shortcut in getattr(self, "_app_shortcuts", ()):
            shortcut.setEnabled(idx != 2)
        if idx != 0 and hasattr(self, "candidate"):
            self.candidate.hide()
        if idx == 1:
            if (
                self._is_batch_running()
                and self.canvas.doc is None
                and not self._batch_load_pending
                and not self._suppress_tab_auto_open
            ):
                self._auto_open_editor_during_batch()
            if hasattr(self, "sync_editor_chrome"):
                self.sync_editor_chrome()
        self._refresh_visible_pipeline()

    def _pipeline_visible(self):
        return (self.stack.currentIndex() == 2 and hasattr(self, 'pipeline_panel')
                and self.controls.stack.currentWidget() is self.pipeline_panel)

    def _refresh_visible_pipeline(self):
        if self._pipeline_visible():
            self.sync_pipeline_panel()
            self._refresh_presets()

    def _auto_open_editor_during_batch(self):
        saved = self.saved_pages | self.editor_queue_model._saved_ids
        i = self.current()
        if 0 <= i < len(self.pairs.rows):
            cur_pair = self.pairs.rows[i]
            if cur_pair.raw.page_id in saved and cur_pair.top and not cur_pair.decision.excluded:
                self.preview(browse=True)
                return
        for src_row, pair in enumerate(self.pairs.rows):
            if pair.raw.page_id in saved and pair.top and not pair.decision.excluded:
                self._select_source_row(src_row)
                self.preview(browse=True)
                return
        if 0 <= i < len(self.pairs.rows):
            cur_pair = self.pairs.rows[i]
            if cur_pair.raw.page_id in self._batch_pending_pids:
                self._waiting_batch_page_id = cur_pair.raw.page_id

    def _on_output_dir_changed(self, text: str):
        self._clear_page_cache()
        if self.tasks.current and self.tasks.current[0] == "preview":
            self.tasks.cancel()
            self.clear_preview()
        self.saved_pages.clear()
        if hasattr(self, "controls"):
            self.controls.set_output_dir(text.strip())
        if hasattr(self, "editor_queue_model"):
            self.editor_queue_model.reindex()

    def home(self):
        self.remake_view = RemakeView(self.trx, self.palette, self)
        self.tooltips.register(self.remake_view.stats_label, "remake_stats")
        self.stack.addWidget(self.remake_view)

        self.table = self.remake_view.table
        self.find = self.remake_view.find
        self.strategy = self.remake_view.strategy
        strat = self.prefs.ui.get("strategy", "name")
        self.strategy.setCurrentIndex(max(0, self.strategy.findData(strat)))
        self.recalc = self.remake_view.recalc
        self.candidate = self.remake_view.candidate
        self.listing = self.remake_view.candidate.listing

        self.model = Table(self)
        self.proxy = MatchSortProxy(self)
        self.proxy.setSourceModel(self.model)
        self.table.setModel(self.proxy)
        self.choices = Candidates(self)
        self.listing.setModel(self.choices)

        self.table.doubleClicked.connect(lambda _idx=None: self.preview(browse=True))
        self.table.selectionModel().currentChanged.connect(self.selection_changed)
        self.remake_view.matchRequested.connect(self._match_with_strategy)
        self.remake_view.renameRequested.connect(self.rename_tops)
        self.remake_view.batch_btn.clicked.connect(self._batch_action)
        self.remake_view.stop_btn.clicked.connect(self.tasks.cancel)
        self.remake_view.thresholdChanged.connect(self._on_header_threshold_changed)
        self.remake_view.rowActionRequested.connect(self._handle_row_action)
        self.remake_view.bulkActionRequested.connect(self._handle_bulk_action)
        self.remake_view.candidateReplaceRequested.connect(self._handle_candidate_replace)

    def _batch_action(self):
        if self.tasks.current:
            self.pause()
        else:
            self.export(True)

    def _match_with_strategy(self, key: str):
        idx = self.strategy.findData(key)
        if idx >= 0:
            self.strategy.setCurrentIndex(idx)
        self.match()

    def _on_header_threshold_changed(self, val: float):
        if not hasattr(self, "controls"):
            return
        field = self.controls.fields["matching", "similar_threshold"]
        if abs(float(field.value()) - float(val)) > 1e-6:
            field.blockSignals(True)
            field.setValue(val)
            field.blockSignals(False)

    def _on_settings_threshold_changed(self, val):
        self.remake_view.set_threshold_silent(float(val))

    def _select_source_row(self, src_row: int) -> bool:
        if not (0 <= src_row < len(self.pairs.rows)):
            return False
        p_idx = self.proxy.mapFromSource(self.model.index(src_row, 0))
        if not p_idx.isValid():
            return False
        self.table.selectRow(p_idx.row())
        return True

    def _handle_row_action(self, src_row: int, action: str):
        if not self._select_source_row(src_row):
            return
        if action == "edit":
            self.preview(browse=True)
        elif action in ("swap", "pair"):
            self.show_choices()
        elif action in ("exclude", "restore", "lock", "unlock", "unpair"):
            self.choose(action)

    def _handle_bulk_action(self, action: str):
        if action == "clear":
            return
        if action == "export":
            self.export(False)
            return
        if self.tasks.current or action not in ("lock", "unlock", "unpair", "exclude"):
            return
        selected = sorted({
            self.proxy.mapToSource(idx).row()
            for idx in self.table.selectionModel().selectedRows()
        })
        selected = [r for r in selected if 0 <= r < len(self.pairs.rows)]
        if not selected:
            return
        for src_row in selected:
            if action == "lock" and self.pairs.rows[src_row].top is None:
                continue
            try:
                self.pairs.choose(src_row, action)
                pid = self.pairs.rows[src_row].raw.page_id
                self._page_reports.pop(pid, None)
                self._page_diagnostics.pop(pid, None)
            except ValueError as exc:
                self.say(exc)
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.clear_ab_result()
        self.clear_preview()
        self.refresh(selected[0])
        if action == 'unlock' and any(self.pairs.rows[i].decision.locked for i in selected):
            self.match()

    def _handle_candidate_replace(self, target_id, mode: str):
        i = self.current()
        if i < 0 or self.tasks.current or target_id is None:
            return
        try:
            self.pairs.choose(
                i,
                "replace",
                target_id,
                reuse=(mode == "reuse"),
                transfer=(mode == "transfer"),
                swap=(mode == "swap"),
            )
        except ValueError as exc:
            return self.say(exc)
        pid = self.pairs.rows[i].raw.page_id
        self._page_reports.pop(pid, None)
        self._page_diagnostics.pop(pid, None)
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.clear_ab_result()
        self.clear_preview()
        self.refresh(i)
        self.candidate.hide()
        log("info", "candidate_selected", row=i, mode=mode)

    def _sync_remake_stats(self):
        rows = self.pairs.rows
        total = len(rows)
        rejected = sum(1 for p in rows if p.decision.excluded)
        matched = sum(1 for p in rows if p.top is not None and not p.decision.excluded)
        self.remake_view.set_rows_state(total, matched, matched, rejected)

    def selection_changed(self):
        self.populate()
        index = self.current()
        cur_pid = self.pairs.rows[index].raw.page_id if 0 <= index < len(self.pairs.rows) else None
        page_changed = cur_pid != self._selected_page_id
        self._selected_page_id = cur_pid
        self._pipeline_seq += 1
        if self.tasks.current and self.tasks.current[0] in ("dry_run", "ab_compare"):
            self.tasks.cancel()
        if page_changed and hasattr(self, "pipeline_panel"):
            self.pipeline_panel.clear_ab_result()
        if self.identity and (index < 0 or cur_pid != self.identity):
            self.clear_preview()
        if self._pipeline_visible():
            self.sync_pipeline_panel()

    def configure(self, cfg, ui):
        logs_dir = str(self.prefs.path.parent / "logs")
        self.controls = Controls(
            cfg,
            ui,
            self.trx,
            self.palette,
            logs_dir=logs_dir,
            output_dir=self.paths[2].text().strip(),
        )
        if self.stack.count() >= 3 and isinstance(self.stack.widget(2), Controls):
            old = self.stack.widget(2)
            self.stack.removeWidget(old)
            old.deleteLater()
        self.stack.insertWidget(2, self.controls)
        if hasattr(self, 'pipeline_panel'):
            self._attach_pipeline_tab()

        self.split = self.controls.split_switch
        self.split.toggled.connect(self.invalidate)

        self.remake_view.set_threshold_silent(cfg.matching.similar_threshold)
        self.controls.fields["matching", "similar_threshold"].valueChanged.connect(
            self._on_settings_threshold_changed
        )

        self.controls.importRequested.connect(self.import_file)
        self.controls.saveRequested.connect(self.save)
        self.controls.themePreviewRequested.connect(lambda t, c: self.apply_theme(t, c))
        self.controls.reduceMotionChanged.connect(self.anim_driver.set_reduce_motion)
        self.controls.desktop["zoom"].currentIndexChanged.connect(
            lambda: self.apply_theme(zoom=read(self.controls.desktop["zoom"]))
        )
        self.controls.openLogsRequested.connect(self._open_logs_dir)
        self.controls.clearCacheRequested.connect(self.clear_cache)
        self.controls.pickOutputRequested.connect(lambda: self.pick_folder_index(2))
        self.controls.savePlanRequested.connect(self.save_plan)
        self.controls.openMrpRequested.connect(self.open_file)
        self.controls.bind_animation(self.anim_driver, self.tooltips)
        self.anim_driver.set_reduce_motion(bool(ui.get("reduce_motion", False)))

        for (group, _), field in self.controls.fields.items():
            if group in ("align", "mask", "resource"):
                field_signal = next(
                    getattr(field, attr)
                    for attr in ("currentIndexChanged", "toggled", "valueChanged")
                    if hasattr(field, attr)
                )
                field_signal.connect(self.render_options_changed)

    def render_options_changed(self):
        self._clear_page_cache()
        if self.identity:
            self.clear_preview()
        self._active_preset_id = None
        self.sync_pipeline_panel()

    def state_text(self, state):
        labels = dict(
            excluded="已排除",
            confirmed="已配对",
            needs_review="需复核",
            unmatched="未匹配",
            rejected="已拒绝",
            cancelled="已取消",
            failed="失败",
            completed="已完成",
            reused="已复用",
            conflict="冲突",
            ready="待处理",
            resume="待恢复",
        )
        return self.trx(labels.get(state, state), state)

    def say(self, message):
        self.message = str(message)
        self.info.setText(self.message[:140])
        self.info.setToolTip(self.message)

    def details(self):
        dialog = QMessageBox(self)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(self.message)
        if self.result:
            dialog.setDetailedText("\n".join(str(r) for r in self.result["rows"]))
        dialog.exec()

    def pick(self, field):
        if field in self.paths:
            idx = self.paths.index(field)
            slot = PathCache.FOLDER_SLOTS[idx]
            siblings = tuple(
                other.text().strip()
                for i, other in enumerate(self.paths)
                if i != idx and other.text().strip()
            )
        else:
            slot = "last_dir"
            siblings = ()
        start_dir = self.path_cache.folder_start_dir(slot, field.text().strip(), siblings)
        path = QFileDialog.getExistingDirectory(self, "", start_dir)
        if path:
            field.setText(path)
            self.path_cache.remember_folder(slot, path)

    def pick_folder_index(self, idx: int):
        if 0 <= idx < len(self.paths):
            self.pick(self.paths[idx])

    def _open_logs_dir(self):
        logs_dir = self.prefs.path.parent / "logs"
        def prepare(_stop):
            logs_dir.mkdir(parents=True, exist_ok=True)
            log("info", "log_directory_ready")
            return str(logs_dir)

        self.files.submit("open_logs", prepare, lambda path: QDesktopServices.openUrl(QUrl.fromLocalFile(path)))

    def pause(self):
        if self.tasks.current and self.tasks.current[0] == "export":
            self.flow.toggle()
            self.remake_view.set_task_state("export", self.flow.paused.is_set(), self.tasks.current[2].is_cancelled())

    def clear_cache(self):
        self._clear_page_cache()
        disk = self.model.disk

        def clear(w, *args):
            from ..pipeline.cache import BoundedMemoryCache

            w.close()
            w.runner.cache = BoundedMemoryCache()
            disk.clear()

        self.submit("clear", clear, lambda _: self.model.reset_pages())

    def _clear_page_cache(self):
        self.files.cancel("prefetch")
        self.pages = PageStore()
        self.active_page = None

    def clear_preview(self, *, stash: bool = True):
        self.seq += 1
        self._batch_edit_seq += 1
        self._batch_load_pending = False
        self._waiting_batch_page_id = None
        self.files.cancel("prefetch")
        self.files.cancel("batch_editor_open")
        self.ed_loading_thumb.clear()
        self.ed_loading_thumb.hide()
        if stash:
            self.stash()
        self._canvas_cfg = None
        if self.active_page and self.active_page.doc is self.canvas.doc:
            self.pages.put(self.active_page)
        self.active_page = None
        self.frame = self.identity = self.preview_key = None
        if self.canvas.doc is not None:
            self.canvas.attach(None)
        elif self.stack.currentIndex() == 1:
            self.editor_queue_view.viewport().update()
        self.title.clear()
        self.inspecting = False

    @staticmethod
    def preview_signature(pair, cfg):
        return (pair.raw, pair.top, pair.decision.excluded, compile_plan(cfg).digest)

    def invalidate(self):
        self._pipeline_seq += 1
        if self.tasks.current and self.tasks.current[0] in ("match", "preview", "preflight", "dry_run", "ab_compare"):
            self.tasks.cancel()
        self._clear_page_cache()
        self.pairs = Pairs()
        self.saved_pages.clear()
        self._batch_pending_pids.clear()
        self._batch_project_paths.clear()
        self._batch_image_paths.clear()
        self.editor_queue_model.refresh()
        self.failed_rows.clear()
        self._page_reports.clear()
        self._page_diagnostics.clear()
        self._last_page_outcome = None
        self._selected_page_id = None
        self.model.reset_pages()
        self.choices.select_page(-1)
        self.candidate.hide()
        self.result = None
        self.clear_preview()
        self._sync_remake_stats()
        self.sync_editor_chrome()
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.clear_ab_result()
            self.sync_pipeline_panel()

    def current(self):
        index = self.proxy.mapToSource(self.table.currentIndex())
        return index.row() if index.isValid() else -1

    def show_choices(self):
        if self.current() >= 0:
            self.candidate.show()
            self.populate()

    def populate(self):
        i = self.current()
        if self.candidate.isHidden():
            return
        self.choices.select_page(i)
        if 0 <= i < len(self.pairs.rows):
            pair = self.pairs.rows[i]
            self.candidate.set_target_page(i, pair.raw.display_name)
            target = pair.top
            idx_row = next((k for k, (page, _score) in enumerate(self.choices.items) if page == target), 0)
            self.listing.setCurrentIndex(self.choices.index(idx_row, 0))
        else:
            self.candidate.set_target_page(-1, "")

    def refresh(self, i=0, *, new_book=False):
        self.model.reset_pages(keep_cache=not new_book)
        if self.pairs.rows:
            p_idx = self.proxy.mapFromSource(self.model.index(i, 0))
            if p_idx.isValid():
                self.table.selectRow(p_idx.row())
        self.populate()
        self._sync_remake_stats()
        self.editor_queue_view.viewport().update()
        self.sync_editor_chrome()

    def choose(self, action):
        i = self.current()
        if i < 0 or self.tasks.current:
            return
        target = self.listing.currentIndex().data(Qt.ItemDataRole.UserRole) if action == "replace" else None
        try:
            self.pairs.choose(i, action, target)
        except ValueError as exc:
            prompt = self.trx("该顶图已使用，允许复用？", "Reuse occupied translation?")
            if not target or QMessageBox.question(self, "Manga Remake", prompt) != QMessageBox.StandardButton.Yes:
                return self.say(exc)
            self.pairs.choose(i, action, target, True)
        pid = self.pairs.rows[i].raw.page_id
        self._page_reports.pop(pid, None)
        self._page_diagnostics.pop(pid, None)
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.clear_ab_result()
        self.clear_preview()
        self.refresh(i)
        if action == "replace":
            self.candidate.hide()
        if action in ("unlock", "restore") and self.pairs.rows[i].decision.locked:
            self.match()

    def values(self):
        paths = tuple(f.text().strip() for f in self.paths)
        cfg, ui = self.controls.values(paths)
        ui.update(split=self.split.isChecked(), strategy=read(self.strategy))
        ui.pop("active_preset_id", None)
        if self._active_preset_id:
            ui["active_preset_id"] = self._active_preset_id
        return cfg, ui, paths

    def submit(self, name, job, done, *, cfg_override=None):
        if self._missing_plugin and name in {"preview", "dry_run", "ab_compare", "preflight", "export", "save"}:
            return self.fail(ValueError(self._missing_plugin), task=name)
        try:
            if cfg_override is not None:
                cfg = cfg_override
                paths = tuple(f.text().strip() for f in self.paths)
                ui = dict(self.prefs.ui)
                ui["split"] = self.split.isChecked()
                ui["strategy"] = read(self.strategy)
            else:
                cfg, ui, paths = self.values()

            def run(work, token, notify):
                return job(work, token, notify, ui, paths)

            if not self.tasks.submit(name, cfg, run, done):
                self.say(self.trx("请先完成或取消当前任务", "Finish or cancel the current task"))
                return
            if name in ("preview", "dry_run"):
                pair = self.pairs.rows[self.current()]
                self._render_target = self.preview_signature(pair, cfg)
            self.tasks.current[1].add_done_callback(self.wakeup.post)
            self.timer.start(100)
            remaking = name == "export"
            self.status_bar.set_running(
                True,
                done=self.flow.done_pages,
                total=self.flow.total_pages,
                paused=False,
                pausable=remaking,
                remaking=remaking,
                avg_sec=self.flow.avg_sec_per_page,
                eta_sec=self.flow.eta_seconds,
            )
            self.remake_view.set_task_state(name)
            self.stop.setEnabled(name != "rename")
            if hasattr(self, "pipeline_panel"):
                self.pipeline_panel.set_busy(True, allow_config=(name == "export"))
            if name == "preview":
                self.sync_editor_chrome()
            self.last = None
        except Exception as exc:
            self.fail(exc, task=name)

    def _record_failure(self, exc):
        i = self.current()
        if not 0 <= i < len(self.pairs.rows):
            return
        pair, cfg = self.pairs.rows[i], self._current_cfg_safe()
        if self.preview_signature(pair, cfg) != self._render_target:
            return
        pid = pair.raw.page_id
        outcome = PageOutcome(pid, PageBusinessStatus.FAILED, VersionGuard("failed", self.seq, 0), error=exc)
        self._last_page_outcome = outcome
        self._page_reports.pop(pid, None)
        self._diag_keys[pid] = self._render_target
        self._page_diagnostics[pid] = diagnose_page_outcome(pair, outcome, cfg)
        self.sync_pipeline_panel()

    def fail(self, exc, task="ui"):
        log("error", "desktop_error", task=task, reason=type(exc).__name__)
        if task == "save" or self.stack.currentIndex() == 2:
            self.controls.show_error(str(exc))
        if task in ("dry_run", "ab_compare", "preset") and hasattr(self, "pipeline_panel"):
            self.pipeline_panel.show_conflict(str(exc))
        self.task_errors[task] = exc
        self.last = exc
        self.say(f"{self.state_text('failed')} ({task}) · {exc}")
        self.status_bar.set_status(self.trx("错误", "Error"), "low", str(exc))

    def _poll_running_task(self, name, token, start):
        elapsed = monotonic() - start
        work = self.tasks.work
        device = work.options["requested_device"] if work else "auto"
        if work and work.layout:
            device = work.layout.actual_device or device
        remaking = name == "export"
        paused = remaking and self.flow.paused.is_set()
        state = "暂停 / Paused" if paused else (
            self.state_text("cancelled") if token.is_cancelled() else self.tasks.progress
        )
        details = self.flow.timing if remaking else ""
        self.status_bar.set_running(
            True,
            done=self.flow.done_pages,
            total=self.flow.total_pages,
            paused=paused,
            pausable=remaking,
            remaking=remaking,
            avg_sec=self.flow.avg_sec_per_page,
            eta_sec=self.flow.eta_seconds,
        )
        self.remake_view.set_task_state(name, paused, token.is_cancelled())
        if name == 'match':
            self.remake_view.match_progress.set_progress(*self.tasks.match_progress)
        self.stop.setEnabled(name != "rename")
        self.say(f"{state} · {device} · {elapsed:.1f} s · {details} · FIFO {len(self.queue)}")

    def _show_progress(self):
        if self.tasks.current:
            name, _, token, _, start = self.tasks.current
            self._poll_running_task(name, token, start)

    def _drain_page_done_events(self):
        while True:
            try:
                pages, root, job, row_item = self._page_done_events.get_nowait()
            except Empty:
                return
            if self._closing:
                return
            if self.pairs.pages is not pages or self.paths[2].text().strip() != str(root).strip():
                continue
            if hasattr(job.pair, "raw"):
                self._handle_page_done(
                    job.pair.raw.page_id,
                    row_item,
                    job.paths.get("project"),
                    job.paths.get("image"),
                )

    def _handle_page_done(self, pid, row_item, proj_path, image_path=None):
        self._batch_pending_pids.discard(pid)
        status = row_item.get("status")
        src_idx = self.editor_queue_model.by_id.get(pid, -1)
        if status in ("completed", "needs_review", "reused"):
            self.saved_pages.add(pid)
            if proj_path is not None:
                self._batch_project_paths[pid] = proj_path
            if image_path is not None:
                self._batch_image_paths[pid] = image_path
            if src_idx >= 0:
                self.failed_rows.discard(src_idx)
            self.editor_queue_model.mark_saved(pid)
            waiting = self._waiting_batch_page_id == pid or self.identity == pid
            if self.stack.currentIndex() == 1 and self.canvas.doc is None and waiting:
                if src_idx >= 0 and self.current() != src_idx:
                    self._select_source_row(src_idx)
                self.preview(browse=True)
            return
        if status == "failed":
            if src_idx >= 0:
                self.failed_rows.add(src_idx)
            if self.stack.currentIndex() == 1 and self.canvas.doc is None and (
                self._waiting_batch_page_id == pid or self.identity == pid
            ):
                self._waiting_batch_page_id = None
                self.sync_editor_chrome()
                self.say(self.trx("该页重嵌失败", "Page remake failed"))

    def tick(self):
        if self._closing:
            return
        self._drain_page_done_events()
        pending = len(self.saves.pending)
        self.saves.poll(self.say)
        if len(self.saves.pending) != pending:
            self._update_edit_state()
        for stale_name, stale_exc in self.tasks.drain_stale():
            self.task_errors[stale_name] = stale_exc
            log("warning", "stale_task_failed", task=stale_name, reason=type(stale_exc).__name__)
        if self._completing:
            return
        if not self.tasks.current:
            if self.queue:
                self.start_next()
            return
        name, future, token, done, start = self.tasks.current
        if not future.done():
            return
        self._completing = True
        self.timer.stop()
        elapsed = monotonic() - start
        self.tasks.current = None
        self.status_bar.set_running(False)
        self.remake_view.set_task_state()
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.set_busy(False)
        try:
            if future.cancelled() or (token.is_cancelled() and name not in ("export", "rename")):
                self.say(self.state_text("cancelled"))
                return
            result = future.result()
            self.say(f"{name}  ·  {elapsed:.2f} s")
            done(result)
            self.status_bar.set_retry_count(len(self.retry_batch[0]) if self.retry_batch else 0)
        except Exception as exc:
            if name in ("preview", "dry_run") and not token.is_cancelled():
                self._record_failure(exc)
            self.fail(exc, task=name)
        finally:
            self._completing = False
            if name in ("export", "preflight") and not self._is_batch_running():
                self._batch_cfg = None
                self._batch_pending_pids.clear()
                self._batch_project_paths.clear()
                self._batch_image_paths.clear()
                self._waiting_batch_page_id = None
            if self.tasks.current and self.tasks.current[1].done():
                self.wakeup.post()
            elif self.queue and not self.tasks.current:
                self.wakeup.post()
            if not self._closing:
                if (name == "preview" and not self.canvas.doc) or name in ("export", "preflight"):
                    self.sync_editor_chrome()
                if hasattr(self, "pipeline_panel"):
                    cur = self.tasks.current
                    self.pipeline_panel.set_busy(bool(cur), allow_config=bool(cur and cur[0] == "export"))

    def save(self):
        self.submit(
            "save",
            lambda w, t, n, u, p: self.prefs.save(w.runner.config, u),
            self._settings_saved,
        )

    def import_file(self):
        start = self.path_cache.file_start_dir(self.paths[2].text().strip())
        path = QFileDialog.getOpenFileName(self, "Settings", start, "JSON (*.json)")[0]
        if path:
            self.path_cache.remember_file("last_file_dir", path)
            def load_copy(work, token, notify, ui, paths):
                return settings(Path(path), base=work.runner.config, desktop=ui)
            self.submit("import", load_copy, self.imported)

    def imported(self, items):
        cfg, original = items
        cur_cfg = self._current_cfg_safe()
        geom_changed = changes_geometry_or_mask(cur_cfg, cfg)
        was_dirty = bool(self.canvas.doc and self.canvas.doc.dirty)
        if geom_changed and was_dirty and not self.confirm_unsaved_edit_replacement("import"):
            return
        self.clear_preview(stash=not (geom_changed and was_dirty))
        self.prefs.original = original
        desktop = original.get("desktop", {})
        self.strategy.setCurrentIndex(max(0, self.strategy.findData(desktop.get("strategy", "name"))))
        self.configure(cfg, desktop)
        for field, value in zip(self.paths, (cfg.matching.raw_dir, cfg.matching.candidate_dir, cfg.output.output_root)):
            field.setText(value or "")
        self._active_preset_id = desktop.get("active_preset_id")
        self.apply_theme(desktop.get("theme"), desktop.get("color"), desktop.get("zoom"))
        self.sync_pipeline_panel()
        self.stack.setCurrentIndex(2)
        self.say(self.trx("已导入副本，请核对并保存", "Copy loaded · review and save"))

    def _confirm_top_rename(self, plan):
        box = QMessageBox(self)
        box.setWindowTitle(self.trx("重命名顶图", "Rename top files"))
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(self.trx(f"将按底图名称修改 {len(plan)} 个顶图原文件，保留扩展名。",
                             f"Rename {len(plan)} original top files, keeping their extensions?"))
        box.setInformativeText(self.trx(
            "范围为全部有效配对，包含待复核项。请展开详情核对。改名后需重新匹配。",
            "All paired rows, including pending reviews. Check details before proceeding. Match again afterwards."))
        box.setDetailedText("\n".join(f"{src} → {dst.name}" for src, dst in plan.items()))
        box.setStandardButtons(QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        return box.exec() == QMessageBox.StandardButton.Ok

    def rename_tops(self):
        if self.tasks.current or self.queue or self.saves.pending:
            return self.say(self.trx("请等待当前任务完成", "Wait for pending tasks"))
        if self.canvas.doc and self.canvas.doc.dirty:
            return self.say(self.trx("请先保存当前编辑", "Save current edits first"))
        rows = tuple(self.pairs.rows)
        if not rows:
            return self.say(self.trx("请先匹配页面", "Match pages first"))
        try:
            plan = plan_renames(rows)
        except (ValueError, OSError) as exc:
            return self.fail(exc, task="rename")
        if not plan:
            return self.say(self.trx("没有需要重命名的顶图", "No top files need renaming"))
        if not self._confirm_top_rename(plan) or rows != tuple(self.pairs.rows):
            return

        def completed(_):
            self.retry_batch = None
            self.invalidate()
            self.say(self.trx(f"已重命名 {len(plan)} 个顶图，请重新匹配", f"Renamed {len(plan)} files. Match again."))

        self.submit("rename", lambda *_: apply_renames(plan), completed)

    def match(self):
        pins = self.pairs.pins

        def job(w, t, n, u, p):
            if not all(p[:2]):
                raise ValueError("请选择底图和顶图 / Choose both input folders")
            n("match")
            return w.match(*p[:2], u["strategy"], u["split"], pins, t)

        self.submit("match", job, self.matched)

    def matched(self, result):
        self._clear_page_cache()
        self.pairs.install(*result)
        self.saved_pages.clear()
        self._batch_pending_pids.clear()
        self._batch_project_paths.clear()
        self._batch_image_paths.clear()
        self.editor_queue_model.refresh()
        self.failed_rows.clear()
        self._page_reports.clear()
        self._page_diagnostics.clear()
        self._last_page_outcome = None
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.clear_ab_result()
        self.clear_preview()
        self.refresh(new_book=True)
        self.sync_pipeline_panel()
        self.say(self.counts("excluded" if p.decision.excluded else p.decision.status.value for p in self.pairs.rows))

    def save_plan(self):
        if not self.pairs.rows:
            return
        target = self.path_cache.dialog_file_target(
            self.path_cache.file_start_dir(self.paths[2].text().strip()), "match_state.json"
        )
        path = QFileDialog.getSaveFileName(self, "Match plan", target, "JSON (*.json)")[0]
        if path:
            self.path_cache.remember_file("last_file_dir", path)
            pairs = tuple(self.pairs.rows)
            self.submit(
                "plan",
                lambda w, t, n, u, p: save_state(path, match_state(pairs, *p[:2])),
                lambda _: self.say(Path(path).name),
            )

    def step(self, delta):
        dest = self.table.currentIndex().row() + delta
        if 0 <= dest < self.proxy.rowCount() and self.can_switch_page():
            self._browse_direction = 1 if delta > 0 else -1
            self.table.selectRow(dest)
            self.preview(browse=True)

    def preview(self, stage=None, *, browse=False):
        i = self.current()
        if i < 0:
            return self.say(self.trx("请先选择一页", "Select a page"))
        pair = self.pairs.rows[i]
        if self._is_batch_running():
            return self._preview_during_batch(pair, stage=stage, browse=browse)
        if self.tasks.current and self.tasks.current[0] not in _PREVIEW_TASKS:
            return
        same_dirty = bool(
            self.canvas.doc
            and self.canvas.doc.dirty
            and self.canvas.doc.raw.page_id == pair.raw.page_id
        )
        if same_dirty and not self.confirm_unsaved_edit_replacement(stage or "remake"):
            return
        self.tasks.cancel()
        self.clear_preview(stash=not same_dirty)
        self.identity = pair.raw.page_id
        self.title.setText(pair.raw.relative_path)
        self.stack.setCurrentIndex(1)
        if not pair.top or pair.decision.excluded:
            return self.say(self.state_text("excluded" if pair.decision.excluded else "unmatched"))
        seq = self.seq
        if not browse or stage:
            self.pages.discard(self.identity)
        candidate = self.pages.get(self.identity)

        def render(w, t, n, u, p):
            key = self.preview_signature(pair, w.runner.config)
            if browse and not stage:
                if candidate and candidate.valid(key, pair):
                    return key, candidate, None, candidate.diagnostics
                saved = read_saved(pair, key, w.runner.config, p[2], w.models, t.is_cancelled)
                if saved:
                    return key, saved, None, None
            return self._render_preview(w, t, stage, pair, key)

        self.submit("preview", render, lambda result: self._accept_preview(seq, pair, result))
        self.show_loading_thumb(self.identity)

    def _preview_during_batch(self, pair, *, stage=None, browse=False):
        if stage is not None or not browse:
            return self.say(
                self.trx(
                    "批量重制进行中，暂不可单独重嵌；可继续编辑已重嵌页面",
                    "Batch running; single-page remake paused. You can still edit completed pages.",
                )
            )
        pid = pair.raw.page_id
        if self.canvas.doc is not None and not self.inspecting and self.canvas.doc.raw.page_id == pid:
            self.identity = pid
            self.stack.setCurrentIndex(1)
            self.sync_editor_chrome()
            return
        if self.canvas.doc is not None and self.canvas.doc.raw.page_id != pid and not self.can_switch_page():
            return self.sync_editor_chrome()
        self.clear_preview()
        self.identity = pid
        self.title.setText(pair.raw.relative_path)
        self._switch_to_editor_tab()
        if not pair.top or pair.decision.excluded:
            self.sync_editor_chrome()
            return self.say(self.state_text("excluded" if pair.decision.excluded else "unmatched"))
        cur_cfg = self._current_cfg_safe()
        cur_key = self._safe_preview_signature(pair, cur_cfg)
        cached = self.pages.get(pid)
        if cached and cached.doc.raw == pair.raw and cached.doc.top == pair.top:
            if cached.doc.version != cached.doc.layers.edit_version or (
                cur_key is not None and cached.valid(cur_key, pair)
            ):
                return self._attach_batch_page(cached, cur_cfg, cur_key)
        pending_page = self._pending_save_page(pair, cur_key)
        if pending_page is not None:
            return self._attach_batch_page(pending_page, cur_cfg, cur_key)
        output = self.paths[2].text().strip()
        if pid in self._batch_pending_pids or not output:
            self._waiting_batch_page_id = pid
            self.sync_editor_chrome()
            return self.say(
                self.trx(
                    "该页尚未重嵌，批量到达后将自动载入；可先在右侧队列选择已重嵌页面编辑",
                    "Page not remade yet; it will load automatically once processed, or pick a completed page.",
                )
            )
        self._load_batch_editor_page(pair, cur_cfg, cur_key, output)

    def _switch_to_editor_tab(self):
        self._suppress_tab_auto_open = True
        try:
            self.stack.setCurrentIndex(1)
        finally:
            self._suppress_tab_auto_open = False

    def _safe_preview_signature(self, pair, cfg):
        try:
            return self.preview_signature(pair, cfg)
        except (EngineError, ValueError):
            return None

    def _pending_save_page(self, pair, key):
        best = None
        for save_key, entry in (*self.saves.pending.items(), *self.saves.failed.items()):
            item = entry[2] if isinstance(entry, tuple) else entry
            if item.raw == pair.raw and item.top == pair.top:
                if best is None or save_key[1] > best[0]:
                    best = (save_key[1], item)
        if best is None:
            return None
        item = best[1]
        owner = item.owner()
        doc = owner if (owner is not None and owner.raw == pair.raw) else Document(
            item.layers, pair.raw, pair.top, item.metadata
        )
        return ReadyPage(key, doc, "reused", ("MRP",))

    def _attach_batch_page(self, page, cfg, key):
        pid = page.doc.raw.page_id
        self._batch_load_pending = False
        self._waiting_batch_page_id = None
        self.pages.discard(pid)
        self.active_page = page
        self.preview_key = key
        self._canvas_cfg = cfg
        self.canvas.attach(page.doc)
        self.display((self.canvas.composite_image(), page.state, page.devices))
        log("info", "editor_batch_page_opened", page_id=str(pid))

    def _load_batch_editor_page(self, pair, cur_cfg, cur_key, output):
        pid = pair.raw.page_id
        self._batch_edit_seq += 1
        seq = self._batch_edit_seq
        self._batch_load_pending = True
        self.sync_editor_chrome()
        batch_cfg = self._batch_cfg
        batch_key = self._safe_preview_signature(pair, batch_cfg) if batch_cfg is not None else None
        mrp_hint = self._batch_project_paths.get(pid)
        models = self.tasks.models

        def read(stop):
            if stop.is_set():
                return None
            if cur_key is not None:
                found = read_saved(pair, cur_key, cur_cfg, output, models, stop.is_set)
                if found is not None:
                    return found
            if batch_key is not None and batch_cfg is not None and batch_cfg != cur_cfg:
                found = read_saved(pair, batch_key, batch_cfg, output, models, stop.is_set)
                if found is not None:
                    return replace(found, key=cur_key or batch_key)
            return read_existing_project(pair, cur_key or batch_key, output, stop.is_set, mrp_hint=mrp_hint)

        def apply(page):
            if self._closing or seq != self._batch_edit_seq or self.identity != pid:
                return
            self._batch_load_pending = False
            if page is None:
                self._waiting_batch_page_id = pid
                self.canvas.attach(None)
                self.say(
                    self.trx(
                        "该页尚未重嵌，批量到达后将自动载入；可先在右侧队列选择已重嵌页面编辑",
                        "Page not remade yet; it will load automatically once processed, or pick a completed page.",
                    )
                )
                return
            self._attach_batch_page(page, cur_cfg, cur_key or page.key)

        self.files.submit("batch_editor_open", read, apply)

    @staticmethod
    def _render_preview(work, token, stage, pair, key):
        if token.is_cancelled():
            return None
        work.runner.recompute = stage
        try:
            out = work.render(pair, token)
        finally:
            work.runner.recompute = None
        if token.is_cancelled():
            return None
        layers = out.layers
        reports = tuple(getattr(out, "reports", ()) or ())
        devices = tuple(sorted({r.device for r in reports}))
        outcome = out if isinstance(out, PageOutcome) else None
        diag = diagnose_page_outcome(pair, outcome or reports, work.runner.config)
        diagnostics = outcome, reports, diag
        if isinstance(layers, PageLayers):
            doc = Document(layers, pair.raw, pair.top)
            page = ReadyPage(key, doc, out.status.value, devices, diagnostics=diagnostics)
            return key, page, None, diagnostics
        return key, None, (qimage(layers.flattened), out.status.value, devices), diagnostics

    def _accept_preview(self, seq, pair, result):
        if self._closing or seq != self.seq or result is None:
            return
        key, page, image, diagnostics = result
        index = self.current()
        cfg = self.values()[0]
        if self.identity != pair.raw.page_id or index < 0 or key != self.preview_signature(self.pairs.rows[index], cfg):
            self.clear_preview()
            return self.say(self.trx("页面或设置已改变，请重新预览", "Preview changed · refresh"))
        self.preview_key = key
        self._canvas_cfg = cfg
        self._last_page_outcome = None
        if diagnostics is not None:
            self._last_page_outcome, reports, diag = diagnostics
            self._diag_keys[self.identity] = key
            self._page_reports[self.identity] = reports
            self._page_diagnostics[self.identity] = diag
        else:
            self._diag_keys.pop(self.identity, None)
            self._page_reports.pop(self.identity, None)
            self._page_diagnostics.pop(self.identity, None)
        self.ed_loading_thumb.hide()
        if page:
            self.pages.discard(self.identity)
            self.active_page = page
            self.canvas.attach(page.doc)
            image = self.canvas.composite_image(), page.state, page.devices
            self._prefetch_neighbor(cfg)
        self.display(image)
        if self._pipeline_visible():
            self.sync_pipeline_panel()

    def _prefetch_neighbor(self, cfg):
        output = self.paths[2].text().strip()
        row = self.table.currentIndex().row() + self._browse_direction
        if not output or not 0 <= row < self.proxy.rowCount():
            return
        idx = self.proxy.mapToSource(self.proxy.index(row, 0)).row()
        if idx < 0:
            return
        pair = self.pairs.rows[idx]
        if not pair.top or pair.decision.excluded or not pair.raw.path or self.pages.get(pair.raw.page_id):
            return
        key = self.preview_signature(pair, cfg)
        models = self.tasks.models

        def read(stop):
            return read_saved(pair, key, cfg, output, models, stop.is_set)

        def ready(page):
            if page and page.doc.raw.page_id != self.identity:
                self.pages.put(page, prefetch=True)
                log("info", "editor_prefetch_completed", cached=self.pages.get(pair.raw.page_id) is page)

        self.files.submit("prefetch", read, ready)

    def display(self, result):
        self.frame, state, devices = result
        self.draw()
        self.say(f"{self.message}  ·  {self.state_text(state)}  ·  {', '.join(devices)}")

    def draw(self):
        self.canvas.update()

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        QTimer.singleShot(0, self.draw)

    def open_file(self):
        start = self.path_cache.mrp_start_dir(self.paths[2].text().strip())
        path = QFileDialog.getOpenFileName(self, "MRP", start, "MRP (*.mrp)")[0]
        if path:
            self.path_cache.remember_file("last_mrp_dir", path)
            self.reopen(Path(path))

    def reopen(self, path):
        def load(*args):
            doc = read_document(path)
            return doc, (qimage(doc.composite), "completed", ["MRP"])

        def show(loaded):
            doc, result = loaded
            self.clear_preview()
            self.identity = self.preview_key = None
            self.inspecting = True
            self.canvas.attach(doc)
            metadata = doc.meta
            self.stack.setCurrentIndex(1)
            self.title.setText(path.name)
            self.display(result)
            if "raw_sha256" not in metadata:
                self.say(self.trx("旧工程未记录底图指纹，请核对原图", "Legacy project · verify original"))

        if self._is_batch_running():
            self._batch_edit_seq += 1
            seq = self._batch_edit_seq

            def apply(loaded):
                if self._closing or seq != self._batch_edit_seq or loaded is None:
                    return
                show(loaded)
                log("info", "editor_mrp_reopened_during_batch", path=path.name)

            self.files.submit("batch_editor_open", lambda stop: None if stop.is_set() else load(), apply)
            return
        self.submit("open", load, show)

    def counts(self, states):
        return "    ".join(f"{self.state_text(k)}  {v}" for k, v in Counter(states).items())

    def retry(self):
        if not self.retry_batch or self.tasks.current or self.queue:
            return
        pairs, cfg, edits = self.retry_batch
        try:
            current, _, paths = self.values()
        except (EngineError, ValueError, RuntimeError) as exc:
            return self.fail(exc)
        if current != cfg or not self._pairs_current(pairs):
            return self.say(
                self.trx(
                    "配对或设置已改变，请恢复原配置或重新导出",
                    "Restore the original pairing and settings or export again",
                )
            )
        log("info", "batch_retry", pages=len(pairs), edited=len(edits))
        self.queue.append((pairs, paths, cfg, edits, None))
        self.start_next()

    def _pairs_current(self, pairs):
        by_id = self.editor_queue_model.by_id
        for pair in pairs:
            idx = by_id.get(pair.raw.page_id)
            if idx is None or self.pairs.rows[idx] != pair:
                return False
        return True

    def start_next(self):
        try:
            self._start_queued_export()
        finally:
            if self.queue and not self.tasks.current:
                self.wakeup.post()

    def _start_queued_export(self):
        pairs, paths, cfg, edits, guard = self.queue.popleft()
        try:
            if self.values()[0] != cfg or not self._pairs_current(pairs):
                return self.say("配对或设置已改变，请重新导出")
        except Exception as exc:
            return self.fail(exc)

        def plan(w, t, n, u, p):
            return preflight(w, pairs, paths[2], token=t, edits=edits), paths[2], w.runner.config

        def ready(planned):
            if self._closing:
                return
            if guard and not guard():
                return self.say("页面已变化，请重新导出 / Page changed")
            self.confirm(planned)

        self.submit("preflight", plan, ready, cfg_override=cfg)

    def _export_targets(self, all_pages: bool, i: int):
        if all_pages:
            return tuple(self.pairs.rows)
        if self.stack.currentIndex() == 1:
            return (self.pairs.rows[i],)
        selected = sorted(self.proxy.mapToSource(idx).row() for idx in self.table.selectionModel().selectedRows())
        return tuple(self.pairs.rows[k] for k in selected or [i])

    def export(self, all_pages=False):
        if self.stack.currentIndex() == 1 and self.inspecting:
            return self.save_as()
        if self._is_batch_running() and not all_pages and self.stack.currentIndex() == 1:
            return self._save_editor_during_batch()
        i = self.current()
        if not self.paths[2].text().strip() or not self.pairs.rows or (not all_pages and i < 0):
            return self.say(self.trx("请选择页面与输出目录", "Select pages and an output folder"))
        editor = self.stack.currentIndex() == 1
        pairs = self._export_targets(all_pages, i)
        if not all_pages and editor:
            try:
                valid = self.preview_key == self.preview_signature(pairs[0], self.values()[0])
            except (ValueError, RuntimeError, EngineError) as exc:
                return self.fail(exc)
            if not valid:
                self.clear_preview()
                return self.say(self.trx("页面或设置已改变，请重新预览", "Preview changed · refresh"))
        try:
            cfg, _, paths = self.values()
        except Exception as exc:
            return self.fail(exc)
        doc = self.canvas.doc
        edits = {}
        if doc and not self.inspecting and doc.raw.page_id in {pair.raw.page_id for pair in pairs}:
            doc.finish()
            if doc.version:
                self.stash()
                edits[doc.raw.page_id] = doc.freeze()
        version = doc.version if doc else None

        def valid():
            if doc and doc.version != version:
                return False
            return all_pages or len(pairs) > 1 or (self.current() >= 0 and self.pairs.rows[self.current()] == pairs[0])

        busy = bool(self.tasks.current or self.queue)
        if len(self.queue) >= 32:
            return self.say("队列已满 / Queue full")
        self.queue.append((pairs, paths, cfg, edits, valid if not busy else None))
        if not busy:
            self.start_next()

    def _resolve_batch_image_target(self, doc, pid, out_root: Path) -> Path | None:
        cand = self._batch_image_paths.get(pid)
        if cand is None:
            raw_saved = (doc.meta or {}).get("saved_png_path")
            if raw_saved:
                cand = Path(raw_saved)
        if cand is None or cand.is_symlink() or not cand.is_file():
            return None
        if not cand.resolve().is_relative_to(out_root):
            return None
        ext = cand.suffix.lstrip(".").lower()
        return cand if ext in ENCODERS else None

    def _save_editor_during_batch(self):
        doc = self.canvas.doc
        if doc is None:
            return self.say(self.trx("当前页尚未加载完成，暂不可保存", "Current page is not loaded yet"))
        out_text = self.paths[2].text().strip()
        if not out_text:
            return self.say(self.trx("请选择输出目录", "Select an output folder"))
        out_root = Path(out_text).resolve()
        pid = doc.raw.page_id
        mrp_path = self._batch_project_paths.get(pid)
        if mrp_path is None or not mrp_path.is_file():
            mrp_path = project_path(out_root, doc.raw)
        saved_known = (
            pid in self.saved_pages
            or pid in self.editor_queue_model._saved_ids
            or mrp_path.is_file()
        )
        if pid in self._batch_pending_pids or not saved_known:
            self.stash()
            return self.say(
                self.trx(
                    "该页尚未由批量输出工程文件，已保存为恢复副本",
                    "Page MRP not created by batch yet; saved recovery copy",
                )
            )
        doc.finish()
        key = (doc.id, doc.version, mrp_path)
        if key in self.saves.pending:
            return
        if key in self.saves.failed:
            self.saves.enqueue(key, self.saves.failed.pop(key))
        else:
            recovery = self.saves.folder / f"{doc.id}-{doc.version}-{uuid4().hex[:8]}.mrp"
            image_target = self._resolve_batch_image_target(doc, pid, out_root)
            output_cfg = (self._batch_cfg or self._current_cfg_safe()).output
            snapshot = _ReplaceSave(
                ref(doc),
                doc.freeze(),
                doc.raw,
                doc.top,
                doc.meta,
                recovery,
                mrp_path,
                image_target=image_target,
                output_cfg=output_cfg,
            )
            self.saves.enqueue(key, snapshot)
        log("info", "editor_batch_save_submitted", page_id=str(pid), version=doc.version)
        self.sync_editor_chrome()
        self.say(
            self.trx(
                "已保存编辑到工程文件（批量重制仍在后台进行）",
                "Saved edits to project file (batch remake still running)",
            )
        )

    def confirm(self, planned):
        jobs, root, cfg = planned
        tally = Counter("unmatched" if j.status == "unpaired" else j.status for j in jobs)
        summary = "    ".join(
            f"{self.state_text(k)}  {tally[k]}"
            for k in ("ready", "resume", "reused", "conflict", "excluded", "unmatched", "failed")
        )
        self.say(summary)
        policy = self.decide(summary, jobs, cfg)
        if not policy:
            return
        self.flow = Flow()
        pages = self.pairs.pages
        self._batch_cfg = cfg
        self._batch_pending_pids = {
            j.pair.raw.page_id
            for j in jobs
            if hasattr(j.pair, "raw")
            and (
                j.status in ("ready", "resume")
                or (policy in ("overwrite", "version") and j.status == "conflict")
            )
        }

        def on_page_done(job, row_item):
            if self._closing:
                return
            self._page_done_events.put((pages, root, job, row_item))
            self.wakeup.post()

        def run(w, t, n, u, p):
            current = jobs
            if policy == "version":
                edits = {j.pair.raw.page_id: j.edited for j in jobs if j.edited}
                current = preflight(w, [j.pair for j in jobs], root, policy=policy, token=t, edits=edits)
            elif policy == "overwrite":
                for job in current:
                    if job.status == "conflict":
                        job.status = "ready"
            result = self.flow.run(w, current, policy, t, n, on_page_done=on_page_done)
            return result, current

        def complete(outcome):
            if self._closing:
                return
            result, current = outcome
            self._batch_cfg = None
            self._batch_pending_pids.clear()
            self._waiting_batch_page_id = None
            failed = [
                job
                for job, row_item in zip(current, result["rows"], strict=True)
                if row_item["status"] in ("failed", "cancelled", "conflict")
            ]
            edits = {job.pair.raw.page_id: job.edited for job in failed if job.edited is not None}
            self.retry_batch = (tuple(job.pair for job in failed), cfg, edits) if failed else None
            same_book = self.pairs.pages is pages and self.paths[2].text().strip() == str(root).strip()
            self.finished(result, current if same_book else ())

        self.submit("export", run, complete, cfg_override=cfg)
        if not self._is_batch_running():
            self._batch_cfg = None
            self._batch_pending_pids.clear()

    def decide(self, summary, jobs, cfg):
        if cfg.output.overwrite_existing_remake or (len(jobs) == 1 and jobs[0].edited is not None):
            return "overwrite"
        return "skip"

    def _record_export_outcomes(self, result, jobs=None):
        ok_statuses = {"completed", "reused", "needs_review"}
        if jobs is not None:
            idx_by_id = self.editor_queue_model.by_id
            for job, row_item in zip(jobs, result["rows"]):
                if not hasattr(job.pair, "raw"):
                    continue
                pid = job.pair.raw.page_id
                status = row_item.get("status")
                if status in ok_statuses:
                    self.saved_pages.add(pid)
                    self.editor_queue_model.mark_saved(pid)
                    self.failed_rows.discard(idx_by_id.get(pid, -1))
                elif status == "failed" and pid in idx_by_id:
                    self.failed_rows.add(idx_by_id[pid])
            return
        for row_item in result["rows"]:
            status = row_item.get("status")
            page, name = row_item.get("page"), row_item.get("name")
            for idx, pair in enumerate(self.pairs.rows):
                if (page and pair.raw.relative_path == page) or (name and pair.raw.display_name == name):
                    if status in ok_statuses:
                        self.saved_pages.add(pair.raw.page_id)
                        self.editor_queue_model.mark_saved(pair.raw.page_id)
                        self.failed_rows.discard(idx)
                    elif status == "failed":
                        self.failed_rows.add(idx)

    def finished(self, result, jobs=None):
        self.result = result
        self._record_export_outcomes(result, jobs)
        self.editor_queue_view.viewport().update()
        self.table.viewport().update()
        bad = next((r for r in result["rows"] if r.get("error")), None)
        summary = self.counts(r["status"] for r in result["rows"])
        if bad:
            summary += f"  ·  {bad['stage']} / {bad['name']} / {bad['error']}"
        self.say(summary)
        self.status_bar.set_retry_count(len(self.retry_batch[0]) if self.retry_batch else 0)
        self.sync_editor_chrome()

    def _init_pipeline_panel(self) -> None:
        self._presets = ()
        self.pipeline_panel = PipelinePanel(self.trx, self.palette, self, initial_presets=self._presets)
        panel = self.pipeline_panel
        panel.configChanged.connect(lambda cfg, reason: self.apply_pipeline_config(cfg, reason))
        panel.presetSelected.connect(self._on_pipeline_preset_selected)
        panel.presetSaveRequested.connect(self._on_pipeline_preset_save)
        panel.presetDuplicateRequested.connect(self._on_pipeline_preset_duplicate)
        panel.presetImportRequested.connect(self._on_pipeline_preset_import)
        panel.presetExportRequested.connect(self._on_pipeline_preset_export)
        panel.resetDefaultRequested.connect(self._on_pipeline_reset_default)
        panel.dryRunRequested.connect(self.pipeline_dry_run)
        panel.abCompareRequested.connect(self.pipeline_ab_compare)
        panel.adoptConfigRequested.connect(self._on_pipeline_adopt_config)
        panel.openPairingRequested.connect(self._on_pipeline_open_pairing)
        panel.openEditorRequested.connect(self._on_pipeline_open_editor)
        self._attach_pipeline_tab()
        self.sync_pipeline_panel()
        self._refresh_presets()

    def _attach_pipeline_tab(self):
        self.controls.stack.addWidget(self.pipeline_panel)
        self.controls.tab_bar.add_tab(self.trx('流水线', 'Pipeline'))
        self.controls.stack.currentChanged.connect(self._refresh_visible_pipeline)

    def open_pipeline(self):
        self.controls.tab_bar.set_current_index(self.controls.stack.indexOf(self.pipeline_panel))
        self.stack.setCurrentWidget(self.controls)

    def _refresh_presets(self):
        store = self.preset_store

        def ready(entries):
            if self._closing or self._presets == entries:
                return
            self._presets = entries
            self.sync_pipeline_panel()

        self.files.submit("presets", lambda stop: tuple(store.list_presets()), ready)

    def _current_cfg_safe(self) -> ConfigV2:
        try:
            return self.values()[0]
        except (EngineError, ValueError):
            return self.prefs.cfg

    def _with_live_paths(self, cfg: ConfigV2) -> ConfigV2:
        paths = tuple(f.text().strip() for f in self.paths)
        matching = replace(cfg.matching, raw_dir=paths[0], candidate_dir=paths[1])
        output = replace(cfg.output, output_root=paths[2] or None)
        return replace(cfg, matching=matching, output=output)

    def _selected_paired_page(self):
        i = self.current()
        if not (0 <= i < len(self.pairs.rows)):
            self.say(self.trx("请先选择一页", "Select a page"))
            return None
        pair = self.pairs.rows[i]
        if not pair.top or pair.decision.excluded:
            self.say(self.state_text("excluded" if pair.decision.excluded else "unmatched"))
            return None
        return pair

    def sync_pipeline_panel(self) -> None:
        if not hasattr(self, "pipeline_panel"):
            return
        cfg = self._current_cfg_safe()
        idx = self.current()
        pair = self.pairs.rows[idx] if 0 <= idx < len(self.pairs.rows) else None
        pid = pair.raw.page_id if pair is not None else None
        if pair and self._diag_keys.get(pid) != self.preview_signature(pair, cfg):
            self._page_reports.pop(pid, None)
            self._page_diagnostics.pop(pid, None)
            if self._last_page_outcome and self._last_page_outcome.page_id == pid:
                self._last_page_outcome = None
        reports = self._page_reports.get(pid, ()) if pid is not None else ()
        outcome = (
            self._last_page_outcome
            if (self._last_page_outcome is not None and pid is not None and self._last_page_outcome.page_id == pid)
            else None
        )
        edited_count = int(bool(self.canvas.doc and self.canvas.doc.dirty))
        self.pipeline_panel.set_state(
            cfg,
            baseline_cfg=self.prefs.cfg,
            reports=reports,
            pairs=self.pairs.rows,
            edited_count=edited_count,
            current_pair=pair,
            current_outcome=outcome,
            presets=self._presets,
            active_preset_id=self._active_preset_id,
        )
        if pid is not None and pid in self._page_diagnostics:
            self.pipeline_panel.set_diagnostics(self._page_diagnostics[pid], pair.raw.relative_path)
        elif pair is None:
            self.pipeline_panel.set_diagnostics(None, "")
        cur = self.tasks.current
        self.pipeline_panel.set_busy(bool(cur), allow_config=bool(cur and cur[0] == "export"))

    def confirm_unsaved_edit_replacement(self, reason: str = "") -> bool:
        doc = self.canvas.doc
        if not doc or not doc.dirty:
            return True
        tr = self.trx
        box = QMessageBox(self)
        box.setWindowTitle(tr("未保存的手动编辑", "Unsaved Manual Edits"))
        box.setText(
            tr(
                f"当前页（{doc.raw.display_name}）存在未保存的手动蒙版编辑，\n"
                "此操作将改变对齐/蒙版并替换当前预览，请选择处理方式：",
                f"Current page ({doc.raw.display_name}) has unsaved manual edits.\n"
                "This action changes geometry/mask and replaces the current preview:",
            )
        )
        if reason:
            box.setInformativeText(f"{tr('触发操作', 'Action')}: {reason}")
        role = QMessageBox.ButtonRole
        keep_btn = box.addButton(tr("保留恢复副本", "Keep recovery copy"), role.ActionRole)
        save_btn = box.addButton(tr("另存工程", "Save MRP as"), role.ActionRole)
        cancel_btn = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel_btn)
        box.exec()
        chosen = box.clickedButton()
        if chosen is keep_btn:
            self.stash()
            log("info", "edit_replacement_confirmed", action="keep_recovery", reason=reason)
            return True
        if chosen is save_btn:
            ok = self._save_as_checked()
            log(
                "info",
                "edit_replacement_confirmed" if ok else "edit_replacement_cancelled",
                action="save_as",
                reason=reason,
                saved=ok,
            )
            return ok
        log("info", "edit_replacement_cancelled", action="cancel", reason=reason)
        return False

    def apply_pipeline_config(
        self,
        new_cfg: ConfigV2,
        reason: str,
        *,
        preset_id: str | None = None,
    ) -> bool:
        try:
            target_cfg = self._with_live_paths(new_cfg)
            compile_plan(target_cfg)
        except (EngineError, ValueError) as exc:
            self.pipeline_panel.show_conflict(str(exc))
            self.sync_pipeline_panel()
            return False
        cur_cfg = self._current_cfg_safe()
        geom_changed = changes_geometry_or_mask(cur_cfg, target_cfg)
        if geom_changed and not self.confirm_unsaved_edit_replacement(reason):
            self.sync_pipeline_panel()
            return False
        if self._missing_plugin and not (preset_id or reason in ("reset_default", "import_preset")):
            self.pipeline_panel.show_conflict(self._missing_plugin)
            self.sync_pipeline_panel()
            return False
        self._missing_plugin = None
        self.controls.apply_config(target_cfg)
        self.remake_view.set_threshold_silent(target_cfg.matching.similar_threshold)
        self._active_preset_id = preset_id
        if geom_changed:
            self.pipeline_panel.clear_ab_result()
            self._page_reports.clear()
            self._page_diagnostics.clear()
            self._last_page_outcome = None
            self._pipeline_seq += 1
            if self.tasks.current and self.tasks.current[0] in _PREVIEW_TASKS:
                self.tasks.cancel()
            if self.identity or self.canvas.doc:
                self.clear_preview(stash=False)
        self.sync_pipeline_panel()
        log("info", "pipeline_config_applied", reason=reason, preset_id=preset_id or "", geom_changed=geom_changed)
        return True

    def _on_pipeline_preset_selected(self, entry: PresetEntry) -> None:
        try:
            new_cfg = self._with_live_paths(PresetStore.apply_entry(entry, self.prefs.cfg))
        except (EngineError, ValueError) as exc:
            self.pipeline_panel.show_conflict(str(exc))
            self.sync_pipeline_panel()
            return
        if self.apply_pipeline_config(new_cfg, f"preset:{entry.preset_id}", preset_id=entry.preset_id):
            self.pipeline_panel.clear_conflict()
            self.say(self.trx(f"已切换预设 · {entry.name}", f"Preset selected · {entry.name}"))

    def _on_pipeline_preset_save(self, name: str, persist_settings: bool) -> None:
        self._write_preset(name, persist_settings)

    def _on_pipeline_preset_duplicate(self, source_entry: PresetEntry | None, new_name: str) -> None:
        self._write_preset(new_name, False, source_entry)

    def _write_preset(self, name, persist_settings, source=None):
        store = self.preset_store
        original = self._current_cfg_safe()
        active = self._active_preset_id

        def write(work, token, *_):
            if source is not None:
                return store.duplicate_preset(source, name, overwrite=True)
            return store.save_preset(name, work.runner.config, overwrite=True, include_params=True)

        def saved(entry):
            self._refresh_presets()
            if original != self._current_cfg_safe() or active != self._active_preset_id:
                return
            self._active_preset_id = entry.preset_id
            self.pipeline_panel.clear_conflict()
            self.sync_pipeline_panel()
            self.say(self.trx(f"已保存预设 · {entry.name}", f"Preset saved · {entry.name}"))
            if persist_settings:
                self.save()

        self.submit("preset", write, saved)

    def _on_pipeline_preset_import(self) -> None:
        start = self.path_cache.file_start_dir(self.paths[2].text().strip())
        path = QFileDialog.getOpenFileName(
            self, self.trx("导入流水线预设", "Import Pipeline Preset"), start, "JSON (*.json)"
        )[0]
        if not path:
            return
        self.path_cache.remember_file("last_file_dir", path)
        store, base = self.preset_store, self.prefs.cfg
        original = self._current_cfg_safe()

        def imported(result):
            if original != self._current_cfg_safe():
                self.pipeline_panel.show_conflict(self.trx("设置已改变，请重新导入", "Settings changed, import again"))
                return
            cfg, _data = result
            if self.apply_pipeline_config(self._with_live_paths(cfg), "import_preset"):
                self.pipeline_panel.clear_conflict()
                self.say(self.trx(f"已导入预设 · {Path(path).name}", f"Preset imported · {Path(path).name}"))

        self.submit("preset", lambda *_: store.import_preset(Path(path), base), imported)

    def _on_pipeline_preset_export(self) -> None:
        try:
            cfg = self.values()[0]
        except (EngineError, ValueError) as exc:
            self.pipeline_panel.show_conflict(str(exc))
            return
        target_hint = self.path_cache.dialog_file_target(
            self.path_cache.file_start_dir(self.paths[2].text().strip()), "pipeline_preset.json"
        )
        path = QFileDialog.getSaveFileName(
            self, self.trx("导出流水线预设", "Export Pipeline Preset"), target_hint, "JSON (*.json)"
        )[0]
        if not path:
            return
        self.path_cache.remember_file("last_file_dir", path)
        target = Path(path)
        if target.suffix.lower() != ".json":
            target = target.with_suffix(".json")
        store = self.preset_store

        def exported(_):
            self.pipeline_panel.clear_conflict()
            self.say(self.trx(f"已导出预设 · {target.name}", f"Preset exported · {target.name}"))

        self.submit("preset", lambda *_: store.export_preset_file(
            target, target.stem, cfg, overwrite=True, include_params=True
        ), exported)

    def _on_pipeline_reset_default(self) -> None:
        cur_cfg = self._current_cfg_safe()
        new_cfg = replace(PresetStore.default_config(cur_cfg), resource=cur_cfg.resource)
        if self.apply_pipeline_config(new_cfg, "reset_default", preset_id="builtin:compat_default"):
            self.pipeline_panel.clear_conflict()
            self.say(self.trx("已恢复默认流水线配置", "Reset to default pipeline"))

    def pipeline_dry_run(self) -> None:
        pair = self._selected_paired_page()
        if pair is None:
            return
        if self.tasks.current and self.tasks.current[0] not in _PREVIEW_TASKS:
            self.say(self.trx("请先完成或取消当前任务", "Finish or cancel the current task"))
            return
        try:
            cfg = self.values()[0]
            digest_val = compile_plan(cfg).digest
        except (EngineError, ValueError) as exc:
            self.pipeline_panel.show_conflict(str(exc))
            return
        self._pipeline_seq += 1
        seq = self._pipeline_seq

        def job(w, t, n, u, p):
            return w.render(pair, t)

        def done(outcome):
            cur_idx = self.current()
            try:
                cur_digest = compile_plan(self.values()[0]).digest
            except (EngineError, ValueError):
                cur_digest = None
            if (
                self._closing
                or seq != self._pipeline_seq
                or not (0 <= cur_idx < len(self.pairs.rows))
                or self.pairs.rows[cur_idx].raw.page_id != pair.raw.page_id
                or cur_digest != digest_val
            ):
                log("info", "pipeline_dry_run_discarded", page_fp=pair.raw.content_fingerprint[:12])
                return
            reports = tuple(getattr(outcome, "reports", ()) or ())
            diag = diagnose_page_outcome(pair, outcome if isinstance(outcome, PageOutcome) else reports, cfg)
            self._page_reports[pair.raw.page_id] = reports
            self._diag_keys[pair.raw.page_id] = self.preview_signature(pair, cfg)
            self._page_diagnostics[pair.raw.page_id] = diag
            if isinstance(outcome, PageOutcome):
                self._last_page_outcome = outcome
            self.sync_pipeline_panel()
            log("info", "pipeline_dry_run_complete", page_fp=pair.raw.content_fingerprint[:12], reason_code=diag.reason_code)

        self.submit("dry_run", job, done, cfg_override=cfg)

    def pipeline_ab_compare(self, cfg_a: ConfigV2 | None, cfg_b: ConfigV2, label_a: str, label_b: str) -> None:
        pair = self._selected_paired_page()
        if pair is None:
            return
        if self.tasks.current and self.tasks.current[0] not in _PREVIEW_TASKS:
            self.say(self.trx("请先完成或取消当前任务", "Finish or cancel the current task"))
            return
        captured = None
        doc = self.canvas.doc
        if cfg_a is None:
            if not doc or doc.raw != pair.raw or doc.top != pair.top or self._canvas_cfg is None:
                self.pipeline_panel.show_conflict(self.trx("请先预览当前页，或选择流水线配置", "Preview this page or select a config"))
                return
            cfg_a = self._canvas_cfg
            captured = PageOutcome(pair.raw.page_id, PageBusinessStatus.COMPLETED,
                                   VersionGuard("canvas", self.seq, doc.version), layers=doc.freeze())
        try:
            da, db = compile_plan(cfg_a).digest, compile_plan(cfg_b).digest
        except (EngineError, ValueError) as exc:
            self.pipeline_panel.show_conflict(str(exc))
            return
        self._pipeline_seq += 1
        seq = self._pipeline_seq

        def job(w, t, n, u, p):
            t.check_cancelled(PipelineStage.ALIGN)
            inputs = dict(base_rgb=load_rgb(pair.raw), top_rgb=load_rgb(pair.top))
            prev_cfg = w.runner.config
            try:
                n("ab_a", 1, 2)
                w.runner.config = cfg_a
                out_a = captured or w.render_inputs(pair, t, inputs)
                n("ab_b", 2, 2)
                w.runner.config = cfg_b
                out_b = w.render_inputs(pair, t, inputs)
            finally:
                w.runner.config = prev_cfg
            return compare_ab_outcomes(out_a, out_b, label_a, label_b), out_a, out_b, cfg_a, cfg_b

        def done(res):
            comp, out_a, out_b, res_a, res_b = res
            cur_idx = self.current()
            if (
                self._closing
                or seq != self._pipeline_seq
                or not (0 <= cur_idx < len(self.pairs.rows))
                or self.pairs.rows[cur_idx] != pair
                or (captured and (self.canvas.doc is not doc or doc.version != captured.guard.edit_version))
            ):
                log("info", "pipeline_ab_discarded", page_fp=pair.raw.content_fingerprint[:12])
                return
            self.pipeline_panel.set_ab_result(comp, out_a, out_b, res_a, res_b)
            log("info", "pipeline_ab_complete", page_fp=pair.raw.content_fingerprint[:12],
                digest_a=da[:12], digest_b=db[:12], mask_diff_px=comp.mask_diff_px)

        self.submit("ab_compare", job, done, cfg_override=cfg_a)

    def _on_pipeline_adopt_config(self, cfg: ConfigV2, label: str) -> None:
        if self.apply_pipeline_config(cfg, f"adopt:{label}"):
            self.say(self.trx(f"已采用方案 · {label}", f"Adopted scheme · {label}"))

    def open_pipeline_diagnostics(self) -> None:
        self.open_pipeline()
        self.pipeline_panel.inspector_tabs.set_current_index(2)
        self.sync_pipeline_panel()

    def _on_pipeline_open_pairing(self) -> None:
        self.stack.setCurrentIndex(0)
        if self.current() < 0 and self.pairs.rows:
            self._select_source_row(0)
        self.show_choices()

    def _on_pipeline_open_editor(self) -> None:
        self.stack.setCurrentIndex(1)
        i = self.current()
        if not (0 <= i < len(self.pairs.rows)):
            return
        pair = self.pairs.rows[i]
        if self.canvas.doc is None or self.canvas.doc.raw.page_id != pair.raw.page_id:
            self.preview(browse=self._is_batch_running())

    def closeEvent(self, event):  # noqa: N802
        if self.tasks.current and self.tasks.current[0] == "rename":
            self.say(self.trx("请等待重命名完成", "Wait for renaming to finish"))
            event.ignore()
            return
        if self.model.closed:
            return super().closeEvent(event)
        if not self.leave():
            event.ignore()
            return
        self._closing = True
        self.seq += 1
        self._pipeline_seq += 1
        self.timer.stop()
        self.tooltips.close()
        self.anim_driver.close()
        self.wakeup.close()
        self._clear_page_cache()
        self.files.close()
        self.tasks.close()
        self.model.close()
        super().closeEvent(event)


def launch(path, models, *, extensions=()):
    app = QApplication(sys.argv[:1])
    window = Window(path, models, extensions=extensions)
    window.show()
    return app.exec()
