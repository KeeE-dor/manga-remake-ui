"""Manga Remake · desktop workbench."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field as dc_field, replace
from functools import partial
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
from time import monotonic
from typing import Any
from weakref import ref

from PyQt6.QtCore import QEvent, QItemSelection, QItemSelectionModel, QObject, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QKeySequence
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

from .. import __version__
from ..application import batch
from ..application.batch import preflight
from ..application.flow import Flow
from ..application.rename_top import apply_renames, plan_renames
from ..application.workflow import match_state, save_state
from ..domain.config import AlgorithmId, ConfigV2
from ..domain.errors import (
    EngineError,
    PipelineStage,
    WARN_ALIGN_FALLBACK,
    WARN_ALIGN_NEEDS_REVIEW,
    WARN_MASK_EMPTY,
    WARN_MASK_EXCESSIVE_DIFF,
)
from ..domain.types import PageBusinessStatus, PageLayers, PageOutcome
from ..editor import Document
from ..editor.canvas import build_levels, build_result_levels
from ..editor.saves import Save
from ..export import ENCODERS
from ..pipeline import CancelToken
from ..pipeline.plan import compile_plan
from ..storage.files import log, project_path, settings
from .anim import AnimationDriver, TooltipController
from .controls import (
    Controls,
    EDITOR_KEYS,
    ShortcutEdit,
    format_mouse_shortcut,
    normalize_mouse_shortcut,
    read,
)
from .dispatch import FileJobs, Wakeup, startup_check
from .editor import Editor, read_document
from .model import Pairs, PathCache, Preferences, Tasks, _PREVIEW_TASKS
from .pages import PageStore, ReadyPage, _project_key, browse_project, read_existing_project, read_saved
from .remake_view import RemakeView
from .sidebar import SidebarWidget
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

    cfg: ConfigV2 = dc_field(kw_only=True)
    root: Path = dc_field(kw_only=True)
    models: Path = dc_field(kw_only=True)
    source_layers: PageLayers = dc_field(kw_only=True)
    image_target: Path | None = dc_field(default=None, kw_only=True)

    def write(self, token):
        return batch.replace_page_artifacts(self, token, project_key_fn=_project_key)


def _format_review_reason(warnings, align_mae, review_threshold, trx) -> str:
    parts: list[str] = []
    codes = set(warnings or ())
    if WARN_ALIGN_NEEDS_REVIEW in codes or WARN_ALIGN_FALLBACK in codes:
        if isinstance(align_mae, (int, float)) and isinstance(review_threshold, (int, float)):
            if align_mae > review_threshold:
                parts.append(trx(
                    f"对齐需复核（MAE {align_mae:.1f} > {review_threshold:.1f}）",
                    f"Align review (MAE {align_mae:.1f} > {review_threshold:.1f})",
                ))
            else:
                parts.append(trx(
                    f"对齐发生降级（MAE {align_mae:.1f}）",
                    f"Align fallback (MAE {align_mae:.1f})",
                ))
        else:
            parts.append(trx("对齐需复核", "Align review"))
    if WARN_MASK_EMPTY in codes:
        parts.append(trx("自动蒙版为空", "Empty mask"))
    if WARN_MASK_EXCESSIVE_DIFF in codes:
        parts.append(trx("蒙版差异过大", "Excessive mask diff"))
    return " · ".join(parts) if parts else trx("需复核", "Needs review")


def _outcome_review_reason(outcome: PageOutcome, trx) -> str:
    align = next((r for r in outcome.reports if r.stage == PipelineStage.ALIGN), None)
    mae = align.details.get("mae_after") if align is not None else None
    threshold = align.details.get("review_threshold") if align is not None else None
    return _format_review_reason(outcome.warnings, mae, threshold, trx)


def _row_review_reason(row_item: dict, trx) -> str | None:
    if row_item.get("status") != "needs_review":
        return None
    return _format_review_reason(
        row_item.get("warnings"),
        row_item.get("align_mae"),
        row_item.get("review_threshold"),
        trx,
    )


class Window(Editor, QMainWindow):
    pairingPreview = pyqtSignal(object, object)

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
        self.tasks = Tasks(models, extensions=extensions)
        self.files = FileJobs(self)
        self.pages = PageStore()
        self.active_page = None
        self._browse_direction = 1
        self._navigating = False
        self._claimed_stop = None
        self._prefetch_target = None
        self._page_started = None
        self._page_ready_ms = 0.0
        self.wakeup = Wakeup(self.tick)
        self._completing = False
        self.queue = deque()
        self.retry_batch = None
        self.seq = 0
        self.flow = Flow()
        self.pairs = Pairs()
        self._removed_raw = set()
        self.last = self.frame = self.result = None
        self.task_errors = {}
        self.saved_pages = set()
        self.failed_rows = set()
        self._row_results = {}
        self._row_retries = {}
        self.identity = self.preview_key = None
        self.inspecting = False
        self.message = ""
        self._closing = False
        self._batch_edit_seq = 0
        self._batch_load_pending = False
        self._preview_remaking = False
        self._remaking_page_id = None
        self._preview_target_name = ""
        self._remake_seq = 0
        self._remake_queue = deque()
        self._suppress_tab_auto_open = False
        self._waiting_batch_page_id = None
        self._batch_cfg = None
        self._batch_pending_pids = set()
        self._batch_project_paths = {}
        self._batch_image_paths = {}
        self._page_done_events = SimpleQueue()
        self._export_generation = 0

        self._theme_mode = self.prefs.ui.get("theme", "dark")
        # Older settings saved the previous default even if it was never changed.
        if (self._theme_mode == "dark" and "palette_version" not in self.prefs.ui
                and self.prefs.ui.get("color", "blue") == "blue"):
            self.prefs.ui["color"] = "coral"
        self._accent_color = self.prefs.ui.get("color", "blue")
        self.zoom = 1.0
        self.palette = get_palette(self._theme_mode, self._accent_color)
        self.anim_driver = AnimationDriver(self, reduce_motion=False)
        self.tooltips = TooltipController(self, self.anim_driver, self.palette, self.zoom)

        self.setWindowTitle(f"manga-remake-ui v{__version__}")
        self.setMinimumSize(690, 540)
        self.setWindowIcon(app_icon())
        self.resize(1440, 900)

        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.stack.setMinimumSize(320, 240)
        self.shell()
        self.home()
        self.editor()
        self.tooltips.register_view(self.table, self.table.action_tooltip)
        self.tooltips.register_view(self.listing)
        self.tooltips.register_view(self.editor_queue_view)
        for view in (self.table, self.listing, self.editor_queue_view):
            self.model.watch_scroll(view)
        self.tooltips.register(self.title, "editor_title")
        self._settings_write = None
        self._settings_timer = QTimer(self)
        self._settings_timer.setSingleShot(True)
        self._settings_timer.setInterval(250)
        self._settings_timer.timeout.connect(self.save)
        self.strategy.currentIndexChanged.connect(lambda *_: self._settings_timer.start())
        self.configure(self.prefs.cfg, self.prefs.ui)
        if self._missing_plugin:
            self.say(self._missing_plugin)
        self._bind_path_watchers()
        self.apply_theme()
        self._bind_app_shortcuts()
        self._bind_ed_shortcuts()
        self._install_mouse_shortcut_filter()
        self._sync_mouse_shortcuts()
        self.canvas.preview_on_space = True

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._show_progress)
        self.saves.on_complete = self.wakeup.post
        self.files.submit("startup_check", lambda _: startup_check(models),
                          self.status_bar.set_environment)
        self.status_bar._show_idle_or_busy()

    def _bind_path_watchers(self):
        for idx, field in enumerate(self.paths):
            field.folderDropped.connect(lambda path, i=idx: self._check_folder(i, path))
            field.textChanged.connect(lambda _, i=idx: self.files.cancel(f"folder_{i}"))
        self._input_paths = [field.text() for field in self.paths[:2]]
        for idx, field in enumerate(self.paths[:2]):
            field.textChanged.connect(partial(self._input_changed, idx))
        self.paths[2].textChanged.connect(self._on_output_dir_changed)

    def _input_changed(self, index, text):
        old = self._input_paths[index]
        if text == old:
            return
        if not self._release_edited_page():
            self.paths[index].setText(old)
            return
        self._input_paths[index] = text
        self.invalidate()

    def _check_folder(self, index, path):
        def apply(valid):
            log("info", "folder_drop_checked", field=index, valid=valid)
            if valid:
                self.paths[index].setText(path)
                if self.paths[index].text() == str(path) and 0 <= index < len(PathCache.FOLDER_SLOTS):
                    self.path_cache.remember_folder(PathCache.FOLDER_SLOTS[index], str(path))
            else:
                self.say(self.trx("请选择有效目录", "Select a valid folder"))

        self.files.submit(f"folder_{index}", lambda _: bool(path) and Path(path).is_dir(), apply)

    def _bind_app_shortcuts(self):
        self._app_shortcuts = []
        self._app_shortcut_actions = ()

    def _install_mouse_shortcut_filter(self):
        win = self
        held = set()
        presses = (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick)

        class _MouseShortcutFilter(QObject):
            def eventFilter(self, obj, event):  # noqa: N802
                kind = event.type()
                if kind == QEvent.Type.MouseButtonRelease and event.button() in held:
                    held.discard(event.button())
                    event.accept()
                    return True
                if kind not in presses:
                    return False
                if event.button() not in (Qt.MouseButton.BackButton, Qt.MouseButton.ForwardButton):
                    return False
                held.discard(event.button())
                if win._closing or not win.isActiveWindow() or win.stack.currentIndex() == 2:
                    return False
                if QApplication.activeModalWidget() is not None:
                    return False
                focused = QApplication.focusWidget()
                if isinstance(focused, ShortcutEdit) or (
                    focused is not None and isinstance(focused.parentWidget(), ShortcutEdit)
                ):
                    return False
                spec = format_mouse_shortcut(event.button(), event.modifiers())
                entry = getattr(win, "_mouse_shortcuts", {}).get(spec)
                if not entry:
                    return False
                scope, fn = entry
                if scope == "editor" and win.stack.currentIndex() != 1:
                    return False
                held.add(event.button())
                fn()
                event.accept()
                return True

        self._mouse_shortcut_filter = _MouseShortcutFilter(self)
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self._mouse_shortcut_filter)

    def _sync_mouse_shortcuts(self, source: dict | None = None):
        mouse_map: dict[str, tuple[str, Any]] = {}
        for shortcut, (key, fn) in zip(self._app_shortcuts, self._app_shortcut_actions):
            spec = str(source[key]) if source and key in source else read(self.controls.desktop[key])
            mouse = normalize_mouse_shortcut(spec)
            if mouse:
                shortcut.setKey(QKeySequence())
                mouse_map[mouse] = ("global", fn)
            else:
                shortcut.setKey(QKeySequence(spec))
        actions = getattr(self, "_ed_shortcut_actions", {})
        for key, *_ in EDITOR_KEYS:
            spec = str(source[key]) if source and key in source else read(self.controls.desktop[key])
            mouse = normalize_mouse_shortcut(spec)
            if mouse:
                self._ed_shortcuts[key].setKey(QKeySequence())
                fn = actions.get(key)
                if fn is not None:
                    mouse_map[mouse] = ("editor", fn)
            else:
                self._ed_shortcuts[key].setKey(QKeySequence(spec))
        self._mouse_shortcuts = mouse_map

    def _shortcut_changed(self):
        if not self.controls._check_shortcuts():
            return
        self._sync_mouse_shortcuts()
        self.canvas.preview_on_space = True
        self._settings_timer.start()

    def trx(self, cn, en):
        return en if self.prefs.ui.get("language") == "en" else cn

    def changeEvent(self, event):
        from PyQt6.QtCore import QEvent
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow() and hasattr(self, "table"):
            self.table._clear_hover()
            self.tooltips.cancel()
        super().changeEvent(event)

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self.anim_driver.resume()
        apply_native_titlebar(self, dark=self.palette.dark)

    def hideEvent(self, event):  # noqa: N802
        self.anim_driver.pause()
        self.tooltips.cancel()
        super().hideEvent(event)

    def apply_theme(self, theme: str | None = None, color: str | None = None):
        if theme is not None:
            self._theme_mode = theme if theme in ("dark", "light", "system") else "dark"
        if color is not None:
            self._accent_color = color
        self.palette = get_palette(self._theme_mode, self._accent_color)
        log("info", "desktop_theme_changed", theme=self._theme_mode, accent=self._accent_color, zoom=self.zoom)
        self.setStyleSheet(build_stylesheet(self.palette, self.zoom))
        apply_native_titlebar(self, dark=self.palette.dark)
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
        self.tooltips.register(self.status_bar.pause_btn)
        self.tooltips.register(self.status_bar.stop)
        outer.addWidget(self.status_bar)

        self.sidebar.tabSelected.connect(self.stack.setCurrentIndex)
        self.stack.currentChanged.connect(self._on_tab_changed)
        self.sidebar.pickFolderRequested.connect(self.pick_folder_index)

        self.paths = self.sidebar.paths
        cfg = self.prefs.cfg
        initial_paths = (cfg.matching.raw_dir, cfg.matching.candidate_dir, cfg.output.output_root)
        pending_cached = []
        for idx, (field, slot, cfg_val) in enumerate(zip(self.paths, PathCache.FOLDER_SLOTS, initial_paths)):
            cached = self.path_cache.get(slot)
            if cached:
                field.setText(cached)
                pending_cached.append((idx, cached, cfg_val or ""))
            else:
                field.setText(cfg_val or "")
        if pending_cached:
            self._verify_startup_paths(pending_cached)

        self.info = self.status_bar.info
        self.stop = self.status_bar.stop
        self.status_bar.retryRequested.connect(self.retry)
        self.status_bar.pauseRequested.connect(self.pause)
        self.status_bar.detailsRequested.connect(self.details)
        self._result_pages = {}
        self.status_bar.summary.filterRequested.connect(self._filter_outcome)
        self.status_bar.clearResultFilter.connect(self._clear_outcome_filter)
        self.status_bar.stopRequested.connect(self._stop_batch)

    def _verify_startup_paths(self, pending_cached):
        def check(stop):
            results = []
            for idx, cached, fallback in pending_cached:
                if stop.is_set():
                    return ()
                try:
                    valid = Path(cached).is_dir()
                except OSError:
                    valid = False
                results.append((idx, cached, fallback, valid))
            return tuple(results)

        def apply(results):
            for idx, cached, fallback, valid in results:
                if not valid and self.paths[idx].text() == cached:
                    self.paths[idx].setText(fallback)

        self.files.submit("startup_paths", check, apply)

    def _on_tab_changed(self, idx: int):
        if idx != 0:
            self._close_match_overlay()
        if idx != 1:
            self.status_bar.editor_metrics()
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
            elif (
                self.canvas.doc is None
                and not self._batch_load_pending
                and not self._suppress_tab_auto_open
                and self._is_page_remaking()
                and self.identity is None
            ):
                self._restore_remaking_editor_view()
            if hasattr(self, "sync_editor_chrome"):
                self.sync_editor_chrome()

    def _restore_remaking_editor_view(self):
        remake_row = next(
            (idx for idx, pair in enumerate(self.pairs.rows) if pair.raw.page_id == self._remaking_page_id),
            None,
        )
        if remake_row is None:
            return
        self._navigating = True
        try:
            self._select_source_row(remake_row)
        finally:
            self._navigating = False
        self.identity = self._remaking_page_id
        self.title.setText(self.pairs.rows[remake_row].raw.relative_path)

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
        row = self.current()
        doc = self.canvas.doc
        reload_page = (
            self.stack.currentIndex() == 1 and 0 <= row < len(self.pairs.rows)
            and self.identity == self.pairs.rows[row].raw.page_id
            and not self.inspecting and (not self.tasks.current or self.tasks.current[0] == "preview")
            and (doc is None or (not doc.dirty and self.active_page and self.active_page.proof))
        )
        self._reset_export_state()
        self.table.viewport().update()
        self._clear_page_cache()
        if self.tasks.current and self.tasks.current[0] in ("preview", "preflight", "export"):
            if self.tasks.current[0] == "preview":
                self._clear_remake_state(bump=True, clear_queue=True)
            self.tasks.cancel()
            if doc is None or not doc.dirty:
                self.clear_preview()
        self.saved_pages.clear()
        if hasattr(self, "controls"):
            self.controls.set_output_dir(text.strip())
        if hasattr(self, "editor_queue_model"):
            self.editor_queue_model.reindex()
        if reload_page:
            log("info", "editor_output_changed", reload=True)
            self.preview(browse=True)

    def home(self):
        self.remake_view = RemakeView(self.trx, self.palette, self)
        self.pairingPreview.connect(self._pairing_preview, Qt.ConnectionType.QueuedConnection)
        self.tooltips.register(self.remake_view.stats_label, "remake_stats")
        self.stack.addWidget(self.remake_view)

        self.table = self.remake_view.table
        self.remake_view.restore_thumb_size()
        view = self.remake_view
        for button in (view.batch_btn, view.stop_btn, view.match_btn, view.rename_btn,
                       view.sort_dir_btn, view.thumb_size_btn, *view._bulk_buttons.values()):
            self.tooltips.register(button)
        self.table.selectionCountChanged.connect(self.tooltips.cancel)
        self.find = self.remake_view.find
        self.strategy = self.remake_view.strategy
        strat = self.prefs.ui.get("strategy", "name")
        self.strategy.setCurrentIndex(max(0, self.strategy.findData(strat)))
        self.candidate = self.remake_view.candidate
        self.listing = self.remake_view.candidate.listing

        self.model = Table(self)
        self._assignment_token = None
        self._assignment_preview = None
        self._assignment_commit = False
        self.model.modelAboutToBeReset.connect(self._cancel_assignment_preview)
        self.proxy = MatchSortProxy(self)
        self.proxy.modelReset.connect(self._sync_outcome_filter)
        self.proxy.rowsInserted.connect(self._sync_outcome_filter)
        self.proxy.rowsRemoved.connect(self._sync_outcome_filter)
        self.proxy.setSourceModel(self.model)
        self.table.setModel(self.proxy)
        self.choices = Candidates(self)
        self.listing.setModel(self.choices)
        self.candidate.visibility_btn.toggled.connect(lambda _: self.populate())
        # Arrow keys change the current item without emitting clicked().
        self.listing.selectionModel().currentChanged.connect(
            lambda *_: self.candidate.clear_conflict()
        )

        self.table.doubleClicked.connect(self._open_match_image)
        self.table.selectionModel().currentRowChanged.connect(self.selection_changed)
        self.remake_view.matchRequested.connect(self._match_with_strategy)
        self.remake_view.renameRequested.connect(self.rename_tops)
        self.remake_view.batch_btn.clicked.connect(self._batch_action)
        self.remake_view.stop_btn.clicked.connect(self._stop_batch)
        self.remake_view.thresholdChanged.connect(self._on_header_threshold_changed)
        self.remake_view.thresholdPreview.connect(self._preview_threshold)
        self.remake_view.thresholdPreviewEnded.connect(self._end_assignment_drag)
        self.remake_view.rowActionRequested.connect(self._handle_row_action)
        self.remake_view.bulkActionRequested.connect(self._handle_bulk_action)
        self.remake_view.candidateReplaceRequested.connect(self._handle_candidate_replace)

    def _batch_action(self):
        if self.tasks.current:
            if self.tasks.current[0] != "export":
                return
            self.pause()
            return
        targets = self.pairs.targets()
        if not targets:
            return self.say(self.trx("没有可重嵌的配对", "No paired pages"))
        self.export(True, targets=targets)

    def _match_with_strategy(self, key: str):
        idx = self.strategy.findData(key)
        if idx >= 0:
            self.strategy.setCurrentIndex(idx)
        self.match()

    def _update_simple_threshold(self, *, explicit=False):
        if not self.pairs.simple_strategy or self.tasks.current or self.model.suspended:
            return
        threshold = self.remake_view.threshold_stepper.value()
        rows = self.pairs.simple_rows(self.model.pair_scores.scores, threshold)
        if rows == self.pairs.rows:
            return
        current = self.current()
        changed = 0 <= current < len(rows) and rows[current].top != self.pairs.rows[current].top
        if changed and self.canvas.doc and self.canvas.doc.dirty:
            if explicit and not self._release_edited_page():
                self.remake_view.set_threshold_silent(self.controls.cfg.matching.similar_threshold)
                return False
            if not explicit:
                rows[current] = self.pairs.rows[current]
                changed = False
        if changed:
            self.clear_preview()
        before, self.pairs.rows = self.pairs.rows, rows
        self._refresh_assignment(before, threshold, keep_scores=True)

    def _end_assignment_drag(self):
        self.remake_view.show_estimate(None)
        if not self._assignment_commit:
            self._cancel_assignment_preview()

    def _cancel_assignment_preview(self):
        if self._assignment_commit:
            self._assignment_commit = False
            self.remake_view.batch_btn.setEnabled(True)
            self.remake_view.set_threshold_silent(self.controls.cfg.matching.similar_threshold)
        if self._assignment_token is not None:
            self.files.cancel("assignment_preview")
            self._assignment_token.cancel()
            self._assignment_token = self._assignment_preview = None
            self.remake_view.show_estimate(None)

    def _can_reassign(self, cfg):
        return (self.pairs.matrix is not None and self.pairs.score_matcher == cfg.matching.matcher_id
                and not self.tasks.current)

    def _reassign_current(self, *, restore=False):
        cfg = self._current_cfg_safe()
        simple = restore and self.pairs.simple_strategy and self.pairs.tops and not self.tasks.current
        if not simple and not self._can_reassign(cfg):
            return False
        val = cfg.matching.similar_threshold
        self._apply_assignment(self.pairs.assignment(cfg, val)(), val)
        return True

    def _preview_threshold(self, val):
        self._cancel_assignment_preview()
        self.remake_view.threshold_stepper.display(val)
        if self.pairs.simple_strategy:
            rows = self.pairs.simple_rows(self.model.pair_scores.scores, val)
            self.remake_view.show_estimate(sum(p.top is not None and not p.decision.excluded for p in rows))
            return
        cfg = self._current_cfg_safe()
        if not self._can_reassign(cfg):
            return
        self._assignment_preview = (val, None)
        self._assignment_token = CancelToken()
        solve = self.pairs.assignment(cfg, val, self._assignment_token)

        def ready(decisions):
            self._assignment_preview = (val, decisions)
            if self._assignment_commit:
                return self._finish_threshold(val, decisions)
            self.remake_view.show_estimate(sum(d.matched_page is not None and not d.excluded for d in decisions))

        self.files.submit("assignment_preview", lambda stop: solve(), ready)

    def _on_header_threshold_changed(self, val: float):
        if self.pairs.simple_strategy:
            self.remake_view.show_estimate(None)
            if self._update_simple_threshold(explicit=True) is not False:
                self._save_threshold(val)
            return
        current = self._current_cfg_safe()
        if not self._can_reassign(current):
            self._cancel_assignment_preview()
            if self.pairs.matrix is not None:
                self.say(self.trx("匹配模型已更改，请重新自动匹配", "Matcher changed. Run Auto Match again."))
            self._save_threshold(val)
            return
        if not self._assignment_preview or self._assignment_preview[0] != val:
            self._preview_threshold(val)
            self.remake_view.set_threshold_silent(val)
        self._assignment_commit = True
        self.remake_view.batch_btn.setEnabled(False)
        decisions = self._assignment_preview[1]
        if decisions is not None:
            self._finish_threshold(val, decisions)

    def _finish_threshold(self, val, decisions):
        self._cancel_assignment_preview()
        if not self._can_reassign(self._current_cfg_safe()) or not self._release_edited_page():
            return
        self._save_threshold(val)
        self.remake_view.set_threshold_silent(val)
        self._apply_assignment(decisions, val)

    def _save_threshold(self, val):
        cfg = self.controls.cfg
        self.controls.cfg = replace(cfg, matching=replace(cfg.matching, similar_threshold=float(val)))
        self._settings_timer.start()

    def _apply_assignment(self, decisions, threshold):
        before = self.pairs.rows
        self.clear_preview()
        self.pairs.apply_assignment(decisions)
        self._refresh_assignment(before, threshold)

    def _refresh_assignment(self, before, threshold, *, keep_scores=False):
        for i, (old, new) in enumerate(zip(before, self.pairs.rows, strict=True)):
            if old.top != new.top:
                pid = old.raw.page_id
                self.pages.discard(pid)
                self._row_results.pop(pid, None)
                self._row_retries.pop(pid, None)
                self.failed_rows.discard(i)
        if keep_scores:
            self.model.dataChanged.emit(self.model.index(0, 0), self.model.index(len(before) - 1, 4), [])
            self._sync_remake_stats()
            self.editor_queue_model.refresh()
            self.sync_editor_chrome()
        else:
            self.refresh(max(0, self.current()))
        log("info", "match_threshold_applied", threshold=threshold, matched=len(self.pairs.targets()))

    def _select_source_row(self, src_row: int) -> bool:
        """Focus the page for an action without changing the batch checkboxes."""
        if not (0 <= src_row < len(self.pairs.rows)):
            return False
        p_idx = self.proxy.mapFromSource(self.model.index(src_row, 0))
        if not p_idx.isValid():
            return False
        self.table.selectionModel().setCurrentIndex(p_idx, QItemSelectionModel.SelectionFlag.NoUpdate)
        return self.current() == src_row

    def _close_match_overlay(self):
        overlay = getattr(self, "_match_overlay", None)
        if overlay is not None:
            overlay.close()

    def _open_match_image(self, idx):
        if self.model.suspended:
            return
        from PyQt6.QtGui import QPixmap
        from .lightbox import MatchLightbox
        from .table import ROLE_PAIR, ROLE_PIXMAP, thumb
        if idx.column() not in (1, 3):
            return
        pair = idx.data(ROLE_PAIR)
        if pair is None:
            return
        page = pair.raw if idx.column() == 1 else pair.top
        if page is None:
            return
        self._close_match_overlay()
        origin = self.table.visualRect(idx)
        origin.moveTopLeft(self.table.viewport().mapTo(self, origin.topLeft()))
        column = idx.column()

        def step(view, direction):
            row = idx.row() + direction
            while 0 <= row < self.proxy.rowCount():
                other = self.proxy.index(row, column)
                if column == 1 or other.data(ROLE_PAIR).top is not None:
                    view.close()
                    self.table.scrollTo(other)
                    self._open_match_image(other)
                    break
                row += direction

        def on_closed(view):
            self.files.cancel("match_image")
            if getattr(self, "_match_overlay", None) is view:
                self._match_overlay = None
            if not self._closing:
                self.table.setFocus()

        label = self._match_overlay = MatchLightbox(
            self,
            origin,
            initial_pixmap=idx.data(ROLE_PIXMAP),
            close_label=self.trx("关闭预览", "Close preview"),
            on_step=step,
            on_closed=on_closed,
        )
        size = int(max(self.width(), self.height()) * self.devicePixelRatioF())

        def ready(image):
            if self._match_overlay is not label:
                return
            label.set_image(
                None if image is None else QPixmap.fromImage(image),
                self.trx("图片加载失败", "Image load failed"),
            )

        def decode(stop):
            try:
                return thumb(page, size)
            except Exception:
                return None

        self.files.submit("match_image", decode, ready)

    def _retry_one(self, pair):
        if self.tasks.current or self.queue:
            return self.say(self.trx("请等当前任务结束后重试", "Retry after the current task finishes"))
        pid = pair.raw.page_id
        entry = self._row_retries.get(pid)
        if not entry or entry[0] != pair:
            return
        _, cfg, edits = entry
        try:
            current, _, paths = self.values()
        except (EngineError, ValueError, RuntimeError) as exc:
            return self.fail(exc)
        if current != cfg or not self._pairs_current((pair,)):
            return self.say(self.trx("设置已更改，请重新重嵌该页", "Settings changed. Remake this page again."))
        self.queue.append(((pair,), paths, cfg, edits, None))
        self.start_next()

    def _handle_row_action(self, src_row: int, action: str):
        if action == "retry_one":
            return self._retry_one(self.pairs.rows[src_row])
        if action == "trash":
            if not self.tasks.current and 0 <= src_row < len(self.pairs.rows):
                self._remove_from_match([src_row])
            return
        if action in ("swap", "pair"):
            if self.tasks.current:
                return self.say(self.trx("任务期间无法改配", "Cannot change pairs during a task"))
            if not self.candidate.isHidden() and self.choices.current_row == src_row:
                self.candidate.hide()
                return
            if not self._select_source_row(src_row):
                return
            if self.candidate.isHidden() or self.choices.current_row != src_row:
                self.show_choices()
            return
        if not self._select_source_row(src_row):
            return
        if action == "edit":
            self.preview(browse=True)
        elif action in ("exclude", "restore", "lock", "unlock", "unpair"):
            self.choose(action)

    def _selected_rows(self):
        return sorted(self.proxy.mapToSource(idx).row() for idx in self.table.selectionModel().selectedRows())

    def _checked_page_ids(self):
        return {self.pairs.rows[row].raw.page_id for row in self._selected_rows()}

    def _rows_for_checks(self, page_ids):
        return [i for i, page in enumerate(self.pairs.pages) if page.page_id in page_ids]

    def _remove_from_match(self, selected):
        if not self._release_edited_page():
            return
        checked = self._checked_page_ids()
        removed = {self.pairs.rows[i].raw.page_id for i in selected}
        failed = {pair.raw.page_id for i, pair in enumerate(self.pairs.rows) if i in self.failed_rows}
        self.clear_preview()
        self.candidate.hide()
        for pid in removed:
            page = self.pairs.auto.pop(pid).raw
            self._removed_raw.add((page.path, page.region))
            self.pairs.pins.unlock(pid)
            self.pages.discard(pid)
            self._batch_image_paths.pop(pid, None)
            self._batch_project_paths.pop(pid, None)
            self._row_results.pop(pid, None)
            self._row_retries.pop(pid, None)
        if self.retry_batch:
            pairs, cfg, edits = self.retry_batch
            kept = tuple(p for p in pairs if p.raw.page_id not in removed)
            self.retry_batch = (kept, cfg, {k:v for k,v in edits.items() if k not in removed}) if kept else None
            self.status_bar.set_retry_count(len(kept))
            if not kept:
                self.status_bar.dismiss_result()
        self.remake_view._filter_count(None)
        self.saved_pages.difference_update(removed)
        self._batch_pending_pids.difference_update(removed)
        self.pairs.remove_pages(removed)
        self.failed_rows = {i for i, page in enumerate(self.pairs.pages) if page.page_id in failed}
        self.editor_queue_model.refresh()
        self.refresh(min(selected[0], len(self.pairs.rows) - 1), checked=self._rows_for_checks(checked))
        log("info", "session_pages_removed", count=len(removed), remaining=len(self.pairs.rows))
        self.say(self.trx(f"已移出 {len(removed)} 页，重启后可重新匹配",
                          f"Removed {len(removed)} pages until restart"))

    def _handle_bulk_action(self, action: str):
        if action == "selected" and not self.tasks.current:
            targets = self.pairs.targets(self._selected_rows())
            if targets:
                self.export(True, targets=targets)
            return
        if self.tasks.current or action not in ("lock", "unlock", "unpair", "trash"):
            return
        selected = self._selected_rows()
        if not selected:
            return
        if action == "trash":
            return self._remove_from_match(selected)
        if not self._release_edited_page():
            return
        for src_row in selected:
            if self.pairs.rows[src_row].decision.excluded:
                continue
            if action == "lock" and self.pairs.rows[src_row].top is None:
                continue
            try:
                self.pairs.choose(src_row, action)
            except ValueError as exc:
                self.say(exc)
        if action == "unlock" and self._reassign_current(restore=True):
            return
        self.clear_preview()
        self.refresh(selected[0], checked=selected)

    def _handle_candidate_replace(self, target_id, mode: str):
        i = self.current()
        if (i < 0 or i != self.choices.current_row or self.candidate.isHidden()
                or self.tasks.current or target_id is None):
            return
        current = self.pairs.rows[i].top
        if current is not None and current.page_id == target_id:
            self.candidate.hide()
            return
        if not self._release_edited_page():
            return
        changed = [i]
        if mode in ("swap", "transfer"):
            changed.extend(self.pairs.occupants(target_id, exclude_row=i))
        try:
            self.pairs.confirm_candidate(
                i,
                target_id,
                reuse=(mode == "reuse"),
                transfer=(mode == "transfer"),
                swap=(mode == "swap"),
            )
        except ValueError as exc:
            return self.say(exc)
        self.candidate.hide()
        for row in changed:
            pid = self.pairs.rows[row].raw.page_id
            self._row_results.pop(pid, None)
            self._row_retries.pop(pid, None)
        self.clear_preview()
        self.refresh(i)
        log("info", "candidate_selected", row=i, mode=mode)

    def _sync_remake_stats(self):
        rows = self.pairs.rows
        total = len(rows)
        rejected = sum(1 for p in rows if p.decision.excluded)
        matched = len(self.pairs.targets())
        self.remake_view.set_rows_state(total, matched, matched, rejected)

    def selection_changed(self):
        self.populate()
        index = self.current()
        cur_pid = self.pairs.rows[index].raw.page_id if 0 <= index < len(self.pairs.rows) else None
        if self._navigating or not self.identity or cur_pid == self.identity:
            return
        doc = self.canvas.doc
        if doc and doc.dirty:
            if index < 0:
                return  # Filtering can temporarily hide the edited row.
            if not self._confirm_discard_edits():
                self._select_source_row(self._doc_source_index(doc))
                return
        self.clear_preview()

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

        self.remake_view.set_threshold_silent(cfg.matching.similar_threshold)
        self.controls.fields["matching", "matcher_id"].currentIndexChanged.connect(self._restart_scores)
        if self.pairs.rows and not self._reassign_current():
            self._restart_scores()
        self.controls.importRequested.connect(self.import_file)
        self.controls.resetRequested.connect(self.reset_settings)
        for field in (*self.controls.fields.values(), *self.controls.desktop.values()):
            if isinstance(field, ShortcutEdit):
                field.keySequenceChanged.connect(self._shortcut_changed)
                continue
            for name in ("currentIndexChanged", "toggled", "valueChanged"):
                if hasattr(field, name):
                    getattr(field, name).connect(lambda *_: self._settings_timer.start())
                    break
        self.controls.themePreviewRequested.connect(lambda t, c: self.apply_theme(t, c))
        self.controls.fields["resource", "use_gpu_directml"].toggled.connect(self._restart_scores)
        self.controls.models_btn.clicked.connect(self._open_model_manager)
        self.controls.openLogsRequested.connect(self._open_logs_dir)
        self.controls.clearCacheRequested.connect(self.clear_cache)
        self.controls.pickOutputRequested.connect(lambda: self.pick_folder_index(2))
        self.controls.savePlanRequested.connect(self.save_plan)
        self.controls.openMrpRequested.connect(self.open_file)
        self.controls.bind_animation(self.anim_driver, self.tooltips)

        for (group, _), field in self.controls.fields.items():
            if group in ("align", "mask", "resource"):
                field_signal = next(
                    getattr(field, attr)
                    for attr in ("currentIndexChanged", "toggled", "valueChanged")
                    if hasattr(field, attr)
                )
                field_signal.connect(self.render_options_changed)

    def reset_settings(self):
        """Restore configuration and desktop defaults while preserving live folders."""
        tab = self.controls.stack.currentIndex()
        target = self._with_live_paths(ConfigV2())
        if not self.confirm_unsaved_edit_replacement("reset_default"):
            return
        if not self._finish_settings_write():
            return
        if self.tasks.current and self.tasks.current[0] in _PREVIEW_TASKS:
            self._clear_remake_state(bump=True, clear_queue=True)
            self.tasks.cancel()
        self.clear_preview()
        self._clear_page_cache()
        self._missing_plugin = None
        self.configure(target, {})
        self.stack.setCurrentWidget(self.controls)
        self.controls.tab_bar.bind_driver(None)
        self.controls.tab_bar.set_current_index(tab)
        self.controls.tab_bar.bind_driver(self.anim_driver)
        self.controls.stack.setCurrentIndex(tab)
        self.apply_theme("dark", "coral")
        self._shortcut_changed()
        self._settings_timer.start()
        log("info", "settings_reset", kept_folders=True)
        self.say(self.trx("已恢复默认设置", "Default settings restored"))

    def render_options_changed(self):
        self._clear_page_cache()
        if self.identity and not (self.canvas.doc and self.canvas.doc.dirty):
            self.clear_preview()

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
        self.status_bar.show_message(self.message)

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
            if field.text() == path:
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

    def _stop_batch(self):
        had_remake = self._is_page_remaking() or bool(self._remake_queue)
        if had_remake:
            self._clear_remake_state(bump=True, clear_queue=True)
        self.tasks.cancel()
        if had_remake:
            self.editor_queue_model.invalidate_status()
            self.editor_queue_view.viewport().update()
        self._show_progress()
        self.sync_editor_chrome()

    def _refresh_result(self, pid):
        source = self.editor_queue_model.by_id.get(pid)
        if source is not None:
            queue = self.editor_queue_model
            queue.invalidate_status()
            row = queue.row_for_source(source)
            if row >= 0 and self.editor_queue_view.isVisible():
                self.editor_queue_view.update(queue.index(row))
            idx = self.proxy.mapFromSource(self.model.index(source, 3))
            if idx.isValid() and self.table.visualRect(idx).intersects(self.table.viewport().rect()):
                self.table._update_hover_band(idx.row())

    def pause(self):
        if self.tasks.current and self.tasks.current[0] == "export":
            if self.tasks.current[2].is_cancelled():
                return
            self.flow.toggle()
            self._show_progress()
            for pid, (_, state, _) in self._row_results.items():
                if state in ("running", "saving"):
                    self._refresh_result(pid)
            self.remake_view.set_task_state("export", self.flow.paused.is_set(), self.tasks.current[2].is_cancelled())

    def _restart_scores(self):
        if self.model.suspended:
            return
        self.candidate.hide()
        self.model.pair_scores.reset(self.pairs, self._current_cfg_safe(), self.tasks.models, False)
        if self.pairs.rows:
            self.model._scores_changed(0, len(self.pairs.rows) - 1)

    def _suspend_readers(self):
        self.candidate.hide()
        self._clear_page_cache()
        self.files.cancel("match_image")
        pool, released = self.model.suspend_readers()

        def wait():
            pool.shutdown(wait=True)
            released.result()
        return wait

    def clear_cache(self):
        from ..engines.match.feature_cache import FeatureCache

        if self.tasks.current:
            return self.say(self.trx("请等待当前任务完成", "Wait for the current task"))
        self._clear_remake_state(bump=True, clear_queue=True)
        wait = self._suspend_readers()
        disk = self.model.disk

        def clear(w, *args):
            wait()
            from ..pipeline.cache import BoundedMemoryCache

            w.close()
            w.runner.cache = BoundedMemoryCache()
            disk.clear()
            FeatureCache(disk.path.parent).clear_disk()

        self.submit("clear", clear, lambda _: self.model.reset_pages(thumbnails_only=True))
        if not self.tasks.current:
            self.model.resume_readers()

    def _cancel_page_reads(self):
        if self._claimed_stop is not None:
            self._claimed_stop.set()
            self._claimed_stop = None
        self.files.cancel("prefetch")
        self.files.cancel("display_levels")
        self.files.cancel("result_levels")
        self._prefetch_target = None

    def _clear_page_cache(self):
        self._cancel_page_reads()
        self.pages = PageStore()
        self.active_page = None

    def _release_edited_page(self):
        """Resolve dirty edits before changing the inputs, pairing, or active project."""
        if not self.canvas.doc or not self.canvas.doc.dirty:
            return True
        if not self._confirm_discard_edits():
            return False
        self.clear_preview()
        return True

    def _is_page_remaking(self) -> bool:
        return bool(
            self._preview_remaking
            and self._remaking_page_id is not None
            and self.tasks.current
            and self.tasks.current[0] == "preview"
        )

    def _remake_queue_position(self, pid) -> int:
        if pid is None:
            return -1
        if self._is_page_remaking() and self._remaking_page_id == pid:
            return 0
        for pos, (queued_pair, _stage) in enumerate(self._remake_queue, 1):
            if queued_pair.raw.page_id == pid:
                return pos
        return -1

    def _is_page_remaking_or_queued(self, pid) -> bool:
        return self._remake_queue_position(pid) >= 0

    def _clear_remake_state(self, *, bump: bool = False, clear_queue: bool = False) -> None:
        if bump:
            self._remake_seq += 1
        self._preview_remaking = False
        self._remaking_page_id = None
        self._preview_target_name = ""
        if clear_queue:
            self._remake_queue.clear()
        if hasattr(self, "ed_loading_spinner"):
            self.ed_loading_spinner.hide()

    def clear_preview(self, *, hold=False):
        if hold:
            self.canvas.hold_frame()
            self.ref_canvas.hold_frame()
        else:
            self.release_held_frame()
        self._page_started = None
        self.seq += 1
        self._batch_edit_seq += 1
        self._batch_load_pending = False
        self._waiting_batch_page_id = None
        self._cancel_page_reads()
        self.files.cancel("batch_editor_open")
        if not self._is_page_remaking():
            self._clear_remake_state()
        if self.active_page and self.active_page.doc is self.canvas.doc and (
            not self.canvas.doc.dirty
            or any(k[0] == self.canvas.doc.id for k in self.saves.pending)
        ):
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

    def _reset_export_state(self):
        self._export_generation += 1
        self.saves.generation = self._export_generation
        self._clear_remake_state(bump=True, clear_queue=True)
        self._cancel_assignment_preview()
        self._batch_edit_seq += 1
        self.queue.clear()
        self.retry_batch = self.result = None
        self._row_results.clear()
        self._row_retries.clear()
        self.failed_rows.clear()
        self._batch_pending_pids.clear()
        self._batch_image_paths.clear()
        self._batch_project_paths.clear()
        self.status_bar._failure_summary = None
        self.status_bar.set_retry_count(0)
        if not self.tasks.current:
            self.status_bar.dismiss_result()

    def invalidate(self):
        if not self._release_edited_page():
            return
        self._close_match_overlay()
        self.remake_view.reset_filter()
        self._reset_export_state()
        if self.tasks.current and self.tasks.current[0] in ("match", "preview", "preflight", "export"):
            self.tasks.cancel()
        self.files.cancel("rename_plan")
        self._clear_page_cache()
        self.pairs = Pairs()
        self.saved_pages.clear()
        self.editor_queue_model.refresh()
        self.model.reset_pages()
        self.choices.select_page(-1)
        self.candidate.hide()
        self.result = None
        self.clear_preview()
        self._sync_remake_stats()
        self.sync_editor_chrome()

    def current(self):
        index = self.proxy.mapToSource(self.table.currentIndex())
        return index.row() if index.isValid() else -1

    def show_choices(self):
        if not self.tasks.current and self.current() >= 0:
            self.candidate.show()
            self.populate()

    def populate(self):
        i = self.current()
        if self.candidate.isHidden():
            return
        self.choices.select_page(i)
        self.table.delegate.pairing_row = i
        self.table.viewport().update()
        if 0 <= i < len(self.pairs.rows):
            pair = self.pairs.rows[i]
            self.candidate.set_target_page(i, pair.raw.display_name)
            target = pair.top
            idx_row = next((k for k, (page, _score) in enumerate(self.choices.items) if page == target), 0)
            self.listing.setCurrentIndex(self.choices.index(idx_row, 0))
        else:
            self.candidate.set_target_page(-1, "")

    def refresh(self, i=0, *, new_book=False, checked=None):
        if checked is None:
            checked = () if new_book else self._selected_rows()
        self.model.reset_pages(keep_cache=not new_book)
        sm = self.table.selectionModel()
        flags = QItemSelectionModel.SelectionFlag
        if self.pairs.rows:
            index = self.proxy.mapFromSource(self.model.index(i, 0))
            sm.setCurrentIndex(index, flags.NoUpdate)
            if index.isValid():
                self.table.scrollTo(index)
        selection = QItemSelection()
        for row in checked:
            idx = self.proxy.mapFromSource(self.model.index(row, 0))
            if idx.isValid():
                selection.select(idx, idx)
        sm.select(selection, flags.ClearAndSelect | flags.Rows)
        self.populate()
        self._sync_remake_stats()
        self.editor_queue_view.viewport().update()
        self.sync_editor_chrome()

    def choose(self, action):
        i = self.current()
        if i < 0 or self.tasks.current:
            return
        target = self.listing.currentIndex().data(Qt.ItemDataRole.UserRole) if action == "replace" else None
        if action == "replace":
            if target is None or self.candidate.isHidden():
                return
            mode = "default"
            top = self.pairs.rows[i].top
            if (top is None or top.page_id != target) and self.pairs.occupants(target, exclude_row=i):
                prompt = self.trx("该顶图已使用，允许复用？", "Reuse occupied translation?")
                if QMessageBox.question(self, "Manga Remake", prompt) != QMessageBox.StandardButton.Yes:
                    return
                mode = "reuse"
            return self._handle_candidate_replace(target, mode)
        if not self._release_edited_page():
            return
        try:
            self.pairs.choose(i, action, target)
        except ValueError as exc:
            return self.say(exc)
        if action in ("restore", "unlock") and self._reassign_current(restore=True):
            return
        self.clear_preview()
        self.refresh(i)

    def _open_model_manager(self):
        if self.tasks.current:
            self.say(self.trx("请等待当前任务完成", "Wait for the current task to finish"))
            return
        from ..inference.manifest import resolve_models_dir
        from .model_setup import ModelDialog

        root = resolve_models_dir(self.tasks.models)
        ModelDialog(root, self).exec()
        self.files.submit("startup_check", lambda _: startup_check(root), self.status_bar.set_environment)

    def values(self):
        paths = tuple(f.text().strip() for f in self.paths)
        cfg, ui = self.controls.values(paths)
        ui["strategy"] = read(self.strategy)
        return cfg, ui, paths

    def submit(self, name, job, done, *, cfg_override=None, preview_read=None, preview_target=None):
        if self._missing_plugin and name in {"preview", "preflight", "export", "save"}:
            return self.fail(ValueError(self._missing_plugin), task=name)
        try:
            if cfg_override is not None:
                cfg = cfg_override
                paths = tuple(f.text().strip() for f in self.paths)
                ui = dict(self.prefs.ui)
                ui["strategy"] = read(self.strategy)
            else:
                cfg, ui, paths = self.values()

            def run(work, token, notify):
                return job(work, token, notify, ui, paths)

            options = {} if preview_read is None else {"preview_read": (self.files.pool, preview_read)}
            if not self.tasks.submit(name, cfg, run, done, **options):
                self.say(self.trx("请先完成或取消当前任务", "Finish or cancel the current task"))
                return
            self.tasks.current[1].add_done_callback(self.wakeup.post)
            self.timer.start(100)
            self._cancel_assignment_preview()
            if preview_read is not None:
                # A page read can supersede a cancellable single-page render.
                if not self.stop.isHidden():
                    self.status_bar.set_running(False)
                self.remake_view.set_task_state(name)
                self.last = None
                if not self.canvas.held:
                    self.sync_editor_chrome()
                return
            remaking = name == "export"
            if name in ("export", "match"):
                self.status_bar._failure_summary = None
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
            if name == "preview":
                self.sync_editor_chrome()
            self.last = None
        except Exception as exc:
            self.fail(exc, task=name)

    def fail(self, exc, task="ui"):
        if task == "assignment_preview":
            self._cancel_assignment_preview()
        if task in ("preview", "batch_editor_open"):
            self.release_held_frame()
            self._batch_load_pending = False
        if task == "preview":
            self._clear_remake_state()
            self.editor_queue_model.invalidate_status()
            self.editor_queue_view.viewport().update()
            self.sync_editor_chrome()
            if not self._closing and self._remake_queue and not getattr(self, "_starting_next_remake", False):
                self._start_next_page_remake()
        log("error", "desktop_error", task=task, reason=type(exc).__name__)
        if task == "save" or self.stack.currentIndex() == 2:
            self.controls.show_error(str(exc))
        self.task_errors[task] = exc
        self.last = exc
        self.say(f"{self.state_text('failed')} ({task}) · {exc}")
        self.status_bar.show_message(self.message, error=True)
        self.status_bar.set_status(self.trx("错误", "Error"), "low", str(exc))

    def _poll_running_task(self, name, token, start):
        if name == "preview" and not self._preview_remaking:
            if not token.is_cancelled() and self.status_bar.dismiss.isHidden():
                page = self.current() + 1
                self.status_bar.pace_label.setText(self.trx(f"正在加载第 {page} 页…", f"Loading page {page}…"))
            return
        elapsed = self.flow.active_time(start) if name == "export" else monotonic() - start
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
            model_sec=self.flow.model_load_sec, export_sec=self.flow.export_sec,
        )
        self.remake_view.set_task_state(name, paused, token.is_cancelled())
        if name == 'match':
            self.remake_view.match_progress.set_progress(*self.tasks.match_progress)
        self.stop.setEnabled(name != "rename" and not token.is_cancelled())
        if token.is_cancelled():
            self.status_bar.stopping()
        self.say(f"{state} · {device} · {elapsed:.1f} s · {details} · FIFO {len(self.queue)}")
        if name == "preview" and not token.is_cancelled():
            img = getattr(self, "_preview_target_name", "") or f"#{self.current() + 1}"
            if self._remake_queue:
                self.status_bar.pace_label.setText(self.trx(
                    f"「{img}」重嵌中（排队 {len(self._remake_queue)} 页）",
                    f'Remaking "{img}" ({len(self._remake_queue)} queued)',
                ))
            else:
                self.status_bar.pace_label.setText(self.trx(f"「{img}」重嵌中", f'Remaking "{img}"'))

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
            if row_item.get("_generation", self._export_generation) != self._export_generation:
                continue
            if self.pairs.pages is not pages or self.paths[2].text().strip() != str(root).strip():
                continue
            if hasattr(job.pair, "raw"):
                pid = job.pair.raw.page_id
                status = row_item.get("status")
                if status == "cancelled":
                    self._row_results[pid] = (job.pair, "cancelled", monotonic())
                    self._refresh_result(pid)
                elif status not in ("render", "saving"):
                    self._row_results.pop(pid, None)
                    self._row_retries.pop(pid, None)
                    if status == "needs_review":
                        reason = _row_review_reason(row_item, self.trx) or self.trx("需复核", "Needs review")
                        self._row_results[pid] = (job.pair, "review", reason)
                    elif status in ("completed", "reused"):
                        self._row_results[pid] = (job.pair, "done", "")
                    elif status == "failed":
                        reason = str(row_item.get("error") or row_item.get("code") or "重嵌失败")
                        self._row_results[pid] = (job.pair, "failed", reason)
                        edits = {pid: job.edited} if job.edited is not None else {}
                        self._row_retries[pid] = (job.pair, row_item.get("_cfg", self._batch_cfg), edits)
                    self._refresh_result(pid)
                self._handle_page_done(
                    job.pair.raw.page_id,
                    row_item,
                    job.paths.get("project"),
                    job.paths.get("image"),
                )

    def _handle_page_done(self, pid, row_item, proj_path, image_path=None):
        status = row_item.get("status")
        if status in ("render", "saving"):
            if pid in self._batch_pending_pids:
                source = self.editor_queue_model.by_id.get(pid)
                self.status_bar.current_page = source + 1 if source is not None else None
                self._rendering_pid = pid
                old = self._row_results.get(pid)
                fading = old[2] if old and old[1] == "retrying" else None
                self._row_results[pid] = (row_item["pair"], "running" if status == "render" else "saving", fading)
                self._refresh_result(pid)
            return
        self._batch_pending_pids.discard(pid)
        if getattr(self, "_rendering_pid", None) == pid:
            self.status_bar.current_page = None
            self._rendering_pid = None
        status = row_item.get("status")
        src_idx = self.editor_queue_model.by_id.get(pid, -1)
        if status in ("completed", "needs_review", "reused"):
            cached = self.pages.get(pid)
            if cached and cached.doc.version == cached.doc.layers.edit_version:
                self.pages.discard(pid)
            self.saved_pages.add(pid)
            if proj_path is not None:
                self._batch_project_paths[pid] = proj_path
            if image_path is not None:
                self._batch_image_paths[pid] = image_path
            if src_idx >= 0:
                self.failed_rows.discard(src_idx)
            self.editor_queue_model.mark_saved(pid, review_reason=_row_review_reason(row_item, self.trx))
            waiting = self._waiting_batch_page_id == pid or self.identity == pid
            doc = self.canvas.doc
            if (waiting and self.stack.currentIndex() == 1 and not self.inspecting
                    and doc and doc.raw.page_id == pid and not doc.dirty
                    and self.active_page and self.active_page.proof and status != "reused"):
                self.clear_preview(hold=True)
                self.pages.discard(pid)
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
        if self._settings_write is not None and self._settings_write.done():
            self._finish_settings_write()
        self._drain_page_done_events()
        before = dict(self.saves.pending)
        self.saves.poll(self.say)
        if len(self.saves.pending) != len(before):
            for key, (_, _, item) in before.items():
                if key in self.saves.pending or key in self.saves.failed:
                    continue
                if getattr(item, "generation", self._export_generation) != self._export_generation:
                    continue
                doc = self.canvas.doc
                if doc and key[:2] == (doc.id, doc.version) and not doc.dirty:
                    self._saved_notice = key[:2]
                if isinstance(item, _ReplaceSave):
                    pid = item.raw.page_id
                    self.saved_pages.add(pid)
                    if item.target is not None:
                        self._batch_project_paths[pid] = item.target
                    if item.image_target is not None:
                        self._batch_image_paths[pid] = item.image_target
                    self.editor_queue_model.mark_saved(pid)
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
        elapsed = self.flow.active_time(start) if name == "export" else monotonic() - start
        if name == "export":
            self._drain_page_done_events()
        self.tasks.current = None
        self.status_bar.set_running(False)
        self.remake_view.set_task_state()
        try:
            if future.cancelled() or (token.is_cancelled() and name not in ("export", "rename")):
                if name == "preview":
                    self._clear_remake_state(clear_queue=True)
                    self.editor_queue_model.invalidate_status()
                    self.editor_queue_view.viewport().update()
                    self.sync_editor_chrome()
                self.say(self.state_text("cancelled"))
                if name in ("export", "preflight"):
                    self.status_bar.result_banner(0, 0, elapsed, True, timing=(
                        self.flow.model_load_sec, self.flow.export_sec) if name == "export" else None)
                return
            result = future.result()
            self.info.setText(f"{name}  ·  {elapsed:.2f} s")
            done(result)
            if name == "export" and isinstance(result, tuple) and isinstance(result[0], dict) and self.result is result[0]:
                rows = result[0]["rows"]
                ok = sum(r["status"] in ("completed", "needs_review", "reused") for r in rows)
                review = sum(r["status"] == "needs_review" for r in rows)
                bad = sum(r["status"] == "failed" for r in rows)
                conflicts = sum(r["status"] == "conflict" for r in rows)
                skipped = sum(r["status"] in ("unpaired", "excluded") for r in rows)
                pending = len(self.retry_batch[0]) if self.retry_batch else 0
                self.status_bar.result_banner(
                    ok, bad, elapsed, token.is_cancelled() or any(r["status"] == "cancelled" for r in rows),
                    conflicts, skipped, max(0, pending - bad - conflicts), review=review,
                    timing=(self.flow.model_load_sec, self.flow.export_sec))

            self.status_bar.set_retry_count(len(self.retry_batch[0]) if self.retry_batch else 0)
        except Exception as exc:
            if name == "rename" and (getattr(exc, "needs_invalidate", False) or "请手动恢复" in str(exc)):
                self.invalidate()
            self.fail(exc, task=name)
        finally:
            self._completing = False
            self._update_simple_threshold()
            if name == "preview" and not self.tasks.current and not self.canvas.doc:
                self.release_held_frame()
            if name in ("clear", "rename"):
                self.model.resume_readers()
            if not self.tasks.current and self.last is None and name not in ("export", "match"):
                self.status_bar.restore_result()
            if name == "export":
                for pid, (pair, state, _) in tuple(self._row_results.items()):
                    if state in ("running", "saving", "retrying"):
                        self._row_results[pid] = (pair, "cancelled", monotonic())
                        self._refresh_result(pid)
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

    def save(self):
        from copy import copy
        self._settings_timer.stop()
        if self._settings_write is not None:
            self._settings_timer.start()
            return
        if self._missing_plugin:
            self.controls.show_error(self._missing_plugin)
            return
        try:
            cfg, ui, _ = self.values()
        except (ValueError, EngineError) as exc:
            self.controls.show_error(str(exc))
            return
        # Startup prefers the folder cache over settings, including after a typed path change.
        cache_changed = self.path_cache.remember_folders(
            {slot: field.text() for slot, field in zip(PathCache.FOLDER_SLOTS, self.paths)},
            persist=False,
        )
        cache_snapshot = self.path_cache.snapshot() if cache_changed else None
        # Keep atomic file writes independent of the rendering queue.
        snapshot = copy(self.prefs)

        def write():
            if cache_snapshot is not None:
                self.path_cache.persist_snapshot(cache_snapshot[1], rev=cache_snapshot[0])
            snapshot.save(cfg, ui)
            return snapshot

        self._settings_write = self.files.pool.submit(write)
        self._settings_write.add_done_callback(self.wakeup.post)

    def _finish_settings_write(self):
        future, self._settings_write = self._settings_write, None
        if future is None:
            return True
        try:
            self.prefs = future.result()
        except Exception as exc:
            log("error", "desktop_settings_save_failed", reason=type(exc).__name__)
            self.controls.show_error(self.trx("设置保存失败", "Settings save failed") + f" · {exc}")
            return False
        log("info", "desktop_settings_saved", theme=self._theme_mode, zoom=self.zoom)
        return True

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
        was_dirty = bool(self.canvas.doc and self.canvas.doc.dirty)
        if was_dirty and not self.confirm_unsaved_edit_replacement("import"):
            return
        self.clear_preview()
        if not self._finish_settings_write():
            return
        self.prefs.original = original
        desktop = original.get("desktop", {})
        self.strategy.setCurrentIndex(max(0, self.strategy.findData(desktop.get("strategy", "name"))))
        self.configure(cfg, desktop)
        for field, value in zip(self.paths, (cfg.matching.raw_dir, cfg.matching.candidate_dir, cfg.output.output_root)):
            field.setText(value or "")
        self.apply_theme(desktop.get("theme"), desktop.get("color"))
        self.stack.setCurrentIndex(2)
        self._shortcut_changed()
        self.say(self.trx("已导入设置", "Settings imported"))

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
        self.files.submit(
            "rename_plan",
            lambda stop: None if stop.is_set() else plan_renames(rows),
            lambda plan: self._start_top_rename(rows, plan),
        )

    def _start_top_rename(self, rows, plan):
        if plan is None or rows != tuple(self.pairs.rows):
            return
        if self.tasks.current or self.queue or self.saves.pending:
            return self.say(self.trx("请等待当前任务完成", "Wait for pending tasks"))
        if self.canvas.doc and self.canvas.doc.dirty:
            return self.say(self.trx("请先保存当前编辑", "Save current edits first"))
        if not plan:
            return self.say(self.trx("没有需要重命名的顶图", "No top files need renaming"))
        if not self._confirm_top_rename(plan) or rows != tuple(self.pairs.rows):
            return

        def completed(_):
            self.retry_batch = None
            self.invalidate()
            self.say(self.trx(f"已重命名 {len(plan)} 个顶图，请重新匹配", f"Renamed {len(plan)} files. Match again."))

        wait = self._suspend_readers()

        def rename(*_):
            wait()
            return apply_renames(plan)

        self.submit("rename", rename, completed)
        if not self.tasks.current:
            self.model.resume_readers()

    def _pairing_preview(self, token, rows):
        current = self.tasks.current
        if self._closing or not current or current[2] is not token or token.is_cancelled() or current[1].done():
            return
        self.remake_view.show_pairing_preview(rows)

    def match(self):
        self._start_match(())

    def _start_match(self, checked_ids):
        if not self._release_edited_page():
            return
        pins = self.pairs.pins
        removed = frozenset(self._removed_raw)
        folder = self.model.disk.path.parent

        def job(w, t, n, u, p):
            if not all(p[:2]):
                raise ValueError("请选择底图和顶图 / Choose both input folders")
            n("match")
            return w.match(*p[:2], u["strategy"], manual=pins, token=t, excluded_raw=removed,
                           preview=lambda rows: self.pairingPreview.emit(t, rows), feature_folder=folder,
                           with_matrix=True)

        done = partial(self._install_match, checked_ids=checked_ids) if checked_ids else self.matched
        self.submit("match", job, done)

    def matched(self, result):
        self._install_match(result, ())

    def _install_match(self, result, checked_ids):
        if not self._release_edited_page():
            return
        self.remake_view.reset_filter()
        self._reset_export_state()
        self._clear_page_cache()
        self.pairs.install(*result)
        if self.pairs.matrix is None and self.strategy.currentData() in ("name", "order"):
            self.pairs.simple_strategy = self.strategy.currentData()
        source_cfg = self.tasks.work.runner.config if self.tasks.work else self._current_cfg_safe()
        self.pairs.score_matcher = source_cfg.matching.matcher_id
        self.saved_pages.clear()
        self.editor_queue_model.refresh()
        self.clear_preview()
        self.refresh(new_book=True, checked=self._rows_for_checks(checked_ids) if checked_ids else ())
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
        queue = self.editor_queue_model
        if self.stack.currentIndex() == 1 and (queue.filter_mode or queue._descending):
            pos = queue.row_for_source(self.current())
            dest = pos + delta if pos >= 0 else (0 if delta > 0 else queue.rowCount()-1)
            if 0 <= dest < queue.rowCount():
                self._on_queue_clicked(queue.index(dest))
            return
        dest = self.table.currentIndex().row() + delta
        if 0 <= dest < self.proxy.rowCount() and self.can_switch_page():
            self._browse_direction = 1 if delta > 0 else -1
            self._browse_row(self.proxy.mapToSource(self.proxy.index(dest, 0)).row())

    def _browse_row(self, row):
        started = monotonic()
        self._navigating = True
        try:
            if self._select_source_row(row):
                self.preview(browse=True)
                if self._page_started is not None and self.canvas.doc is None:
                    self._page_started = started
        finally:
            self._navigating = False

    def preview(self, stage=None, *, browse=False):
        i = self.current()
        if i < 0:
            return self.say(self.trx("请先选择一页", "Select a page"))
        pair = self.pairs.rows[i]
        if self._is_batch_running():
            return self._preview_during_batch(pair, stage=stage, browse=browse)
        if browse and not stage and self._is_page_remaking():
            return self._browse_during_remake(pair)
        pid = pair.raw.page_id
        if not browse and self._is_page_remaking():
            return self._enqueue_page_remake(pair, stage)
        if self.tasks.current and self.tasks.current[0] not in _PREVIEW_TASKS:
            return
        same_dirty = bool(self.canvas.doc and self.canvas.doc.dirty and self.canvas.doc.raw.page_id == pid)
        if same_dirty and not self.confirm_unsaved_edit_replacement(stage or "remake"):
            return
        if not same_dirty and not self._navigating and not self._release_edited_page():
            return
        started = monotonic()
        browsing = bool(browse and not stage and pair.top and not pair.decision.excluded)
        candidate = self.pages.get(pid) if browsing else None
        self.tasks.cancel()
        self._clear_remake_state(bump=True)
        claimed = self.files.claim("prefetch") if browsing and self._prefetch_target == pair and candidate is None else None
        self.clear_preview(hold=browsing and self.stack.currentIndex() == 1)
        if claimed:
            self._claimed_stop = claimed[1]
        self.identity = pid
        self.title.setText(pair.raw.relative_path)
        self.stack.setCurrentIndex(1)
        if not pair.top or pair.decision.excluded:
            return self.say(self.state_text("excluded" if pair.decision.excluded else "unmatched"))
        seq = self.seq
        self._page_started = started
        self._page_route = "render"
        if not browsing:
            self._start_page_remake(pair, stage)
        else:
            self._start_preview_browse(seq, pair, candidate, claimed)
        if not self.tasks.current:
            self._clear_remake_state()
            self.release_held_frame()
        elif not self.canvas.held:
            self.sync_editor_chrome()

    def _start_page_remake(self, pair, stage):
        pid = pair.raw.page_id
        self._remake_seq += 1
        rseq = self._remake_seq
        self._remaking_page_id = pid
        self._preview_remaking = True
        self._preview_target_name = pair.raw.path.name if pair.raw.path else pair.raw.display_name
        self.pages.discard(pid)

        def render(w, token, notify, ui, paths):
            key = self.preview_signature(pair, w.runner.config)
            return self._render_preview(w, token, stage, pair, key)

        self.submit("preview", render, lambda result: self._accept_remake_preview(rseq, pair, result))
        self.editor_queue_model.invalidate_status()
        self.editor_queue_view.viewport().update()

    def _enqueue_page_remake(self, pair, stage):
        pid = pair.raw.page_id
        if not pair.top or pair.decision.excluded:
            return self.say(self.state_text("excluded" if pair.decision.excluded else "unmatched"))
        if self._is_page_remaking_or_queued(pid):
            if (self.canvas.doc is not None and self.canvas.doc.raw.page_id != pid
                    and not self._navigating and not self.can_switch_page()):
                return self.sync_editor_chrome()
            self.clear_preview(hold=False)
            self.identity = pid
            self.title.setText(pair.raw.relative_path)
            self._switch_to_editor_tab()
            self.sync_editor_chrome()
            return
        same_dirty = bool(self.canvas.doc and self.canvas.doc.dirty and self.canvas.doc.raw.page_id == pid)
        if same_dirty and not self.confirm_unsaved_edit_replacement(stage or "remake"):
            return
        if not same_dirty and not self._navigating and not self._release_edited_page():
            return
        self.clear_preview(hold=False)
        self.pages.discard(pid)
        self._remake_queue.append((pair, stage))
        self.identity = pid
        self.title.setText(pair.raw.relative_path)
        self._switch_to_editor_tab()
        self.editor_queue_model.invalidate_status()
        self.editor_queue_view.viewport().update()
        self.sync_editor_chrome()
        name = pair.raw.path.name if pair.raw.path else pair.raw.display_name
        self.say(self.trx(
            f"已加入重嵌队列：{name}（排队 {len(self._remake_queue)} 页）",
            f"Queued for remake: {name} ({len(self._remake_queue)} queued)",
        ))

    def _start_next_page_remake(self) -> bool:
        if self._closing or self.tasks.current:
            return False
        self._starting_next_remake = True
        try:
            while self._remake_queue:
                queued_pair, queued_stage = self._remake_queue.popleft()
                cur_pair = next((p for p in self.pairs.rows if p.raw.page_id == queued_pair.raw.page_id), None)
                if cur_pair is None or not cur_pair.top or cur_pair.decision.excluded:
                    continue
                self._start_page_remake(cur_pair, queued_stage)
                if not self.tasks.current:
                    self._clear_remake_state()
                    continue
                self.editor_queue_model.invalidate_status()
                self.editor_queue_view.viewport().update()
                self.sync_editor_chrome()
                return True
        finally:
            self._starting_next_remake = False
        self.editor_queue_model.invalidate_status()
        self.editor_queue_view.viewport().update()
        self.sync_editor_chrome()
        return False

    def _start_preview_browse(self, seq, pair, candidate, claimed):
        pid = pair.raw.page_id
        try:
            cfg, _, paths = self.values()
            key = self.preview_signature(pair, cfg)
        except Exception as exc:
            return self.fail(exc, task="preview")
        models = self.tasks.models

        def read(token):
            if token.is_cancelled():
                return None, "cancelled"
            if candidate and candidate.valid(key, pair):
                return candidate, "memory"
            if claimed:
                prefetched = claimed[0].result()
                if token.is_cancelled():
                    return None, "cancelled"
                if prefetched and prefetched.valid(key, pair):
                    return prefetched, "inflight"
            return browse_project(pair, key, cfg, paths[2], models, token.is_cancelled)

        def loaded(result):
            if self._closing or self.seq != seq or self.identity != pid:
                return
            self._claimed_stop = None
            page, route = result
            if page:
                if page.proof:
                    self.editor_queue_model.mark_loaded(pid)
                self._page_route = route
                self._accept_preview(seq, pair, (key, page, None, page.outcome))
                return
            if route in ("missing", "rejected"):
                self.editor_queue_model.mark_unavailable(pair, failed=route == "rejected")
            self.release_held_frame()
            self.sync_editor_chrome()

        self.submit("preview", None, loaded, cfg_override=cfg, preview_read=read, preview_target=key)

    def _browse_during_remake(self, pair):
        pid = pair.raw.page_id
        if self.canvas.doc is not None and not self.inspecting and self.canvas.doc.raw.page_id == pid:
            self.identity = pid
            self._switch_to_editor_tab()
            self.sync_editor_chrome()
            return
        if (not self._navigating and self.canvas.doc is not None
                and self.canvas.doc.raw.page_id != pid and not self.can_switch_page()):
            return self.sync_editor_chrome()
        if self._is_page_remaking_or_queued(pid):
            self.clear_preview(hold=False)
            self.identity = pid
            self.title.setText(pair.raw.relative_path)
            self._switch_to_editor_tab()
            self.sync_editor_chrome()
            return
        started = monotonic()
        self.clear_preview(hold=bool(pair.top and not pair.decision.excluded and self.stack.currentIndex() == 1))
        self._page_started = started
        self._page_route = "remake_browse"
        self.identity = pid
        self.title.setText(pair.raw.relative_path)
        self._switch_to_editor_tab()
        if not pair.top or pair.decision.excluded:
            self.sync_editor_chrome()
            return self.say(self.state_text("excluded" if pair.decision.excluded else "unmatched"))
        self._open_page_during_remake(pair)

    def _open_page_during_remake(self, pair):
        pid = pair.raw.page_id
        cur_cfg = self._current_cfg_safe()
        cur_key = self._safe_preview_signature(pair, cur_cfg)
        cached = self.pages.get(pid)
        if cached and cur_key is not None and cached.valid(cur_key, pair):
            if cached.proof:
                self.editor_queue_model.mark_loaded(pid)
            return self._attach_batch_page(cached, cur_cfg, cur_key)
        output = self.paths[2].text().strip()
        models = self.tasks.models
        self._batch_edit_seq += 1
        seq = self._batch_edit_seq
        self._batch_load_pending = True
        self.sync_editor_chrome()

        def read(stop):
            if stop.is_set():
                return None, "cancelled"
            if cur_key is None:
                return None, "missing"
            return browse_project(pair, cur_key, cur_cfg, output, models, stop.is_set)

        def apply(result):
            if self._closing or seq != self._batch_edit_seq or self.identity != pid:
                return
            self._batch_load_pending = False
            page, route = result
            if page:
                if page.proof:
                    self.editor_queue_model.mark_loaded(pid)
                self._page_route = route
                self._attach_batch_page(page, cur_cfg, cur_key or page.key)
                return
            if route in ("missing", "rejected"):
                self.editor_queue_model.mark_unavailable(pair, failed=route == "rejected")
            self.release_held_frame()
            self.sync_editor_chrome()

        self.files.submit("batch_editor_open", read, apply)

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
        if (not self._navigating and self.canvas.doc is not None
                and self.canvas.doc.raw.page_id != pid and not self.can_switch_page()):
            return self.sync_editor_chrome()
        started = monotonic()
        cached = self.pages.get(pid)
        self.clear_preview(hold=bool(pair.top and not pair.decision.excluded and self.stack.currentIndex() == 1))
        self._page_started = started
        self._page_route = "batch"
        self.identity = pid
        self.title.setText(pair.raw.relative_path)
        self._switch_to_editor_tab()
        if not pair.top or pair.decision.excluded:
            self.sync_editor_chrome()
            return self.say(self.state_text("excluded" if pair.decision.excluded else "unmatched"))
        cur_cfg = self._current_cfg_safe()
        cur_key = self._safe_preview_signature(pair, cur_cfg)
        if cached and cached.doc.raw == pair.raw and cached.doc.top == pair.top:
            if cached.doc.version != cached.doc.layers.edit_version:
                return self._attach_batch_page(cached, cur_cfg, cur_key)
        else:
            cached = None
        pending_page = self._pending_save_page(pair, cur_key)
        if pending_page is not None:
            return self._attach_batch_page(pending_page, cur_cfg, cur_key)
        output = self.paths[2].text().strip()
        if not output and not cached:
            self.release_held_frame()
            self._waiting_batch_page_id = pid
            self.sync_editor_chrome()
            return self.say(
                self.trx(
                    "该页尚未重嵌，批量到达后将自动载入；可先在右侧队列选择已重嵌页面编辑",
                    "Page not remade yet; it will load automatically once processed, or pick a completed page.",
                )
            )
        self._load_batch_editor_page(pair, cur_cfg, cur_key, output, cached)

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
            if isinstance(item, _ReplaceSave) and item.generation != self._export_generation:
                continue
            if item.raw == pair.raw and item.top == pair.top:
                if best is None or save_key[1] > best[0]:
                    best = (save_key[1], item, save_key[0])
        if best is None:
            return None
        item = best[1]
        owner = item.owner()
        if owner is not None and owner.raw == pair.raw:
            doc = owner
        else:
            doc = Document.from_unsaved_snapshot(item, best[2])
            item.owner = ref(doc)
        return ReadyPage(key, doc, "reused", ("MRP",))

    def _attach_batch_page(self, page, cfg, key):
        pid = page.doc.raw.page_id
        self._batch_load_pending = False
        self._waiting_batch_page_id = None
        self.pages.discard(pid)
        self.active_page = page
        self.preview_key = key
        self._canvas_cfg = cfg
        self._attach_navigation_doc(page.doc)
        self.display((self.canvas.composite_image(), page.state, page.devices))
        log("info", "editor_batch_page_opened", page_id=str(pid))

    def _load_batch_editor_page(self, pair, cur_cfg, cur_key, output, cached=None):
        pid = pair.raw.page_id
        self._batch_edit_seq += 1
        seq = self._batch_edit_seq
        self._batch_load_pending = True
        self.sync_editor_chrome()
        batch_cfg = self._batch_cfg
        batch_key = self._safe_preview_signature(pair, batch_cfg) if batch_cfg is not None else None
        mrp_hint = self._batch_project_paths.get(pid)
        pending = pid in self._batch_pending_pids
        models = self.tasks.models

        def read(stop):
            if stop.is_set():
                return None
            if cached and cur_key is not None and cached.valid(cur_key, pair):
                return cached
            if not output:
                return None
            if pending:
                return browse_project(pair, cur_key, cur_cfg, output, models, stop.is_set)[0]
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
                self.release_held_frame()
                self._waiting_batch_page_id = pid
                self.canvas.attach(None)
                self.say(
                    self.trx(
                        "该页尚未重嵌，批量到达后将自动载入；可先在右侧队列选择已重嵌页面编辑",
                        "Page not remade yet; it will load automatically once processed, or pick a completed page.",
                    )
                )
                return
            if page.proof:
                self.editor_queue_model.mark_loaded(pid)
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
        if isinstance(layers, PageLayers):
            doc = Document(layers, pair.raw, pair.top)
            page = ReadyPage(key, doc, out.status.value, devices, outcome=outcome)
            return key, page, None, outcome
        return key, None, (qimage(layers.flattened), out.status.value, devices), outcome

    def _accept_remake_preview(self, rseq, pair, result):
        self._clear_remake_state()
        if self._closing or rseq != self._remake_seq or result is None:
            self.editor_queue_model.invalidate_status()
            self.editor_queue_view.viewport().update()
            self.sync_editor_chrome()
            if not self._closing and rseq == self._remake_seq and self._remake_queue:
                self._start_next_page_remake()
            return
        key, page, image, outcome = result
        cfg = self.values()[0]
        pid = pair.raw.page_id
        cur_pair = next((p for p in self.pairs.rows if p.raw.page_id == pid), None)
        if cur_pair is None or key != self.preview_signature(cur_pair, cfg):
            if self.identity == pid:
                self.clear_preview()
            self.say(self.trx("页面或设置已改变，请重新预览", "Preview changed · refresh"))
            self.editor_queue_model.invalidate_status()
            self.editor_queue_view.viewport().update()
            self.sync_editor_chrome()
            if not self._closing and self._remake_queue:
                self._start_next_page_remake()
            return
        if outcome is not None:
            if outcome.status == PageBusinessStatus.NEEDS_REVIEW:
                self.editor_queue_model.set_review(pid, _outcome_review_reason(outcome, self.trx))
            elif outcome.status == PageBusinessStatus.COMPLETED:
                self.editor_queue_model.set_review(pid, None)
        if self.identity == pid:
            self.preview_key = key
            if page:
                self.pages.discard(pid)
                self.active_page = page
                self._attach_navigation_doc(page.doc)
                image = self.canvas.composite_image(), page.state, page.devices
                self._prefetch_neighbor(cfg, key[-1])
            self.display(image)
            self.editor_queue_view.viewport().update()
            if not self._closing and self._remake_queue:
                self._start_next_page_remake()
            return
        if page:
            self.pages.put(page)
        self.editor_queue_model.invalidate_status()
        self.editor_queue_view.viewport().update()
        self.sync_editor_chrome()
        name = pair.raw.path.name if pair.raw.path else pair.raw.display_name
        self.say(self.trx(f"「{name}」重嵌完成", f'Remade "{name}"'))
        if not self._closing and self._remake_queue:
            self._start_next_page_remake()

    def _accept_preview(self, seq, pair, result):
        if self._closing or seq != self.seq or result is None:
            return
        key, page, image, outcome = result
        index = self.current()
        cfg = self.values()[0]
        if self.identity != pair.raw.page_id or index < 0 or key != self.preview_signature(self.pairs.rows[index], cfg):
            self.clear_preview()
            return self.say(self.trx("页面或设置已改变，请重新预览", "Preview changed · refresh"))
        self.preview_key = key
        if outcome is not None:
            if outcome.status == PageBusinessStatus.NEEDS_REVIEW:
                self.editor_queue_model.set_review(
                    self.identity, _outcome_review_reason(outcome, self.trx)
                )
            elif outcome.status == PageBusinessStatus.COMPLETED:
                self.editor_queue_model.set_review(self.identity, None)
        self._preview_remaking = False
        self.ed_loading_spinner.hide()
        if page:
            self.pages.discard(self.identity)
            self.active_page = page
            self._attach_navigation_doc(page.doc)
            image = self.canvas.composite_image(), page.state, page.devices
            self._prefetch_neighbor(cfg, key[-1])
        self.display(image)

    def _rebuild_result_levels(self, doc):
        if doc is None or self.canvas.doc is not doc or self._closing or doc.before:
            return
        if max(doc.mask.shape) <= 800 or self.pages.budget < 64 << 20:
            return
        snapshot = doc.composite.copy()
        version = doc.version

        def install(result_levels):
            if self.canvas.doc is not doc or self._closing or not result_levels:
                return
            if doc.before or doc.version != version:
                return
            levels = getattr(doc, "display_levels", None)
            if isinstance(levels, dict):
                levels["result"] = result_levels
                doc._result_levels_version = version
                self.canvas.update()

        self.files.submit("result_levels", lambda stop: build_result_levels(snapshot, stop), install)

    def _attach_navigation_doc(self, doc):
        self.canvas.attach(doc)
        if self._page_started is not None:
            self._page_ready_ms = (monotonic() - self._page_started) * 1000
        if not hasattr(doc, "display_levels") and max(doc.mask.shape) > 800 and self.pages.budget >= 64 << 20:
            layers = doc.layers

            def install(levels):
                if self.canvas.doc is not doc or self._closing:
                    return
                stale = bool(doc.before or doc.version != layers.edit_version)
                if stale:
                    levels.pop("result", None)
                    doc._result_levels_version = None
                else:
                    doc._result_levels_version = layers.edit_version
                doc.display_levels = levels
                self.canvas.update()
                self.ref_canvas.update()
                if stale and not doc.before:
                    self._rebuild_result_levels(doc)

            self.files.submit("display_levels", lambda stop: build_levels(layers, stop), install)

    def _editor_first_paint(self):
        if getattr(self, "_page_started", None) is None or self._closing:
            return
        elapsed = (monotonic() - self._page_started) * 1000
        self._page_started = None
        self._sync_editor_metrics()
        self.status_bar.editor_info.setToolTip(self.trx(
            f"首帧 {elapsed:.0f} ms · 缓存 {self.pages.used >> 20} / {self.pages.budget >> 20} MiB",
            f"First paint {elapsed:.0f} ms · Cache {self.pages.used >> 20} / {self.pages.budget >> 20} MiB",
        ))
        log("info", "editor_page_loaded", route=self._page_route,
            elapsed_ms=round(self._page_ready_ms, 3), first_paint_ms=round(elapsed, 3),
            cache_bytes=self.pages.used, budget_bytes=self.pages.budget)

    def _prefetch_neighbor(self, cfg, plan_digest):
        output = self.paths[2].text().strip()
        if not output or self._closing or self.model.suspended or not self.pages.budget:
            return
        origin = self.table.currentIndex().row()
        step = self._browse_direction
        seq = self.seq
        models = self.tasks.models
        neighbors = []
        protected = set()
        queue = self.editor_queue_model
        ordered = queue._descending or queue.filter_mode
        if ordered:
            origin = queue.row_for_source(self.current())
        for delta in (step, 2 * step, -step):
            src = (queue.source_row(origin + delta) if ordered else
                   self.proxy.mapToSource(self.proxy.index(origin + delta, 0)).row())
            if src < 0:
                continue
            pair = self.pairs.rows[src]
            if pair.top and not pair.decision.excluded and pair.raw.path and pair.top.path:
                if self.pages.get(pair.raw.page_id):
                    if delta in (step, -step):
                        protected.add(pair.raw.page_id)
                else:
                    neighbors.append(pair)

        def advance():
            if self._closing or self.seq != seq or not neighbors or self.model.suspended:
                return
            pair = neighbors.pop(0)
            key = (pair.raw, pair.top, pair.decision.excluded, plan_digest)
            self._prefetch_target = pair

            def read(stop):
                return read_saved(pair, key, cfg, output, models, stop.is_set)

            def ready(page):
                self._prefetch_target = None
                if self.seq != seq or self._closing:
                    return
                if page is not None and pair.raw.page_id != self.identity:
                    self.pages.put(page, prefetch=True, protect=protected)
                    protected.add(pair.raw.page_id)
                    log("info", "editor_prefetch_completed", cached=self.pages.get(pair.raw.page_id) is page)
                advance()

            self.files.submit("prefetch", read, ready)

        advance()

    def display(self, result):
        self.frame, state, devices = result
        self.draw()
        self.say(self.trx("就绪", "Ready"))
        self._sync_editor_metrics()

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
            if not self._release_edited_page():
                return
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
        self.start_next(retry=True)

    def _pairs_current(self, pairs):
        by_id = self.editor_queue_model.by_id
        for pair in pairs:
            idx = by_id.get(pair.raw.page_id)
            if idx is None or self.pairs.rows[idx] != pair:
                return False
        return True

    def start_next(self, *, retry=False):
        try:
            self._start_queued_export(retry=retry)
        finally:
            if self.queue and not self.tasks.current:
                self.wakeup.post()

    def _start_queued_export(self, *, retry=False):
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
            self.confirm(planned, retry=retry)

        self.remake_view.set_batch_count(len(pairs))
        self.submit("preflight", plan, ready, cfg_override=cfg)

    def _export_targets(self, all_pages: bool, i: int):
        if all_pages:
            return self.pairs.targets()
        if self.stack.currentIndex() == 1:
            return (self.pairs.rows[i],)
        selected = self._selected_rows()
        return self.pairs.targets(selected or None)

    def export(self, all_pages=False, *, targets=None):
        if self._assignment_commit:
            return self.say(self.trx("正在更新配对", "Updating pairs"))
        if targets is None and self.stack.currentIndex() == 1 and self.inspecting:
            return self.save_as()
        if self.canvas.held and not all_pages and self.stack.currentIndex() == 1:
            return self.say(self.trx("正在切换页面，请稍后保存", "Wait for the new page before saving"))
        if self._is_batch_running() and not all_pages and self.stack.currentIndex() == 1:
            return self._save_editor_during_batch()
        i = self.current()
        editor = self.stack.currentIndex() == 1
        missing = editor and not all_pages and i < 0
        if not self.paths[2].text().strip() or not self.pairs.rows or missing:
            return self.say(self.trx("请选择页面与输出目录", "Select pages and an output folder"))
        pairs = targets if targets is not None else self._export_targets(all_pages, i)
        if not pairs:
            return self.say(self.trx("没有可重嵌的配对", "No paired pages"))
        if not all_pages and editor:
            try:
                valid = self.preview_key == self.preview_signature(pairs[0], self.values()[0])
            except (ValueError, RuntimeError, EngineError) as exc:
                return self.fail(exc)
            if not valid:
                if not self.canvas.doc or not self.canvas.doc.dirty:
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
                edits[doc.raw.page_id] = doc.freeze()
        version = doc.version if doc else None

        def valid():
            if doc and doc.version != version:
                return False
            return not editor or all_pages or (self.current() >= 0 and self.pairs.rows[self.current()] == pairs[0])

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

    def _resolve_default_image_target(self, doc, pid, out_root: Path, cfg) -> Path | None:
        if cfg.output.exporter_id != AlgorithmId.EXPORT_IMAGE:
            return None
        existing = self._resolve_batch_image_target(doc, pid, out_root)
        if existing is not None:
            return existing
        ext = cfg.output.output_format.value.lower()
        if ext not in ENCODERS:
            return None
        cand = out_root / "remake" / "remake_output" / Path(doc.raw.relative_path).parent / f"{doc.raw.display_name}.{ext}"
        if cand.is_symlink() or not cand.resolve().is_relative_to(out_root):
            return None
        return cand

    def _editor_project_target(self, doc, root):
        path = self._batch_project_paths.get(doc.raw.page_id)
        if path and path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root):
            return path
        return project_path(root, doc.raw)

    def _queue_editor_save(self, doc, root, target):
        doc.finish()
        key = (doc.id, doc.version, target)
        if key in self.saves.pending:
            return
        cfg = self._batch_cfg or self._current_cfg_safe()
        image = self._resolve_default_image_target(doc, doc.raw.page_id, root, cfg)
        snapshot = _ReplaceSave(
            ref(doc), doc.freeze(), doc.raw, doc.top, dict(doc.meta), target,
            cfg=cfg, root=root, generation=self._export_generation, models=self.tasks.models,
            source_layers=doc.layers, image_target=image,
        )
        self.saves.failed.pop(key, None)
        self.saves.enqueue(key, snapshot)

    def _auto_save_on_page_switch(self, doc) -> bool:
        if doc is None or not doc.dirty:
            return True
        if self.inspecting:
            return self._save_as_checked()
        out_text = self.paths[2].text().strip()
        if not out_text:
            self.say(self.trx("请先选择输出目录后再保存", "Choose an output folder before saving"))
            return False
        out_root = Path(out_text).resolve()
        pid = doc.raw.page_id
        if pid in self._batch_pending_pids:
            self.say(self.trx("批量任务正在处理该页，暂不可自动保存", "Batch remake is processing this page; auto-save skipped"))
            return False
        mrp_path = self._editor_project_target(doc, out_root)
        self._queue_editor_save(doc, out_root, mrp_path)
        log("info", "editor_autosave_submitted", page_id=str(pid), version=doc.version)
        self.sync_editor_chrome()
        self.say(self.trx("正在保存编辑…", "Saving edits…"))
        return True

    def _save_editor_during_batch(self):
        doc = self.canvas.doc
        if doc is None:
            return self.say(self.trx("当前页尚未加载完成，暂不可保存", "Current page is not loaded yet"))
        out_text = self.paths[2].text().strip()
        if not out_text:
            return self.say(self.trx("请选择输出目录", "Select an output folder"))
        out_root = Path(out_text).resolve()
        pid = doc.raw.page_id
        mrp_path = self._editor_project_target(doc, out_root)
        saved_known = (
            pid in self.saved_pages
            or pid in self.editor_queue_model._saved_ids
            or mrp_path.is_file()
        )
        if pid in self._batch_pending_pids or not saved_known:
            return self.save_as()
        self._queue_editor_save(doc, out_root, mrp_path)
        log("info", "editor_batch_save_submitted", page_id=str(pid), version=doc.version)
        self.sync_editor_chrome()
        self.say(
            self.trx(
                "正在保存编辑（批量重制仍在后台进行）",
                "Saving edits to project file (batch remake still running)",
            )
        )

    def confirm(self, planned, *, retry=False):
        jobs, root, cfg = planned
        tally = Counter("unmatched" if j.status == "unpaired" else j.status for j in jobs)
        summary = "    ".join(
            f"{self.state_text(k)}  {tally[k]}"
            for k in ("ready", "resume", "reused", "conflict", "excluded", "unmatched", "failed")
        )
        self.say(summary)
        policy = self.decide(summary, jobs, cfg)
        if retry and tally["conflict"] and not cfg.output.overwrite_existing_remake:
            policy = "version"
        if not policy:
            return
        self.flow = Flow()
        pages = self.pairs.pages
        generation = self._export_generation
        self._batch_cfg = cfg
        self._batch_pending_pids = {
            j.pair.raw.page_id
            for j in jobs
            if hasattr(j.pair, "raw")
            and (
                j.status in ("ready", "resume")
                or (policy == "overwrite" and j.status in ("conflict", "reused"))
                or (policy == "version" and j.status == "conflict")
            )
        }

        for pid in self._batch_pending_pids:
            old = self._row_results.pop(pid, None)
            self._row_retries.pop(pid, None)
            if old:
                if old[1] == "failed":
                    self._row_results[pid] = (old[0], "retrying", monotonic())
                self._refresh_result(pid)

        def on_page_done(job, row_item):
            if self._closing:
                return
            self._page_done_events.put((pages, root, job, dict(row_item, _cfg=cfg, _generation=generation)))
            self.wakeup.post()

        def run(w, t, n, u, p):
            current = jobs
            if policy == "version":
                edits = {j.pair.raw.page_id: j.edited for j in jobs if j.edited}
                current = preflight(w, [j.pair for j in jobs], root, policy=policy, token=t, edits=edits)
            elif policy == "overwrite":
                batch.prepare_overwrite_jobs(current, cfg)
            def notify(stage, *args, **kwargs):
                if stage in ("render", "export") and args and 1 <= args[0] <= len(current):
                    job = current[args[0] - 1]
                    if job.status in ("ready", "resume"):
                        on_page_done(job, {"status": "render" if stage == "render" else "saving", "pair": job.pair})
                return n(stage, *args, **kwargs)
            prev_recompute = w.runner.recompute
            if policy == "overwrite" and cfg.output.overwrite_existing_remake:
                w.runner.recompute = "*"
            try:
                result = self.flow.run(w, current, policy, t, notify, on_page_done=on_page_done)
            finally:
                w.runner.recompute = prev_recompute
            return result, current

        def complete(outcome):
            if self._closing:
                return
            result, current = outcome
            self._batch_cfg = None
            self._batch_pending_pids.clear()
            self._waiting_batch_page_id = None
            if generation != self._export_generation or self.pairs.pages is not pages or self.paths[2].text().strip() != str(root).strip():
                return
            failed = [job for job, row in zip(current, result["rows"], strict=True)
                      if row["status"] in ("failed", "conflict") and hasattr(job.pair, "raw")]
            edits = {job.pair.raw.page_id: job.edited for job in failed if job.edited is not None}
            retry = [job.pair for job in failed]
            if self.retry_batch and self.retry_batch[1] == cfg:
                processed = {j.pair.raw.page_id for j in current if hasattr(j.pair, "raw")}
                for pair in self.retry_batch[0]:
                    pid = pair.raw.page_id
                    if pid not in processed and self._pairs_current((pair,)):
                        retry.append(pair)
                        if pid in self.retry_batch[2]:
                            edits[pid] = self.retry_batch[2][pid]
            self.retry_batch = (tuple(retry), cfg, edits) if retry else None
            self.finished(result, current)

        self.submit("export", run, complete, cfg_override=cfg)
        if not self._is_batch_running():
            self._batch_cfg = None
            self._batch_pending_pids.clear()

    def decide(self, summary, jobs, cfg):
        if cfg.output.overwrite_existing_remake or (len(jobs) == 1 and jobs[0].edited is not None):
            return "overwrite"
        return "skip"

    def _confirm_export_edit(self, job):
        snapshot = getattr(job, "edited", None)
        if snapshot is None or not snapshot.edit_document_id:
            return
        target = job.paths.get("project")
        if target is None:
            return
        self.saves.resolve_revision((snapshot.edit_document_id, snapshot.edit_version, target))
        doc = self.canvas.doc
        if doc and doc.id == snapshot.edit_document_id and doc.raw == job.pair.raw:
            doc.confirm(snapshot.edit_version)
            if not doc.dirty and doc.version == snapshot.edit_version:
                self._saved_notice = (doc.id, doc.version)
            self._update_edit_state()

    def _sync_outcome_filter(self):
        mode = getattr(self.proxy, "count_mode", None)
        for key in ("needs_review", "conflict"):
            item = self.status_bar.summary.counts[key]
            if bool(item.property("active")) != (mode == key):
                item.setProperty("active", mode == key)
                item.style().unpolish(item)
                item.style().polish(item)

    def _clear_outcome_filter(self):
        if getattr(self.proxy, "count_mode", None) in ("needs_review", "conflict"):
            self.proxy.filter_counts(None)
            self._sync_outcome_filter()

    def _filter_outcome(self, key):
        if getattr(self.proxy, "count_mode", None) == key:
            self._clear_outcome_filter()
            return
        pages = self._result_pages.get(key)
        if not pages:
            return
        self.stack.setCurrentWidget(self.remake_view)
        self.remake_view.reset_filter()
        self.proxy.setFilterFixedString("")
        self.proxy.filter_counts(key, pages)
        self._sync_outcome_filter()

    def _record_export_outcomes(self, result, jobs=None):
        self._result_pages = {"needs_review": set(), "conflict": set()}
        ok_statuses = {"completed", "reused", "needs_review"}
        if jobs is not None:
            idx_by_id = self.editor_queue_model.by_id
            for job, row_item in zip(jobs, result["rows"]):
                if not hasattr(job.pair, "raw"):
                    continue
                pid = job.pair.raw.page_id
                status = row_item.get("status")
                if status in self._result_pages:
                    self._result_pages[status].add(pid)
                if status in ok_statuses:
                    review_reason = _row_review_reason(row_item, self.trx)
                    self._confirm_export_edit(job)
                    if self._row_results.get(pid, (None,))[0] != job.pair:
                        state = "review" if review_reason else "done"
                        self._row_results[pid] = (job.pair, state, review_reason or "")
                        self._refresh_result(pid)
                    self.saved_pages.add(pid)
                    self.editor_queue_model.mark_saved(pid, review_reason=review_reason)
                    self.failed_rows.discard(idx_by_id.get(pid, -1))
                elif status == "failed" and pid in idx_by_id:
                    if pid not in self._row_retries and self.retry_batch:
                        reason = str(row_item.get("error") or row_item.get("code") or "重嵌失败")
                        self._row_results[pid] = (job.pair, "failed", reason)
                        self._row_retries[pid] = (job.pair, self.retry_batch[1],
                                                  {pid: job.edited} if job.edited is not None else {})
                        self._refresh_result(pid)
                    self.failed_rows.add(idx_by_id[pid])
            return
        for row_item in result["rows"]:
            status = row_item.get("status")
            page, name = row_item.get("page"), row_item.get("name")
            for idx, pair in enumerate(self.pairs.rows):
                if (page and pair.raw.relative_path == page) or (name and pair.raw.display_name == name):
                    if status in self._result_pages:
                        self._result_pages[status].add(pair.raw.page_id)
                    if status in ok_statuses:
                        self.saved_pages.add(pair.raw.page_id)
                        self.editor_queue_model.mark_saved(
                            pair.raw.page_id, review_reason=_row_review_reason(row_item, self.trx)
                        )
                        self.failed_rows.discard(idx)
                    elif status == "failed":
                        self.failed_rows.add(idx)

    def finished(self, result, jobs=None):
        self.result = result
        self._record_export_outcomes(result, jobs)
        self.editor_queue_view.viewport().update()
        bad = next((r for r in result["rows"] if r.get("error")), None)
        summary = self.counts(r["status"] for r in result["rows"])
        if bad:
            summary += f"  ·  {bad['stage']} / {bad['name']} / {bad['error']}"
        self.say(summary)
        self.status_bar.set_retry_count(len(self.retry_batch[0]) if self.retry_batch else 0)
        self.sync_editor_chrome()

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
        discard_btn = box.addButton(tr("放弃修改", "Discard changes"), role.DestructiveRole)
        save_btn = box.addButton(tr("另存工程", "Save MRP as"), role.ActionRole)
        cancel_btn = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel_btn)
        box.exec()
        chosen = box.clickedButton()
        if chosen is discard_btn:
            log("info", "edit_replacement_confirmed", action="discard", reason=reason)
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
        if not self._finish_settings_write():
            event.ignore()
            return
        if self._settings_timer.isActive():
            self.save()
            if not self._finish_settings_write():
                event.ignore()
                return
        self.saves.pool.shutdown(wait=False)
        self._closing = True
        self._close_match_overlay()
        app = QApplication.instance()
        if app is not None and hasattr(self, "_mouse_shortcut_filter"):
            app.removeEventFilter(self._mouse_shortcut_filter)
        self.seq += 1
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
    app.setApplicationName("manga-remake-ui")
    app.setApplicationDisplayName(f"manga-remake-ui v{__version__}")
    app.setApplicationVersion(__version__)
    import os

    reason = ""
    if os.environ.get("MANGA_PORTABLE_START") == "1":
        from ..inference.device import emit_inference_log
        from ..inference.manifest import load_models_manifest, resolve_models_dir
        from ..inference.model_transfer import is_cached_ready
        from ..inference.startup import probe_acceleration
        from .model_setup import ModelDialog

        models_root = resolve_models_dir(models)
        if is_cached_ready(models_root, load_models_manifest()):
            reason = probe_acceleration(models_root)
        else:
            dialog = ModelDialog(models_root, startup=True)
            if not dialog.exec():
                return 0
            reason = dialog.cpu_reason
        if reason:
            os.environ["MANGA_LAYOUT_FORCE_CPU"] = "1"
            emit_inference_log("info", "portable_cpu_selected", reason=reason)
    window = Window(path, models, extensions=extensions)
    window.show()
    if reason:
        gpu = window.controls.fields["resource", "use_gpu_directml"]
        gpu.setEnabled(False)
        gpu.setToolTip(reason)
        window.status_bar.set_cpu_reason(reason)
    return app.exec()
