"""Manga Remake · desktop workbench."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
from time import monotonic
from typing import Any
from weakref import ref

from PyQt6.QtCore import QEvent, QItemSelection, QItemSelectionModel, QObject, Qt, QTimer, QUrl, pyqtSignal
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
from ..editor.canvas import build_levels, build_result_levels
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
from .pipeline_panel import PipelinePanel
from .pages import PageStore, ReadyPage, browse_project, read_existing_project, read_saved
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
        return self.target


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
            self.prefs.ui.pop("active_preset_id", None)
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
        self._suppress_tab_auto_open = False
        self._waiting_batch_page_id = None
        self._batch_cfg = None
        self._batch_pending_pids = set()
        self._batch_project_paths = {}
        self._batch_image_paths = {}
        self._page_done_events = SimpleQueue()
        self._export_generation = 0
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
        # Older settings saved the previous default even if it was never changed.
        if (self._theme_mode == "dark" and "palette_version" not in self.prefs.ui
                and self.prefs.ui.get("color", "blue") == "blue"):
            self.prefs.ui["color"] = "coral"
        self._accent_color = self.prefs.ui.get("color", "blue")
        self.zoom = 1.0
        self.palette = get_palette(self._theme_mode, self._accent_color)
        self.anim_driver = AnimationDriver(self, reduce_motion=False)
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
        self._init_pipeline_panel()
        if self._missing_plugin:
            self.pipeline_panel.show_conflict(self._missing_plugin)
        self._bind_path_watchers()
        self.apply_theme()
        self._bind_app_shortcuts()
        self._bind_ed_shortcuts()
        self._install_mouse_shortcut_filter()
        self._sync_mouse_shortcuts()
        self.canvas.preview_on_space = self._app_shortcuts[0].key() == QKeySequence('Space')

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
        self._app_shortcut_actions = (
            ("preview", self._preview_shortcut),
            ("export", self._export_shortcut),
            ("match", self.match),
        )
        for key, func in self._app_shortcut_actions:
            spec = read(self.controls.desktop[key])
            seq = QKeySequence() if normalize_mouse_shortcut(spec) else QKeySequence(spec)
            shortcut = QShortcut(seq, self)
            shortcut.activated.connect(lambda f=func: f() if self.stack.currentIndex() != 2 else None)
            self._app_shortcuts.append(shortcut)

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

    def _export_shortcut(self):
        if self.stack.currentIndex() == 1:
            self.export()
        elif not self.tasks.current:
            self._batch_action()

    def _preview_shortcut(self):
        if self.stack.currentIndex() == 1:
            self.toggle_preview_layer()
        else:
            self.preview(browse=True)

    def _shortcut_changed(self):
        if not self.controls._check_shortcuts():
            return
        self._sync_mouse_shortcuts()
        self.canvas.preview_on_space = self._app_shortcuts[0].key() == QKeySequence("Space")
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
        self.tooltips.register(self.status_bar.pause_btn)
        self.tooltips.register(self.status_bar.stop)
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
        self.status_bar.stopRequested.connect(self._stop_batch)

    def _on_tab_changed(self, idx: int):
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
        self.recalc = self.remake_view.recalc
        self.candidate = self.remake_view.candidate
        self.listing = self.remake_view.candidate.listing

        self.model = Table(self)
        self._threshold_request = None
        self._threshold_timer = QTimer(self)
        self._threshold_timer.setInterval(150)
        self._threshold_timer.timeout.connect(self._check_threshold_request)
        self.model.modelAboutToBeReset.connect(self._cancel_threshold_request)
        self.proxy = MatchSortProxy(self)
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
        self.remake_view.rowActionRequested.connect(self._handle_row_action)
        self.remake_view.bulkActionRequested.connect(self._handle_bulk_action)
        self.remake_view.candidateReplaceRequested.connect(self._handle_candidate_replace)

    def _batch_action(self):
        if self.tasks.current:
            if self.tasks.current[0] != "export":
                return
            self.pause()
            return
        if self._threshold_request is not None:
            self._cancel_threshold_request()
            return
        rows = tuple(i for i, pair in enumerate(self.pairs.rows) if pair.top and not pair.decision.excluded)
        if not rows:
            return self.say(self.trx("没有可重嵌的配对", "No paired pages"))
        self._threshold_request = rows
        self._check_threshold_request()

    def _cancel_threshold_request(self):
        if self._threshold_request is None:
            return
        self._threshold_timer.stop()
        self._threshold_request = None
        self.remake_view.set_score_wait(False)
        if not self.tasks.current:
            self.status_bar.set_running(False)
            self.status_bar.restore_result()

    def _check_threshold_request(self):
        if self._threshold_request is None:
            return
        rows = self._threshold_request
        threshold = self.remake_view.threshold_stepper.value()
        scores = self.model.pair_scores
        if any(i not in scores.scores and i not in scores.failed for i in rows):
            if not self._threshold_timer.isActive():
                self._threshold_timer.start()
                self.remake_view.set_score_wait(True)
                self.say(self.trx("等待匹配度计算…", "Waiting for scores…"))
            return
        self._cancel_threshold_request()
        targets = tuple(self.pairs.rows[i] for i in rows if scores.scores.get(i, -1) >= threshold)
        if not targets:
            msg = self.trx("没有匹配度达到阈值的配对", "No pairs at or above threshold")
            if scores.failed:
                msg += self.trx(f" · {len(scores.failed)} 页评分失败", f" · {len(scores.failed)} scores failed")
            self.remake_view.stats_label.setText(msg)
            self.remake_view.stats_label.setToolTip(msg)
            return self.say(msg)
        self.export(True, targets=targets)

    def _match_with_strategy(self, key: str):
        idx = self.strategy.findData(key)
        if idx >= 0:
            self.strategy.setCurrentIndex(idx)
        self.match()

    def _on_header_threshold_changed(self, val: float):
        if not hasattr(self, "controls"):
            return
        cfg = self.controls.cfg
        self.controls.cfg = replace(cfg, matching=replace(cfg.matching, similar_threshold=float(val)))
        self._settings_timer.start()

    def _select_source_row(self, src_row: int) -> bool:
        """Focus the page for an action without changing the batch checkboxes."""
        if not (0 <= src_row < len(self.pairs.rows)):
            return False
        p_idx = self.proxy.mapFromSource(self.model.index(src_row, 0))
        if not p_idx.isValid():
            return False
        self.table.selectionModel().setCurrentIndex(p_idx, QItemSelectionModel.SelectionFlag.NoUpdate)
        return True

    def _open_match_image(self, idx):
        if self.model.suspended:
            return
        from PyQt6.QtCore import QEvent, QSize
        from PyQt6.QtWidgets import QLabel
        from PyQt6.QtGui import QPixmap
        from .table import ROLE_PAIR, thumb
        if idx.column() not in (1, 3):
            return
        pair = idx.data(ROLE_PAIR)
        if pair is None:
            return
        page = pair.raw if idx.column() == 1 else pair.top
        if page is None:
            return
        from .motion import tween
        from PyQt6.QtGui import QPainter, QColor
        from PyQt6.QtCore import QRectF, QPointF
        from .table import ROLE_PIXMAP
        origin = self.table.visualRect(idx)
        origin.moveTopLeft(self.table.viewport().mapTo(self, origin.topLeft()))
        column = idx.column()
        class Preview(QLabel):
            original = None
            amount = 0.
            zoom = 1.
            pan = QPointF()
            drag = None
            closing = False

            def frame(view, t):
                view.amount = t
                view.dismiss.setVisible(t > .75)
                view.update()

            def paintEvent(view, event):
                painter = QPainter(view)
                t = view.amount
                painter.fillRect(view.rect(), QColor(0, 0, 0, round(158*t)))
                if view.original is None or view.original.isNull():
                    painter.setPen(QColor("white"))
                    painter.drawText(view.rect(), Qt.AlignmentFlag.AlignCenter, view.text())
                else:
                    pix = view.original
                    w, h = pix.width(), pix.height()
                    small = min(origin.width()/w, max(1,origin.height()-54)/h)
                    big = min(view.width()*.8/w, view.height()*.9/h)*view.zoom
                    scale = small+(big-small)*t
                    dest = QRectF(0,0,w*scale,h*scale)
                    a = QPointF(origin.center()) - QPointF(0,17)
                    dest.moveCenter(a + (QPointF(view.rect().center()) + view.pan - a)*t)
                    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                    painter.drawPixmap(dest, pix, QRectF(pix.rect()))
                painter.end()

            def dismiss_image(view):
                if not view.closing:
                    view.closing = True
                    tween(view, "open", view.amount, 0., 210, view.frame, view.close)

            def wheelEvent(view, event):
                target = getattr(view, "goal", view.zoom)*1.15**(event.angleDelta().y()/120)
                view.goal = max(1., min(6., target))
                def scale(z):
                    view.zoom = z
                    if z <= 1.001:
                        view.pan = QPointF()
                    view.update()
                tween(view, "zoom", view.zoom, view.goal, 120, scale)
                event.accept()

            def mouseMoveEvent(view, event):
                if view.drag is not None and view.zoom > 1:
                    view.pan = view.drag[1] + event.position()-view.drag[0]
                    view.update()

            def mouseReleaseEvent(view, event):
                if view.drag and (event.position()-view.drag[0]).manhattanLength() < 5:
                    view.dismiss_image()
                view.drag = None

            def resizeEvent(view, event):
                super().resizeEvent(event)
                if hasattr(view, "dismiss"):
                    view.dismiss.move(max(0, view.width() - 52), 16)

            def eventFilter(view, obj, event):
                if obj is self and event.type() == QEvent.Type.Resize:
                    view.setGeometry(self.rect())
                    view.fit()
                return False

            def fit(view):
                view.update()

            def mousePressEvent(view, event):
                view.drag = (event.position(), view.pan)
                event.accept()

            def keyPressEvent(view, event):
                if event.key() == Qt.Key.Key_Escape:
                    view.dismiss_image()
                elif event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right) and not view.closing:
                    direction = 1 if event.key() == Qt.Key.Key_Right else -1
                    row = idx.row() + direction
                    while 0 <= row < self.proxy.rowCount():
                        other = self.proxy.index(row, column)
                        if column == 1 or other.data(ROLE_PAIR).top is not None:
                            view.close()
                            self.table.scrollTo(other)
                            self._open_match_image(other)
                            break
                        row += direction
                event.accept()

            def closeEvent(view, event):
                self.removeEventFilter(view)
                self.files.cancel("match_image")
                self._match_overlay = None
                self.table.setFocus()
                super().closeEvent(event)

        label = self._match_overlay = Preview("…", self)
        label.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        label.setObjectName("matchImageOverlay")
        label.setStyleSheet(
            "QLabel#matchImageOverlay { background: transparent; color: white; border: none; padding: 0; }"
        )
        from PyQt6.QtWidgets import QPushButton
        label.dismiss = QPushButton("×", label)
        label.dismiss.setAccessibleName(self.trx("关闭预览", "Close preview"))
        label.dismiss.setCursor(Qt.CursorShape.PointingHandCursor)
        label.dismiss.setFixedSize(36, 36)
        label.dismiss.setStyleSheet(
            "QPushButton { color: white; background: transparent; font-size: 26px;"
            " border: none; border-radius: 8px; padding: 0; }"
            "QPushButton:hover { background: rgba(255,255,255,38); }"
        )
        label.dismiss.clicked.connect(label.dismiss_image)
        label.dismiss.hide()
        label.original = idx.data(ROLE_PIXMAP)
        label.setGeometry(self.rect())
        label.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.installEventFilter(label)
        label.show()
        label.raise_()
        label.setFocus()
        tween(label, "open", 0., 1., 240, label.frame)
        size = int(max(self.width(), self.height()) * self.devicePixelRatioF())
        def ready(image):
            if self._match_overlay is not label:
                return
            if image is None:
                label.setText(self.trx("图片加载失败", "Image load failed"))
                return
            label.original = QPixmap.fromImage(image)
            label.fit()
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
            self._page_reports.pop(pid, None)
            self._page_diagnostics.pop(pid, None)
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
        self.pairs.pages = [page for page in self.pairs.pages if page.page_id not in removed]
        self.pairs.refresh()
        self.failed_rows = {i for i, page in enumerate(self.pairs.pages) if page.page_id in failed}
        self.editor_queue_model.refresh()
        self.pipeline_panel.clear_ab_result()
        self.refresh(min(selected[0], len(self.pairs.rows) - 1), checked=self._rows_for_checks(checked))
        self.sync_pipeline_panel()
        log("info", "session_pages_removed", count=len(removed), remaining=len(self.pairs.rows))
        self.say(self.trx(f"已移出 {len(removed)} 页，重启后可重新匹配",
                          f"Removed {len(removed)} pages until restart"))

    def _handle_bulk_action(self, action: str):
        if action == "selected" and not self.tasks.current:
            targets = tuple(self.pairs.rows[i] for i in self._selected_rows()
                            if self.pairs.rows[i].top and not self.pairs.rows[i].decision.excluded)
            if targets:
                self._cancel_threshold_request()
                self.export(True, targets=targets)
            return
        if self.tasks.current or action not in ("lock", "unlock", "unpair", "trash"):
            return
        selected = self._selected_rows()
        if not selected:
            return
        if action == "trash":
            return self._remove_from_match(selected)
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
            self._page_reports.pop(pid, None)
            self._page_diagnostics.pop(pid, None)
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.clear_ab_result()
        self.clear_preview()
        self.refresh(i)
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
        if not self._navigating and self.identity and (index < 0 or cur_pid != self.identity):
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

        self.remake_view.set_threshold_silent(cfg.matching.similar_threshold)
        self.controls.fields["matching", "matcher_id"].currentIndexChanged.connect(self._restart_scores)
        if self.pairs.rows:
            self._restart_scores()
        self.controls.importRequested.connect(self.import_file)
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

    def render_options_changed(self):
        self._clear_page_cache()
        if self.identity and not (self.canvas.doc and self.canvas.doc.dirty):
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
        self.tasks.cancel()
        self._show_progress()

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
        self._cancel_threshold_request()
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
        self._preview_remaking = False
        self._preview_target_name = ""
        self.ed_loading_spinner.hide()
        self._canvas_cfg = None
        if self.active_page and self.active_page.doc is self.canvas.doc and not self.canvas.doc.dirty:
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
        self._cancel_threshold_request()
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
        self.remake_view.reset_filter()
        self._reset_export_state()
        self._pipeline_seq += 1
        if self.tasks.current and self.tasks.current[0] in ("match", "preview", "preflight", "export", "dry_run", "ab_compare"):
            self.tasks.cancel()
        self._clear_page_cache()
        self.pairs = Pairs()
        self.saved_pages.clear()
        self.editor_queue_model.refresh()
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
        try:
            self.pairs.choose(i, action, target)
        except ValueError as exc:
            return self.say(exc)
        pid = self.pairs.rows[i].raw.page_id
        self._page_reports.pop(pid, None)
        self._page_diagnostics.pop(pid, None)
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.clear_ab_result()
        self.clear_preview()
        self.refresh(i)

    def values(self):
        paths = tuple(f.text().strip() for f in self.paths)
        cfg, ui = self.controls.values(paths)
        ui["strategy"] = read(self.strategy)
        ui.pop("active_preset_id", None)
        if self._active_preset_id:
            ui["active_preset_id"] = self._active_preset_id
        return cfg, ui, paths

    def submit(self, name, job, done, *, cfg_override=None, preview_read=None, preview_target=None):
        if self._missing_plugin and name in {"preview", "dry_run", "ab_compare", "preflight", "export", "save"}:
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

            if name in ("preview", "dry_run"):
                target = preview_target or self.preview_signature(self.pairs.rows[self.current()], cfg)
            options = {} if preview_read is None else {"preview_read": (self.files.pool, preview_read)}
            if not self.tasks.submit(name, cfg, run, done, **options):
                self.say(self.trx("请先完成或取消当前任务", "Finish or cancel the current task"))
                return
            if name in ("preview", "dry_run"):
                self._render_target = target
            self.tasks.current[1].add_done_callback(self.wakeup.post)
            self.timer.start(100)
            self._cancel_threshold_request()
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
        if task in ("preview", "batch_editor_open"):
            self.release_held_frame()
            self._batch_load_pending = False
        log("error", "desktop_error", task=task, reason=type(exc).__name__)
        if task == "save" or self.stack.currentIndex() == 2:
            self.controls.show_error(str(exc))
        if task in ("dry_run", "ab_compare", "preset") and hasattr(self, "pipeline_panel"):
            self.pipeline_panel.show_conflict(str(exc))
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
        self.stop.setEnabled(name != "rename" and not token.is_cancelled())
        if token.is_cancelled():
            self.status_bar.stopping()
        self.say(f"{state} · {device} · {elapsed:.1f} s · {details} · FIFO {len(self.queue)}")
        if name == "preview" and not token.is_cancelled():
            img = getattr(self, "_preview_target_name", "") or f"#{self.current() + 1}"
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
                    if status in ("completed", "needs_review", "reused"):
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
            self.editor_queue_model.mark_saved(pid)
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
        if name == "export":
            self._drain_page_done_events()
        self.tasks.current = None
        self.status_bar.set_running(False)
        self.remake_view.set_task_state()
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.set_busy(False)
        try:
            if future.cancelled() or (token.is_cancelled() and name not in ("export", "rename")):
                self.say(self.state_text("cancelled"))
                if name in ("export", "preflight"):
                    self.status_bar.result_banner(0, 0, elapsed, True)
                return
            result = future.result()
            self.info.setText(f"{name}  ·  {elapsed:.2f} s")
            done(result)
            if name == "export" and isinstance(result, tuple) and isinstance(result[0], dict) and self.result is result[0]:
                rows = result[0]["rows"]
                ok = sum(r["status"] in ("completed", "needs_review", "reused") for r in rows)
                bad = sum(r["status"] == "failed" for r in rows)
                conflicts = sum(r["status"] == "conflict" for r in rows)
                skipped = sum(r["status"] in ("unpaired", "excluded") for r in rows)
                pending = len(self.retry_batch[0]) if self.retry_batch else 0
                self.status_bar.result_banner(
                    ok, bad, elapsed, token.is_cancelled() or any(r["status"] == "cancelled" for r in rows),
                    conflicts, skipped, max(0, pending - bad - conflicts))

            self.status_bar.set_retry_count(len(self.retry_batch[0]) if self.retry_batch else 0)
        except Exception as exc:
            if name in ("preview", "dry_run") and not token.is_cancelled():
                self._record_failure(exc)
            if name == "rename" and "请手动恢复" in str(exc):
                self.invalidate()
            self.fail(exc, task=name)
        finally:
            self._completing = False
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
                if hasattr(self, "pipeline_panel"):
                    cur = self.tasks.current
                    self.pipeline_panel.set_busy(bool(cur), allow_config=bool(cur and cur[0] == "export"))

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
        # Keep atomic file writes independent of the rendering queue.
        snapshot = copy(self.prefs)

        def write():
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
        self._active_preset_id = desktop.get("active_preset_id")
        self.apply_theme(desktop.get("theme"), desktop.get("color"))
        self.sync_pipeline_panel()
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
        self._cancel_threshold_request()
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

        if self.tasks.current or self.queue or self.saves.pending:
            return self.say(self.trx("请等待当前任务完成", "Wait for pending tasks"))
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
        pins = self.pairs.pins
        removed = frozenset(self._removed_raw)
        folder = self.model.disk.path.parent

        def job(w, t, n, u, p):
            if not all(p[:2]):
                raise ValueError("请选择底图和顶图 / Choose both input folders")
            n("match")
            return w.match(*p[:2], u["strategy"], False, pins, t, excluded_raw=removed,
                           preview=lambda rows: self.pairingPreview.emit(t, rows), feature_folder=folder)

        done = partial(self._install_match, checked_ids=checked_ids) if checked_ids else self.matched
        self.submit("match", job, done)

    def matched(self, result):
        self._install_match(result, ())

    def _install_match(self, result, checked_ids):
        self.remake_view.reset_filter()
        self._reset_export_state()
        self._clear_page_cache()
        self.pairs.install(*result)
        source_cfg = self.tasks.work.runner.config if self.tasks.work else self._current_cfg_safe()
        self.pairs.score_matcher = source_cfg.matching.matcher_id
        self.saved_pages.clear()
        self.editor_queue_model.refresh()
        self._page_reports.clear()
        self._page_diagnostics.clear()
        self._last_page_outcome = None
        if hasattr(self, "pipeline_panel"):
            self.pipeline_panel.clear_ab_result()
        self.clear_preview()
        self.refresh(new_book=True, checked=self._rows_for_checks(checked_ids) if checked_ids else ())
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
        if self.tasks.current and self.tasks.current[0] not in _PREVIEW_TASKS:
            return
        same_dirty = bool(
            self.canvas.doc
            and self.canvas.doc.dirty
            and self.canvas.doc.raw.page_id == pair.raw.page_id
        )
        if same_dirty and not self.confirm_unsaved_edit_replacement(stage or "remake"):
            return
        started = monotonic()
        pid = pair.raw.page_id
        browsing = bool(browse and not stage and pair.top and not pair.decision.excluded)
        candidate = self.pages.get(pid) if browsing else None
        self.tasks.cancel()
        claimed = None
        if browsing and self._prefetch_target == pair and candidate is None:
            claimed = self.files.claim("prefetch")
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

        def render(w, token, notify, ui, paths):
            key = self.preview_signature(pair, w.runner.config)
            return self._render_preview(w, token, stage, pair, key)

        def accept(result):
            self._accept_preview(seq, pair, result)

        self._preview_target_name = pair.raw.path.name if pair.raw.path else pair.raw.display_name
        if not browsing:
            self._preview_remaking = True
            self.pages.discard(pid)
            self.submit("preview", render, accept)
        else:
            self._preview_remaking = False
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
                        self.editor_queue_model.mark_saved(pid)
                    self._page_route = route
                    accept((key, page, None, page.diagnostics))
                else:
                    if route in ("missing", "rejected"):
                        self.editor_queue_model.mark_unavailable(pair, failed=route == "rejected")
                    self.release_held_frame()
                    self.sync_editor_chrome()

            self.submit("preview", None, loaded, cfg_override=cfg, preview_read=read, preview_target=key)
        if not self.tasks.current:
            self.release_held_frame()
        elif not self.canvas.held:
            self.sync_editor_chrome()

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
                self.editor_queue_model.mark_saved(pid)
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
        self._preview_remaking = False
        self.ed_loading_spinner.hide()
        if page:
            self.pages.discard(self.identity)
            self.active_page = page
            self._attach_navigation_doc(page.doc)
            image = self.canvas.composite_image(), page.state, page.devices
            self._prefetch_neighbor(cfg, key[-1])
        self.display(image)
        if self._pipeline_visible():
            self.sync_pipeline_panel()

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
            return tuple(self.pairs.rows)
        if self.stack.currentIndex() == 1:
            return (self.pairs.rows[i],)
        selected = self._selected_rows()
        return tuple(self.pairs.rows[k] for k in selected) if selected else tuple(self.pairs.rows)

    def export(self, all_pages=False, *, targets=None):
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
            return self.save_as()
        doc.finish()
        key = (doc.id, doc.version, mrp_path)
        if key in self.saves.pending:
            return
        if key in self.saves.failed:
            self.saves.enqueue(key, self.saves.failed.pop(key))
        else:
            image_target = self._resolve_batch_image_target(doc, pid, out_root)
            output_cfg = (self._batch_cfg or self._current_cfg_safe()).output
            snapshot = _ReplaceSave(
                ref(doc),
                doc.freeze(),
                doc.raw,
                doc.top,
                doc.meta,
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
                or (policy in ("overwrite", "version") and j.status == "conflict")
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
                for job in current:
                    if job.status in ("conflict", "resume"):
                        job.done.clear()
                        job.status = "ready"
            def notify(stage, *args, **kwargs):
                if stage in ("render", "export") and args and 1 <= args[0] <= len(current):
                    job = current[args[0] - 1]
                    if job.status in ("ready", "resume"):
                        on_page_done(job, {"status": "render" if stage == "render" else "saving", "pair": job.pair})
                return n(stage, *args, **kwargs)
            result = self.flow.run(w, current, policy, t, notify, on_page_done=on_page_done)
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
                    doc = self.canvas.doc
                    if doc and getattr(job, "edited", None) is not None and doc.raw == job.pair.raw and doc.mask is job.edited.mask:
                        doc.confirm(job.edited.edit_version)
                        self._update_edit_state()
                    if self._row_results.get(pid, (None,))[0] != job.pair:
                        self._row_results[pid] = (job.pair, "done", "")
                        self._refresh_result(pid)
                    self.saved_pages.add(pid)
                    self.editor_queue_model.mark_saved(pid)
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
        self._settings_timer.start()
        self._restart_scores()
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
                self.clear_preview()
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
        if not self._finish_settings_write():
            event.ignore()
            return
        if self._settings_timer.isActive():
            self.save()
            if not self._finish_settings_write():
                event.ignore()
                return
        self._closing = True
        app = QApplication.instance()
        if app is not None and hasattr(self, "_mouse_shortcut_filter"):
            app.removeEventFilter(self._mouse_shortcut_filter)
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
