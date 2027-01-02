"""Virtual pair model, sort/filter proxy, and editor queue model."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PyQt6.QtCore import (
    QAbstractListModel,
    QAbstractTableModel,
    QModelIndex,
    QSortFilterProxyModel,
    QTimer,
    pyqtSignal,
    Qt,
)
from PyQt6.QtGui import QImage, QPixmap

from .cache import Thumbnails
from .dispatch import Wakeup, scan_projects
from .pair_scores import PairScores
from .thumbnails import Requests, thumbnail_rgb
from ..storage.files import log

Role = Qt.ItemDataRole

ROLE_PAIR = Role.UserRole + 1
ROLE_PIXMAP = Role.UserRole + 2
ROLE_SORT = Role.UserRole + 3
ROLE_ROW_INDEX = Role.UserRole + 4

ROLE_CAND_SCORE = Role.UserRole + 10
ROLE_CAND_USAGE = Role.UserRole + 11
ROLE_CAND_OCCUPANTS = Role.UserRole + 12
ROLE_CAND_PIXMAP = Role.UserRole + 13

ROLE_QUEUE_STATUS = Role.UserRole + 20

SORT_MODES = ("page", "anomaly", "score", "locked", "unmatched")


def qimage(rgb):
    return QImage(
        rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888
    ).copy()


def thumb(page, size):
    rgb = thumbnail_rgb(page, size)
    source = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888)
    scaled = source.scaled(
        size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
    )
    # Qt may return a shared image when no scaling was needed.
    return scaled.copy() if scaled.size() == source.size() else scaled


def _table_display(owner, row, col, pair):
    if col == 0:
        return f"{row + 1:02d}"
    if col == 1:
        return pair.raw.relative_path
    if col == 3:
        if pair.decision.excluded:
            return owner.trx("已排除", "Excluded")
        return pair.top.relative_path if pair.top else owner.trx("未匹配", "Unmatched")
    return ""


def _table_sort(row, col, pair):
    if col == 1:
        return pair.raw.relative_path
    if col == 3:
        return pair.top.relative_path if pair.top else ""
    return row


def _anomaly_rank(pair, owner, row_idx):
    d = pair.decision
    if d.excluded:
        return 1
    failed = getattr(owner, "failed_rows", None) or ()
    if row_idx in failed or pair.top is None or d.status.value in ("needs_review", "unmatched", "rejected"):
        return 0
    return 2


class Table(QAbstractTableModel):
    thumbnailReady = pyqtSignal(object)
    workers = 2

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.disk = Thumbnails(owner.prefs.path.parent / "cache")
        self.epoch = 0
        self.size = 280
        self.cache = OrderedDict()
        self.pending = {}
        self.requests = Requests()
        self.cache_bytes = 0
        self.pool = ThreadPoolExecutor(self.workers, "thumb")
        self.wakeup = Wakeup(self.receive)
        self.pair_scores = PairScores(
            self._scores_changed,
            self.disk.path.parent,
            remote_provider=owner.tasks.score_workspace,
            is_busy=owner.tasks.is_busy,
        )
        self._scroll_timers = {}
        self._score_range = None
        self._score_flush = QTimer(self)
        self._score_flush.setSingleShot(True)
        self._score_flush.setInterval(80)
        self._score_flush.timeout.connect(self._flush_scores)
        self.closed = False
        self.suspended = False

    def close(self):
        if self.closed:
            return
        self.closed = True
        for timer in self._scroll_timers.values():
            timer.stop()
        self._score_flush.stop()
        self.pair_scores.close()
        self.requests = Requests()
        self.wakeup.close()
        self.pending.clear()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.disk.close()

    def _scores_changed(self, first, last):
        if self.owner.pairs.simple_strategy:
            self.owner._update_simple_threshold()
        if self._score_range is not None:
            lo, hi = self._score_range
            first, last = min(lo, first), max(hi, last)
        self._score_range = first, last
        # Only coalesce repaints. Further slider events must not extend the deadline.
        if any(timer.isActive() for timer in self._scroll_timers.values()):
            if not self._score_flush.isActive():
                self._score_flush.start()
        else:
            self._flush_scores()

    def _flush_scores(self):
        self._score_flush.stop()
        if self._score_range is None:
            return
        first, last = self._score_range
        self._score_range = None
        if not self.closed and last < self.rowCount():
            # The score preset compares column 0 using its sibling in column 2.
            column = 0 if self.owner.proxy.sort_mode() == "score" else 2
            self.dataChanged.emit(self.index(first, column), self.index(last, 2),
                                  [Role.DisplayRole, ROLE_SORT, Role.ToolTipRole])

    def reset_pages(self, keep_cache=False, *, thumbnails_only=False):
        self._score_flush.stop()
        self._score_range = None
        self.beginResetModel()
        if not self.suspended and not thumbnails_only:
            self.pair_scores.reset(self.owner.pairs, self.owner._current_cfg_safe(),
                                   self.owner.tasks.models, not keep_cache)
            pairs = self.owner.pairs
            if pairs.simple_strategy:
                pairs.rows = pairs.simple_rows(self.pair_scores.scores, self.owner.remake_view.threshold_stepper.value())
        self.requests = Requests()
        if not keep_cache:
            self.epoch += 1
            for future in self.pending.values():
                future.cancel()
            self.pending.clear()
            self.cache.clear()
            self.cache_bytes = 0
        self.endResetModel()

    def suspend_readers(self):
        self.suspended = True
        old = self.pool
        self.pool = ThreadPoolExecutor(self.workers, "thumb")
        self.pending.clear()
        self.requests = Requests()
        old.shutdown(wait=False, cancel_futures=True)
        return old, self.pair_scores.clear()

    def resume_readers(self):
        self.suspended = False
        self.requests = Requests()
        self.owner._restart_scores()
        for view in (self.owner.table, self.owner.listing, self.owner.editor_queue_view):
            view.viewport().update()

    def _pump(self):
        if self.suspended:
            return
        while not self.closed and len(self.pending) < self.workers:
            request = self.requests.take()
            if request is None:
                break
            key, page = request
            future = self.pool.submit(self.disk.lookup, page, self.size, thumb)
            self.pending[key] = future
            future.add_done_callback(self.wakeup.post)

    def receive(self):
        for key, task in list(self.pending.items()):
            if not task.done():
                continue
            del self.pending[key]
            if key[0] != self.epoch:
                continue
            try:
                pixmap = QPixmap.fromImage(task.result())
                self.cache[key] = pixmap
                self.cache_bytes += pixmap.width() * pixmap.height() * 4
            except Exception as exc:
                log("warning", "thumbnail_failed", reason=type(exc).__name__)
                self.cache[key] = None
            while self.cache_bytes > 64 << 20:
                _, old = self.cache.popitem(last=False)
                if old is not None:
                    self.cache_bytes -= old.width() * old.height() * 4
            self.requests.complete(key)
            self.thumbnailReady.emit(key[1])
        self._pump()

    def rowCount(self, parent=None):
        return len(self.owner.pairs.rows)

    def columnCount(self, parent=None):
        return 5

    def headerData(self, section, orientation, role):
        if section == 4 and orientation == Qt.Orientation.Horizontal and role == Role.DisplayRole:
            return ""
        if role == Role.DisplayRole and orientation == Qt.Orientation.Horizontal:
            headers = self.owner.trx(
                ("#", "底图", "匹配度", "顶图", "操作"),
                ("#", "Base", "Score", "Translation", "Actions"),
            )
            return headers[section] if 0 <= section < len(headers) else None
        return None

    def data(self, index, role=Role.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self.owner.pairs.rows)):
            return None
        row, col = index.row(), index.column()
        pair = self.owner.pairs.rows[row]
        if col == 2:
            score = self.pair_scores.scores.get(row)
            if role == ROLE_SORT:
                return score if score is not None else -1.0
            if role == Role.DisplayRole:
                return f"{score:.0%}" if score is not None else "—"
            if role == Role.ToolTipRole and row in self.pair_scores.failed:
                return self.owner.trx("匹配度计算失败，请查看日志", "Scoring failed. Check the log.")
        if role == ROLE_PAIR:
            return pair
        if role == ROLE_ROW_INDEX:
            return row
        if role == ROLE_PIXMAP:
            page = pair.raw if col == 1 else (pair.top if col == 3 else None)
            return self.cell_thumbnail(page, self.owner.table, index) if page else None
        if role == ROLE_SORT:
            return _table_sort(row, col, pair)
        if role == Role.DecorationRole:
            return None
        if role == Role.ToolTipRole:
            page = pair.top if col == 3 else pair.raw
            return pair.decision.reason or (page.relative_path if page else "")
        if role == Role.DisplayRole:
            return _table_display(self.owner, row, col, pair)
        return None

    def thumbnail(self, page):
        key = (self.epoch, page.page_id, page.content_fingerprint, self.size)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if not self.closed and key not in self.pending:
            self.requests.offer(key, page)
            self._pump()
        return None

    def watch_scroll(self, view):
        """Defer cache misses until a drag pauses or the slider is released."""
        timer = QTimer(view)
        timer.setSingleShot(True)
        timer.setInterval(75)
        self._scroll_timers[view] = timer

        def settle():
            timer.stop()
            view.viewport().update()

        timer.timeout.connect(settle)
        for bar in (view.verticalScrollBar(), view.horizontalScrollBar()):
            bar.sliderMoved.connect(lambda _pos: timer.start())
            bar.sliderReleased.connect(settle)

    def cell_thumbnail(self, page, view, index):
        timer = self._scroll_timers.get(view)
        if timer is not None and timer.isActive():
            return self.cache.get((self.epoch, page.page_id, page.content_fingerprint, self.size))
        pixmap = self.thumbnail(page)
        if pixmap is None:
            key = (self.epoch, page.page_id, page.content_fingerprint, self.size)
            if key in self.pending or key in self.requests.waiting:
                self.requests.watch(key, view, index)
        return pixmap


class MatchSortProxy(QSortFilterProxyModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._sort_mode = "page"
        self._sort_desc = False
        self._internal_sort = False
        self.setFilterKeyColumn(-1)
        self.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.setSortRole(ROLE_SORT)

    def sort_mode(self) -> str:
        return self._sort_mode

    def set_sort_mode(self, mode: str, descending: bool = False) -> None:
        if mode not in SORT_MODES:
            raise ValueError(f"Unsupported sort mode: {mode!r}")
        self._internal_sort = True
        try:
            self._sort_mode = mode
            self._sort_desc = bool(descending)
            order = Qt.SortOrder.DescendingOrder if self._sort_desc else Qt.SortOrder.AscendingOrder
            if self.sortColumn() == 0 and self.sortOrder() == order:
                self.invalidate()
            else:
                super().sort(0, order)
        finally:
            self._internal_sort = False

    def sort(self, column: int, order: Qt.SortOrder = Qt.SortOrder.AscendingOrder) -> None:
        if not self._internal_sort:
            self._sort_mode = "page"
            self._sort_desc = order == Qt.SortOrder.DescendingOrder
        super().sort(column, order)

    def filter_counts(self, mode, selected=()):
        self.count_mode = mode
        self.count_pages = frozenset(selected)
        self.invalidateFilter()

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:
        mode = getattr(self, "count_mode", None)
        if mode:
            pair = self.sourceModel().index(source_row, 0, source_parent).data(ROLE_PAIR)
            if pair is None:
                return False
            if mode in ("selected", "needs_review", "conflict"):
                if pair.raw.page_id not in self.count_pages:
                    return False
            elif pair.decision.excluded or (pair.top is not None) != (mode == "matched"):
                return False
        regex = self.filterRegularExpression()
        if not regex.pattern():
            return True
        if super().filterAcceptsRow(source_row, source_parent):
            return True
        model = self.sourceModel()
        if model is None:
            return False
        pair = model.index(source_row, 0, source_parent).data(ROLE_PAIR)
        if pair is None:
            return False
        d = pair.decision
        state_key = "excluded" if d.excluded else d.status.value
        owner = getattr(model, "owner", None)
        state_label = owner.state_text(state_key) if owner is not None else state_key
        extra = f"{state_key} {state_label} {'已锁定 locked' if pair.explicit_lock else ''}"
        return regex.match(extra).hasMatch()

    def lessThan(self, left: QModelIndex, right: QModelIndex) -> bool:
        if self._sort_mode == "page" or left.column() != 0:
            lv, rv = left.data(ROLE_SORT), right.data(ROLE_SORT)
            if lv == rv:
                return left.row() < right.row()
            return lv < rv
        lp, rp = left.data(ROLE_PAIR), right.data(ROLE_PAIR)
        li, ri = left.data(ROLE_ROW_INDEX), right.data(ROLE_ROW_INDEX)
        if self._sort_mode == "unmatched":
            if (lp.top is None) != (rp.top is None):
                return (lp.top is None) != self._sort_desc
            return li < ri
        if self._sort_mode == "anomaly":
            owner = getattr(self.sourceModel(), "owner", None)
            return (_anomaly_rank(lp, owner, li), li) < (_anomaly_rank(rp, owner, ri), ri)
        if self._sort_mode == "locked":
            return (0 if lp.explicit_lock else 1, li) < (0 if rp.explicit_lock else 1, ri)
        ls = left.siblingAtColumn(2).data(ROLE_SORT)
        rs = right.siblingAtColumn(2).data(ROLE_SORT)
        return (ls, li) < (rs, ri)


class Candidates(QAbstractListModel):
    """The drawer shares decoded thumbnails with the main table."""

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.items = []
        self.current_row = -1

    def select_page(self, i):
        self.cancel_scores()
        self.beginResetModel()
        self.current_row = i
        rows = self.owner.pairs.rows
        self.items = self.owner.pairs.candidates(i) if 0 <= i < len(rows) else []
        if self.items and self.owner.candidate.visibility_btn.isChecked():
            occupied = {pair.top.page_id for pair in rows if pair.top is not None}
            if rows[i].top is not None:
                occupied.discard(rows[i].top.page_id)
            self.items = [(page, score) for page, score in self.items if page.page_id not in occupied]
        self._original_pages = [page for page, _ in self.items]
        scores = self.owner.model.pair_scores
        pairs = self.owner.pairs
        cached = scores.use_known and pairs.matrix is not None
        if cached:
            from math import isfinite
            self.items = [(page, value if isfinite(value := pairs.matrix_score(i, page)) else None)
                          for page, _ in self.items]
        elif self.items:
            scores.score_candidates(rows[i].raw, self.items, self._set_score)
        self.items.sort(key=self._score_order)
        self.pending_scores = set() if cached else {page.page_id for page, value in self.items if value is None}
        self._positions = {page.page_id: n for n, (page, _) in enumerate(self.items)}
        self.endResetModel()

    def cancel_scores(self):
        if hasattr(self, "_sort_timer"):
            self._sort_timer.stop()
        self.owner.model.pair_scores.cancel_candidates()

    @staticmethod
    def _score_order(item):
        return (item[1] is None, -(item[1] or 0))

    def _sort_scores(self):
        ordered = sorted(self.items, key=self._score_order)
        if all(a is b for a, b in zip(self.items, ordered)):
            return
        self.layoutAboutToBeChanged.emit()
        indices = self.persistentIndexList()
        ids = [self.items[idx.row()][0].page_id for idx in indices]
        self.items = ordered
        self._positions = {page.page_id: n for n, (page, _) in enumerate(ordered)}
        self.changePersistentIndexList(indices, [self.index(self._positions[pid], 0) for pid in ids])
        self.layoutChanged.emit()

    def _set_score(self, row, score):
        from PyQt6.QtCore import QTimer
        row = self._positions[self._original_pages[row].page_id]
        self.pending_scores.discard(self.items[row][0].page_id)
        if not hasattr(self, "_sort_timer"):
            self._sort_timer = QTimer(self)
            self._sort_timer.setSingleShot(True)
            self._sort_timer.timeout.connect(self._sort_scores)
        if not self._sort_timer.isActive():
            self._sort_timer.start(150)
        self.items[row] = (self.items[row][0], score)
        idx = self.index(row, 0)
        self.dataChanged.emit(idx, idx, [ROLE_CAND_SCORE, Role.DisplayRole])

    def rowCount(self, parent=None):
        return len(self.items)

    def _usage(self, page_id, occupants):
        rows = self.owner.pairs.rows
        if 0 <= self.current_row < len(rows):
            cur = rows[self.current_row].top
            if cur is not None and cur.page_id == page_id:
                return "current"
        return "occupied" if occupants else "available"

    def data(self, index, role=Role.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self.items)):
            return None
        page, score = self.items[index.row()]
        if role == Role.DisplayRole:
            rating = "" if score is None else f"{score:.3f}   "
            return rating + page.relative_path + " · " + page.display_name
        if role in (Role.DecorationRole, ROLE_CAND_PIXMAP):
            return self.owner.model.cell_thumbnail(page, self.owner.listing, index)
        if role == Role.UserRole:
            return page.page_id
        if role == ROLE_CAND_SCORE:
            return score
        if role == ROLE_CAND_OCCUPANTS:
            return self.owner.pairs.occupants(page.page_id, exclude_row=self.current_row)
        if role == ROLE_CAND_USAGE:
            occupants = self.owner.pairs.occupants(page.page_id, exclude_row=self.current_row)
            return self._usage(page.page_id, occupants)
        return None


class EditorQueueModel(QAbstractListModel):
    """Source-indexed editor queue. Filtering never changes the book."""

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self._descending = False
        self._order = range(0)
        self._row_by_source: dict[int, int] = {}
        self._saved_ids: set = set()
        self._load_failures = {}
        self._review_reasons: dict = {}
        self.filter_mode = None
        self._filter_timer = QTimer(self)
        self._filter_timer.setSingleShot(True)
        self._filter_timer.timeout.connect(self._refilter)
        self.by_id = {}

    def _tr(self, cn: str, en: str) -> str:
        trx = getattr(self.owner, "trx", None)
        return trx(cn, en) if callable(trx) else cn

    def refresh(self) -> None:
        self.beginResetModel()
        pages = self.owner.pairs.pages
        self.filter_mode = None
        self.by_id = {page.page_id: i for i, page in enumerate(pages)}
        self._set_order()
        self.endResetModel()
        self.reindex()

    def _ordered_rows(self):
        order = range(len(self.owner.pairs.pages))
        if self._descending:
            order = order[::-1]
        if not self.filter_mode:
            return order
        return tuple(i for i in order if self._kind(self.owner.pairs.rows[i]) == self.filter_mode)

    def _sync_order(self, order) -> None:
        self._order = order
        self._row_by_source = {src_idx: list_row for list_row, src_idx in enumerate(order)}

    def _set_order(self):
        self._sync_order(self._ordered_rows())

    def set_filter(self, mode):
        self.filter_mode = mode
        self._refilter(force=True)

    def invalidate_status(self):
        if self.filter_mode and not self._filter_timer.isActive():
            self._filter_timer.start(60)

    def _refilter(self, force=False):
        order = self._ordered_rows()
        if force or order != self._order:
            self.beginResetModel()
            self._sync_order(order)
            self.endResetModel()
            self.owner._sync_ed_queue(self.owner.canvas.doc)

    def _install_saved(self, saved):
        self._saved_ids = saved
        self.invalidate_status()
        if self._order:
            self.dataChanged.emit(self.index(0), self.index(len(self._order) - 1), [ROLE_QUEUE_STATUS])

    def load_failed(self, pair):
        return self._load_failures.get(pair.raw.page_id) == pair

    def mark_unavailable(self, pair, *, failed):
        page_id = pair.raw.page_id
        self._review_reasons.pop(page_id, None)
        if failed:
            self._load_failures[page_id] = pair
        else:
            self._load_failures.pop(page_id, None)
            self._saved_ids.discard(page_id)
            self.owner.saved_pages.discard(page_id)
        self._notify_status(page_id)

    def set_review(self, page_id, reason: str | None) -> None:
        if reason:
            if self._review_reasons.get(page_id) == reason:
                return
            self._review_reasons[page_id] = reason
        elif self._review_reasons.pop(page_id, None) is None:
            return
        self._notify_status(page_id)

    def mark_loaded(self, page_id) -> None:
        """Reading a valid project does not resolve an outstanding review."""
        self.mark_saved(page_id, review_reason=self._review_reasons.get(page_id))

    def mark_saved(self, page_id, *, review_reason: str | None = None) -> None:
        previous = self._load_failures.pop(page_id, None)
        prev_review = self._review_reasons.get(page_id)
        if review_reason:
            self._review_reasons[page_id] = review_reason
        else:
            self._review_reasons.pop(page_id, None)
        if (
            page_id in self._saved_ids
            and previous is None
            and self._review_reasons.get(page_id) == prev_review
        ):
            return
        self._saved_ids.add(page_id)
        self._notify_status(page_id)

    def _notify_status(self, page_id):
        self.invalidate_status()
        src_idx = self.by_id.get(page_id)
        if src_idx is None:
            return
        list_row = self.row_for_source(src_idx)
        if list_row >= 0:
            idx = self.index(list_row)
            self.dataChanged.emit(idx, idx, [ROLE_QUEUE_STATUS])

    def reindex(self):
        files = self.owner.files
        files.cancel("project_index")
        self._load_failures.clear()
        self._review_reasons.clear()
        self._install_saved(set())
        output = self.owner.paths[2].text().strip()
        pages = tuple(self.owner.pairs.pages)
        if output and pages:
            root = Path(output)
            files.submit("project_index", lambda stop: scan_projects(root, pages, stop), self._install_saved)

    def set_descending(self, desc: bool) -> None:
        self.beginResetModel()
        self._descending = bool(desc)
        self._set_order()
        self.endResetModel()

    def source_row(self, list_idx: int) -> int:
        if 0 <= list_idx < len(self._order):
            return self._order[list_idx]
        return -1

    def row_for_source(self, src_idx: int) -> int:
        return self._row_by_source.get(src_idx, -1)

    def rowCount(self, parent=None):
        return len(self._order)

    def _kind(self, pair):
        pid = pair.raw.page_id
        owner = self.owner
        saves = getattr(owner, "saves", None)
        if saves and any(item.raw.page_id == pid for item in saves.failed.values()):
            return "failed"
        doc = getattr(getattr(owner, "canvas", None), "doc", None)
        if doc and doc.raw.page_id == pid and doc.dirty:
            return "dirty"
        result = getattr(owner, "_row_results", {}).get(pid)
        if result and result[0] == pair and result[1] == "failed":
            return "failed"
        if pair.decision.excluded:
            return "excluded"
        if self.load_failed(pair):
            return "failed"
        if pid in self._review_reasons:
            return "review"
        if pid in self._saved_ids or pid in owner.saved_pages:
            return "saved"
        return "pending"

    def _queue_status(self, pair):
        pid = pair.raw.page_id
        kind = self._kind(pair)
        if kind == "failed":
            return self._tr("失败", "Failed"), "low"
        if kind == "dirty":
            return self._tr("未保存", "Unsaved"), "mid"
        entry = self.owner._row_results.get(pid)
        active = entry and entry[0] == pair and entry[1] in ("running", "saving", "retrying")
        remake_pos = (
            self.owner._remake_queue_position(pid)
            if hasattr(self.owner, "_remake_queue_position")
            else -1
        )
        if remake_pos == 0:
            return self._tr("重嵌中", "Remaking"), "loading"
        if remake_pos > 0:
            return self._tr("排队重嵌", "Queued"), "loading"
        if self.owner.identity == pid and self.owner.canvas.doc is None and (
            self.owner._batch_load_pending
            or (self.owner.tasks.current and self.owner.tasks.current[0] == "preview"
                and not self.owner.tasks.current[2].is_cancelled()
                and not getattr(self.owner, "_preview_remaking", False))
        ):
            return self._tr("加载中", "Loading"), "loading"
        if active:
            if self.owner.flow.paused.is_set():
                return self._tr("暂停", "Paused"), "mid"
            return self._tr("处理中", "Processing"), "loading"
        if kind == "review":
            return self._tr("需复核", "Needs review"), "review"
        if kind == "saved":
            return self._tr("已保存", "Saved"), "high"
        if kind == "excluded":
            return self._tr("已排除", "Excluded"), "neutral"
        return self._tr("待重嵌", "Pending"), "pending"

    def data(self, index, role=Role.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self._order)):
            return None
        src_idx = self._order[index.row()]
        rows = self.owner.pairs.rows
        if not (0 <= src_idx < len(rows)):
            return None
        pair = rows[src_idx]
        if role == ROLE_PAIR:
            return pair
        if role == ROLE_ROW_INDEX:
            return src_idx
        if role == ROLE_PIXMAP:
            model = getattr(self.owner, "model", None)
            return model.cell_thumbnail(pair.raw, self.owner.editor_queue_view, index) if model is not None else None
        if role == ROLE_QUEUE_STATUS:
            return self._queue_status(pair)
        if role == Role.DisplayRole:
            return pair.raw.display_name
        if role == Role.ToolTipRole:
            entry = self.owner._row_results.get(pair.raw.page_id)
            if entry and entry[0] == pair and entry[1] == "failed":
                return str(entry[2])
            for item in self.owner.saves.failed.values():
                if item.raw.page_id == pair.raw.page_id:
                    return self._tr("保存失败，可在更多菜单重试", "Save failed. Retry from More.")
            reason = self._review_reasons.get(pair.raw.page_id)
            if reason:
                return f"{pair.raw.relative_path} · {reason}"
            return f"{pair.raw.relative_path} · {self._queue_status(pair)[0]}"
        return None
