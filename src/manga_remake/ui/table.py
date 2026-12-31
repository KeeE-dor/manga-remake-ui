"""Virtual pair model, sort/filter proxy, and editor queue model."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PyQt6.QtCore import (
    QAbstractListModel,
    QAbstractTableModel,
    QModelIndex,
    QSortFilterProxyModel,
    pyqtSignal,
    Qt,
)
from PyQt6.QtGui import QImage, QPixmap

from .cache import Thumbnails
from .dispatch import Wakeup, scan_projects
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

SORT_MODES = ("page", "anomaly", "score", "locked")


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


def _page_label(page):
    if page.region.value == "full":
        return page.relative_path
    return f"{page.relative_path} · {page.display_name}"


def _table_display(owner, row, col, pair):
    d = pair.decision
    if col == 0:
        return f"{row + 1:02d}"
    if col == 1:
        return _page_label(pair.raw)
    if col == 2:
        if d.score is not None:
            return f"{d.score * 100:.1f}%"
        return owner.state_text("excluded" if d.excluded else d.status.value)
    if col == 3:
        return _page_label(pair.top) if pair.top else owner.trx("未匹配", "Unmatched")
    return ""


def _table_sort(row, col, pair):
    d = pair.decision
    if col == 1:
        return pair.raw.relative_path
    if col == 2:
        return d.score if d.score is not None else -1.0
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
        self.closed = False

    def close(self):
        self.closed = True
        self.requests = Requests()
        self.wakeup.close()
        self.pending.clear()
        self.pool.shutdown(wait=False, cancel_futures=True)

    def reset_pages(self, keep_cache=False):
        self.beginResetModel()
        self.requests = Requests()
        if not keep_cache:
            self.epoch += 1
            for future in self.pending.values():
                future.cancel()
            self.pending.clear()
            self.cache.clear()
            self.cache_bytes = 0
        self.endResetModel()

    def _pump(self):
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
            while len(self.cache) > 256 or self.cache_bytes > 64 << 20:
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
        if role == Role.DisplayRole and orientation == Qt.Orientation.Horizontal:
            headers = self.owner.trx(
                ("#", "底图", "相似度", "顶图", "操作"),
                ("#", "Base", "Score", "Translation", "Actions"),
            )
            return headers[section] if 0 <= section < len(headers) else None
        return None

    def data(self, index, role=Role.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self.owner.pairs.rows)):
            return None
        row, col = index.row(), index.column()
        pair = self.owner.pairs.rows[row]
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

    def cell_thumbnail(self, page, view, index):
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

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:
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
        extra = f"{state_key} {state_label} {'已锁定 locked' if d.locked else ''}"
        return regex.match(extra).hasMatch()

    def lessThan(self, left: QModelIndex, right: QModelIndex) -> bool:
        if self._sort_mode == "page" or left.column() != 0:
            lv, rv = left.data(ROLE_SORT), right.data(ROLE_SORT)
            if lv == rv:
                return left.row() < right.row()
            return lv < rv
        lp, rp = left.data(ROLE_PAIR), right.data(ROLE_PAIR)
        li, ri = left.data(ROLE_ROW_INDEX), right.data(ROLE_ROW_INDEX)
        if self._sort_mode == "anomaly":
            owner = getattr(self.sourceModel(), "owner", None)
            return (_anomaly_rank(lp, owner, li), li) < (_anomaly_rank(rp, owner, ri), ri)
        if self._sort_mode == "locked":
            return (0 if lp.decision.locked else 1, li) < (0 if rp.decision.locked else 1, ri)
        ls = lp.decision.score if lp.decision.score is not None else -1.0
        rs = rp.decision.score if rp.decision.score is not None else -1.0
        return (ls, li) < (rs, ri)


class Candidates(QAbstractListModel):
    """The drawer shares decoded thumbnails with the main table."""

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.items = []
        self.current_row = -1

    def select_page(self, i):
        self.beginResetModel()
        self.current_row = i
        rows = self.owner.pairs.rows
        self.items = self.owner.pairs.candidates(i) if 0 <= i < len(rows) else []
        self.endResetModel()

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
    """Virtual page queue model for the editor's right-hand 256px sidebar."""

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self._descending = False
        self._order = range(0)
        self._saved_ids: set = set()
        self.by_id = {}

    def _tr(self, cn: str, en: str) -> str:
        trx = getattr(self.owner, "trx", None)
        return trx(cn, en) if callable(trx) else cn

    def refresh(self) -> None:
        self.beginResetModel()
        pages = self.owner.pairs.pages
        self.by_id = {page.page_id: i for i, page in enumerate(pages)}
        self._set_order()
        self.endResetModel()
        self.reindex()

    def _set_order(self):
        order = range(len(self.owner.pairs.pages))
        self._order = order[::-1] if self._descending else order

    def _install_saved(self, saved):
        self._saved_ids = saved
        if self._order:
            self.dataChanged.emit(self.index(0), self.index(len(self._order) - 1), [ROLE_QUEUE_STATUS])

    def mark_saved(self, page_id) -> None:
        if page_id in self._saved_ids:
            return
        self._saved_ids.add(page_id)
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
        try:
            return self._order.index(src_idx)
        except ValueError:
            return -1

    def rowCount(self, parent=None):
        return len(self._order)

    def _queue_status(self, pair) -> tuple[str, str]:
        page_id = pair.raw.page_id
        saves = getattr(self.owner, "saves", None)
        if saves is not None and any(it.raw.page_id == page_id for it in saves.failed.values()):
            return (self._tr("保存失败", "Save failed"), "low")
        canvas = getattr(self.owner, "canvas", None)
        doc = getattr(canvas, "doc", None) if canvas is not None else None
        if doc is not None and doc.raw.page_id == page_id and doc.dirty:
            return (self._tr("未保存", "Unsaved"), "mid")
        identity = getattr(self.owner, "identity", None)
        if identity == page_id or (doc is not None and doc.raw.page_id == page_id):
            return (self._tr("当前", "Current"), "accent")
        if page_id in self._saved_ids or page_id in self.owner.saved_pages:
            return (self._tr("已保存", "Saved"), "high")
        if pair.decision.excluded:
            return (self._tr("已排除", "Excluded"), "low")
        return (self._tr("待重嵌", "Pending"), "neutral")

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
            return f"#{src_idx + 1} {pair.raw.display_name}"
        if role == Role.ToolTipRole:
            return pair.raw.relative_path
        return None
