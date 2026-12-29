"""Virtual pair model. Only visible pages request thumbnails."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

from PyQt6.QtCore import QAbstractListModel, QAbstractTableModel, Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap

from .cache import Thumbnails
from ..engines.match import load_rgb
from ..storage.files import log

Role = Qt.ItemDataRole


def qimage(rgb):
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()


def thumb(page, size):
    return qimage(load_rgb(page)).scaled(size, size, Qt.AspectRatioMode.KeepAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation)


class Table(QAbstractTableModel):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.disk = Thumbnails(owner.prefs.path.parent/"cache")
        self.epoch = 0
        self.size = 68
        self.cache = OrderedDict()
        self.pending = {}
        self.pool = ThreadPoolExecutor(2, "thumb")
        self.clock = QTimer(self)
        self.clock.timeout.connect(self.receive)
        self.clock.start(70)

    def reset_pages(self):
        self.beginResetModel()
        self.epoch += 1
        for future in self.pending.values():
            future.cancel()
        self.pending.clear()
        self.cache.clear()
        self.endResetModel()

    def receive(self):
        for key, task in list(self.pending.items()):
            if not task.done():
                continue
            del self.pending[key]
            if key[0] != self.epoch:
                continue
            try:
                self.cache[key] = QPixmap.fromImage(task.result())
            except Exception as exc:
                log("warning","thumbnail_failed",reason=type(exc).__name__)
                self.cache[key] = None
            if len(self.cache) > 256:
                self.cache.popitem(last=False)
            self.owner.table.viewport().update()
            self.owner.listing.viewport().update()

    def rowCount(self, parent=None):
        return len(self.owner.pairs.rows)

    def columnCount(self, parent=None):
        return 4

    def headerData(self, section, orientation, role):
        if role == Role.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.owner.trx(("底图","顶图","状态","相似度"), ("Base","Translation","Status","Score"))[section]

    def data(self, index, role=Role.DisplayRole):
        if not index.isValid():
            return None
        pair = self.owner.pairs.rows[index.row()]
        d, col = pair.decision, index.column()
        page = pair.raw if col == 0 else pair.top
        if role == Role.DecorationRole and col < 2 and page:
            return self.thumbnail(page)
        if role == Role.ToolTipRole:
            return d.reason or (page.relative_path if page else "")
        if role == Role.DisplayRole:
            if col < 2:
                if not page:
                    return "—"
                return page.relative_path + ("" if page.region.value=="full" else " · "+page.display_name)
            if col == 2:
                state = "excluded" if d.excluded else d.status.value
                return ("◆ " if d.locked else "") + self.owner.state_text(state)
            return "—" if d.score is None else f"{d.score:.3f}"

    def thumbnail(self, page):
        key = (self.epoch,page.page_id,page.content_fingerprint,self.size)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if key not in self.pending:
            if len(self.pending) >= 30:
                self.pending.pop(next(iter(self.pending))).cancel()
            self.pending[key] = self.pool.submit(self.disk.lookup,page,self.size,thumb)


class Candidates(QAbstractListModel):
    """The drawer shares decoded thumbnails with the main table."""
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.items = []

    def select_page(self, i):
        self.beginResetModel()
        self.items = self.owner.pairs.candidates(i) if i>=0 else []
        self.endResetModel()

    def rowCount(self, parent=None):
        return len(self.items)

    def data(self,index,role=Role.DisplayRole):
        if not index.isValid():
            return None
        page,score = self.items[index.row()]
        if role == Role.DisplayRole:
            rating = "" if score is None else f"{score:.3f}   "
            return rating+page.relative_path+" · "+page.display_name
        if role == Role.DecorationRole:
            return self.owner.model.thumbnail(page)
        if role == Role.UserRole:
            return page.page_id
