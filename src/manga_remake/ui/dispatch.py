"""Completion bridges. Submit and consume on the GUI thread only."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

from PyQt6.QtCore import QObject, Qt, pyqtSignal, pyqtSlot

from ..storage.files import log


class Wakeup(QObject):
    """A burst of completed futures posts at most one outstanding Qt event."""
    _posted = pyqtSignal()
    ready = pyqtSignal()

    def __init__(self, receive):
        # A running future can outlive the widget. Keep this bridge unparented.
        super().__init__()
        self._lock = Lock()
        self._closed = self._pending = False
        self._posted.connect(self._deliver, Qt.ConnectionType.QueuedConnection)
        self.ready.connect(receive)

    def post(self, _future=None):
        with self._lock:
            if self._pending or self._closed:
                return
            self._pending = True
            self._posted.emit()

    @pyqtSlot()
    def _deliver(self):
        with self._lock:
            self._pending = False
            if self._closed:
                return
        self.ready.emit()

    def close(self):
        with self._lock:
            self._closed = True


class FileJobs(QObject):
    """Replaceable metadata reads only. Writes and inference have separate queues."""

    def __init__(self, owner):
        super().__init__(owner)
        self.pool = ThreadPoolExecutor(2, "ui-files")
        self.pending = {}
        self.wakeup = Wakeup(self.receive)
        self.failed = owner.fail

    def cancel(self, key):
        previous = self.pending.pop(key, None)
        if previous:
            future, stop, _ = previous
            stop.set()
            future.cancel()

    def submit(self, key, read, done):
        self.cancel(key)
        stop = Event()
        future = self.pool.submit(read, stop)
        self.pending[key] = future, stop, done
        future.add_done_callback(self.wakeup.post)

    @pyqtSlot()
    def receive(self):
        for key, (future, stop, done) in list(self.pending.items()):
            if stop.is_set() or not future.done():
                continue
            del self.pending[key]
            try:
                done(future.result())
            except Exception as exc:
                self.failed(exc, task=key)

    def close(self):
        self.wakeup.close()
        for key in list(self.pending):
            self.cancel(key)
        self.pool.shutdown(wait=False, cancel_futures=True)


def scan_projects(root, pages, stop):
    """Probe only the selected book's project paths, including legacy projects."""
    from ..storage.files import project_path

    ids = set()
    if (root / "remake" / "remake_projects").is_dir() or (root / "remake_projects").is_dir():
        for page in pages:
            if stop.is_set():
                log("info", "project_index_cancelled", pages=len(pages))
                return set()
            if project_path(root, page).is_file():
                ids.add(page.page_id)
    log("info", "project_index_ready", pages=len(pages), saved=len(ids))
    return ids
