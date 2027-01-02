"""Bounded thumbnail cache. Never traverse or remove user directories."""
from hashlib import sha256
import sqlite3
from threading import Lock
from time import time_ns

from PyQt6.QtCore import QBuffer, QIODevice
from PyQt6.QtGui import QImage

from ..storage.files import log


class Thumbnails:
    def __init__(self, folder, limit=64<<20):
        self.path = folder/"thumbs-v1.sqlite"
        self.limit = limit
        self.lock = Lock()
        self.generation = 0
        self._db: sqlite3.Connection | None = None
        self._total_bytes: int | None = None
        self._pending_touches: dict[str, int] = {}

    def _conn(self) -> sqlite3.Connection:
        if self._db is not None:
            return self._db
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise ValueError("Unsafe cache location")
        db = sqlite3.connect(self.path, check_same_thread=False)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("CREATE TABLE IF NOT EXISTS thumbnails(k TEXT PRIMARY KEY, t INTEGER, png BLOB)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_thumbnails_t ON thumbnails(t)")
            self._total_bytes = db.execute("SELECT COALESCE(SUM(length(png)), 0) FROM thumbnails").fetchone()[0]
        except Exception:
            db.close()
            raise
        self._db = db
        return db

    def open(self):
        with self.lock:
            return self._conn()

    def _flush_touches(self, db: sqlite3.Connection) -> None:
        if not self._pending_touches:
            return
        db.executemany("UPDATE thumbnails SET t=? WHERE k=?", [(t, k) for k, t in self._pending_touches.items()])
        self._pending_touches.clear()

    def lookup(self, page, size, decode):
        key = sha256(repr((page.page_id, page.content_fingerprint, size)).encode()).hexdigest()
        try:
            with self.lock:
                db = self._conn()
                generation = self.generation
                hit = db.execute("SELECT png FROM thumbnails WHERE k=?", (key,)).fetchone()
                if hit:
                    self._pending_touches[key] = time_ns()
                    if len(self._pending_touches) >= 64:
                        with db:
                            self._flush_touches(db)
        except (sqlite3.Error, OSError) as exc:
            log("warning", "thumbnail_cache_unavailable", reason=type(exc).__name__)
            return decode(page, size)
        if hit:
            image = QImage.fromData(hit[0], "PNG")
            if not image.isNull():
                return image
        image = decode(page, size)
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        if image.save(buf, "PNG"):
            self._store(key, bytes(buf.data()), generation)
        return image

    def _store(self, key, data, generation):
        try:
            with self.lock:
                if generation != self.generation:
                    return
                db = self._conn()
                with db:
                    self._flush_touches(db)
                    prev = db.execute("SELECT length(png) FROM thumbnails WHERE k=?", (key,)).fetchone()
                    old_len = prev[0] if prev is not None and prev[0] is not None else 0
                    db.execute("REPLACE INTO thumbnails VALUES (?,?,?)", (key, time_ns(), data))
                    total = (self._total_bytes or 0) + len(data) - old_len
                    while total > self.limit:
                        victims = db.execute(
                            "SELECT k, length(png) FROM thumbnails ORDER BY t LIMIT 32"
                        ).fetchall()
                        if not victims:
                            total = 0
                            break
                        db.executemany("DELETE FROM thumbnails WHERE k=?", [(k,) for k, _ in victims])
                        total -= sum(sz or 0 for _, sz in victims)
                self._total_bytes = total
        except (sqlite3.Error, OSError) as exc:
            log("warning", "thumbnail_cache_write_failed", reason=type(exc).__name__)

    def clear(self):
        with self.lock:
            self.generation += 1
            self._pending_touches.clear()
            db = self._conn()
            with db:
                db.execute("DELETE FROM thumbnails")
            db.execute("VACUUM")
            self._total_bytes = 0
        log("info", "thumbnail_cache_cleared")

    def close(self):
        with self.lock:
            db, self._db = self._db, None
            self._total_bytes = None
            if db is None:
                self._pending_touches.clear()
                return
            try:
                if self._pending_touches:
                    with db:
                        self._flush_touches(db)
            except (sqlite3.Error, OSError) as exc:
                log("warning", "thumbnail_cache_close_failed", reason=type(exc).__name__)
                self._pending_touches.clear()
            finally:
                db.close()
