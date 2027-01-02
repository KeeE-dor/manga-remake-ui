"""Bounded thumbnail cache. Never traverse or remove user directories."""
from contextlib import contextmanager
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
        self._closed = False
        self._db: sqlite3.Connection | None = None
        self._total_bytes: int | None = None
        self._pending_touches: dict[str, int] = {}

    def _conn(self) -> sqlite3.Connection:
        if self._closed:
            raise sqlite3.ProgrammingError("Thumbnail cache is closed")
        if self._db is not None:
            return self._db
        try:
            return self._connect()
        except sqlite3.DatabaseError as exc:
            if not self._recover(exc):
                raise
            return self._connect()

    def _recover(self, exc):
        code = getattr(exc, "sqlite_errorcode", 0) & 0xff
        if code not in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
            return False
        if self._db is not None:
            self._db.close()
            self._db = None
        self.generation += 1
        self._pending_touches.clear()
        self._total_bytes = None
        log("warning", "thumbnail_cache_corrupt", reason=str(exc))
        for suffix in ("-wal", "-shm", "-journal", ""):
            self.path.with_name(self.path.name + suffix).unlink(missing_ok=True)
        return True

    def _connect(self) -> sqlite3.Connection:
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
            # Explicit inspection may reopen a closed cache; background writes may not.
            self._closed = False
            return self._conn()

    def _flush_touches(self, db: sqlite3.Connection) -> None:
        if not self._pending_touches:
            return
        db.executemany("UPDATE thumbnails SET t=? WHERE k=?", [(t, k) for k, t in self._pending_touches.items()])
        self._pending_touches.clear()

    @contextmanager
    def _transaction(self, db):
        try:
            with db:
                yield
        except sqlite3.DatabaseError as exc:
            self._recover(exc)
            raise

    def lookup(self, page, size, decode):
        key = sha256(repr((page.page_id, page.content_fingerprint, size)).encode()).hexdigest()
        closed = False
        try:
            with self.lock:
                if self._closed:
                    closed = True
                else:
                    db = self._conn()
                    generation = self.generation
                    try:
                        hit = db.execute("SELECT png FROM thumbnails WHERE k=?", (key,)).fetchone()
                    except sqlite3.DatabaseError as exc:
                        if not self._recover(exc):
                            raise
                        db = self._conn()
                        generation = self.generation
                        hit = None
                    if hit:
                        self._pending_touches[key] = time_ns()
                        if len(self._pending_touches) >= 64:
                            with self._transaction(db):
                                self._flush_touches(db)
        except (sqlite3.Error, OSError) as exc:
            log("warning", "thumbnail_cache_unavailable", reason=type(exc).__name__)
            return decode(page, size)
        if closed:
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
                if self._closed or generation != self.generation:
                    return
                db = self._conn()
                with self._transaction(db):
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
            if self._closed:
                return
            self.generation += 1
            self._pending_touches.clear()
            db = self._conn()
            try:
                with db:
                    db.execute("DELETE FROM thumbnails")
                db.execute("VACUUM")
            except sqlite3.DatabaseError as exc:
                if not self._recover(exc):
                    raise
                self._conn()
            self._total_bytes = 0
        log("info", "thumbnail_cache_cleared")

    def close(self):
        with self.lock:
            self._closed = True
            self.generation += 1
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
