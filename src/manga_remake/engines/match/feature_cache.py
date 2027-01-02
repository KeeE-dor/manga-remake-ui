"""Persistent, bounded cache for verified matcher features only."""
import hashlib
from pathlib import Path
import sqlite3
import threading
from time import time_ns

import numpy as np

from ...pipeline.cache import BoundedMemoryCache
from ...storage.files import log

_TRANSIENT_SQLITE_CODES = frozenset(
    (getattr(sqlite3, "SQLITE_BUSY", 5), getattr(sqlite3, "SQLITE_LOCKED", 6))
)


def _is_transient_busy(exc):
    code = (getattr(exc, "sqlite_errorcode", None) or 0) & 0xFF
    if code in _TRANSIENT_SQLITE_CODES:
        return True
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


class FeatureCache(BoundedMemoryCache):
    def __init__(self, folder):
        super().__init__(max_entries=4096)
        self.path = Path(folder) / "match-features-v1.sqlite"
        self.db = None
        self.disabled = False
        self.writes = 0
        self._lock = threading.RLock()

    def _open(self):
        with self._lock:
            if self.db is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if self.path.is_symlink():
                    raise OSError("Unsafe feature cache location")
                db = sqlite3.connect(
                    self.path,
                    timeout=5.0,
                    isolation_level=None,
                    check_same_thread=False,
                )
                try:
                    db.execute("PRAGMA journal_mode=WAL")
                    db.execute("PRAGMA synchronous=NORMAL")
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS features"
                        "(k TEXT PRIMARY KEY, t INTEGER, data BLOB, checksum TEXT)"
                    )
                    db.execute("CREATE INDEX IF NOT EXISTS idx_features_t ON features(t)")
                except BaseException:
                    db.close()
                    raise
                self.db = db
            return self.db

    def _disable(self, exc):
        self.disabled = True
        log("warning", "feature_cache_unavailable", reason=type(exc).__name__)
        self.close()

    def _handle_disk_error(self, exc):
        if _is_transient_busy(exc):
            log("warning", "feature_cache_busy", reason=type(exc).__name__)
            return
        self._disable(exc)

    def get(self, key):
        with self._lock:
            value = super().get(key)
            if value is not None or self.disabled or key.stage_id != "match.feature":
                return value
            try:
                digest = key.digest()
                row = self._open().execute(
                    "SELECT data, checksum FROM features WHERE k=?",
                    (digest,),
                ).fetchone()
                if not row:
                    return None
                data, checksum = row
                if not isinstance(data, bytes) or not data or len(data) % 4:
                    return None
                if hashlib.sha256(digest.encode() + data).hexdigest() != checksum:
                    return None
                value = np.frombuffer(data, dtype="<f4")
                if value.size == 0 or not np.isfinite(value).all():
                    return None
                super().put(key, value, value.nbytes)
                return value
            except (sqlite3.Error, OSError) as exc:
                self._handle_disk_error(exc)
                return None

    def _encode_row(self, key, value, ts):
        if (key.stage_id != "match.feature" or not isinstance(value, np.ndarray)
                or value.dtype != np.float32 or value.ndim != 1):
            return None
        digest = key.digest()
        data = value.tobytes()
        checksum = hashlib.sha256(digest.encode() + data).hexdigest()
        return (digest, ts, data, checksum)

    def put_batch(self, items):
        with self._lock:
            for key, value, size_bytes in items:
                super().put(key, value, size_bytes)
            if self.disabled or not items:
                return
            ts = time_ns()
            rows = [row for key, value, _ in items if (row := self._encode_row(key, value, ts)) is not None]
            if not rows:
                return
            db = None
            try:
                db = self._open()
                db.execute("BEGIN")
                db.executemany("INSERT OR REPLACE INTO features VALUES(?,?,?,?)", rows)
                prev_writes = self.writes
                new_writes = prev_writes + len(rows)
                if (new_writes - 1) // 128 > (prev_writes - 1) // 128:
                    db.execute(
                        "DELETE FROM features WHERE k IN "
                        "(SELECT k FROM features ORDER BY t DESC LIMIT -1 OFFSET 8192)"
                    )
                db.execute("COMMIT")
                self.writes = new_writes
            except (sqlite3.Error, OSError) as exc:
                if db is not None and getattr(db, "in_transaction", False):
                    try:
                        db.execute("ROLLBACK")
                    except (sqlite3.Error, OSError):
                        pass
                self._handle_disk_error(exc)

    def put(self, key, value, size_bytes=None):
        with self._lock:
            self.put_batch([(key, value, size_bytes)])

    def clear_disk(self):
        with self._lock:
            clear_ram = getattr(super(), "clear", None)
            if callable(clear_ram):
                clear_ram()
            else:
                for digest in list(self._items):
                    self._remove(digest, None)
            try:
                if not self.disabled:
                    self._open().execute("DELETE FROM features")
            except (sqlite3.Error, OSError) as exc:
                self._handle_disk_error(exc)
            finally:
                self.close()

    def stats(self):
        with self._lock:
            return super().stats()

    def stage_stats(self):
        with self._lock:
            return super().stage_stats()

    def close(self):
        with self._lock:
            if self.db is not None:
                self.db.close()
                self.db = None
