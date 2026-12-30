"""Bounded thumbnail cache. Never traverse or remove user directories."""
from contextlib import closing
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

    def open(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        if self.path.is_symlink():
            raise ValueError("Unsafe cache location")
        db = sqlite3.connect(self.path)
        db.execute("CREATE TABLE IF NOT EXISTS thumbnails(k TEXT PRIMARY KEY, t INTEGER, png BLOB)")
        return db

    def lookup(self,page,size,decode):
        key = sha256(repr((page.page_id,page.content_fingerprint,size)).encode()).hexdigest()
        try:
            with self.lock, closing(self.open()) as db, db:
                generation = self.generation
                hit = db.execute("SELECT png FROM thumbnails WHERE k=?", (key,)).fetchone()
                if hit:
                    db.execute("UPDATE thumbnails SET t=? WHERE k=?", (time_ns(), key))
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
            with self.lock, closing(self.open()) as db, db:
                if generation != self.generation:
                    return
                db.execute("REPLACE INTO thumbnails VALUES (?,?,?)", (key, time_ns(), data))
                while (db.execute("SELECT sum(length(png)) FROM thumbnails").fetchone()[0] or 0) > self.limit:
                    db.execute("DELETE FROM thumbnails WHERE k IN (SELECT k FROM thumbnails ORDER BY t LIMIT 32)")
        except (sqlite3.Error, OSError) as exc:
            log("warning", "thumbnail_cache_write_failed", reason=type(exc).__name__)

    def clear(self):
        with self.lock, closing(self.open()) as db, db:
            self.generation += 1
            db.execute("DELETE FROM thumbnails")
            db.commit()
            db.execute("VACUUM")
        log("info","thumbnail_cache_cleared")
