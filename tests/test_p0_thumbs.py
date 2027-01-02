import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

from PyQt6.QtGui import QImage

from manga_remake.ui.cache import Thumbnails


PAGE = SimpleNamespace(page_id="p", content_fingerprint="v1")


def image(page, size):
    result = QImage(size, size, QImage.Format.Format_RGB32)
    result.fill(0)
    return result


def test_close_during_decode(tmp_path):
    cache = Thumbnails(tmp_path)
    started, resume = Event(), Event()

    def decode(page, size):
        started.set()
        assert resume.wait(5)
        return image(page, size)

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(cache.lookup, PAGE, 8, decode)
        try:
            assert started.wait(5)
            cache.close()
        finally:
            resume.set()
        assert future.result().width() == 8
    assert cache._db is None
    assert cache.lookup(PAGE, 8, image).width() == 8
    cache.clear()
    assert cache._db is None


def test_corrupt_cache_is_rebuilt(tmp_path):
    cache = Thumbnails(tmp_path)
    cache.path.write_bytes(b"broken thumbnail database")
    try:
        assert cache.lookup(PAGE, 8, image).width() == 8
        assert cache.open().execute("SELECT COUNT(*) FROM thumbnails").fetchone() == (1,)
    finally:
        cache.close()


def test_busy_database_preserves_contents(tmp_path, monkeypatch):
    cache = Thumbnails(tmp_path)
    connect = sqlite3.connect
    blocker = connect(cache.path)
    try:
        blocker.execute("CREATE TABLE marker (value)")
        blocker.execute("BEGIN EXCLUSIVE")
        monkeypatch.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, timeout=0, **kw))
        assert cache.lookup(PAGE, 8, image).width() == 8
        blocker.rollback()
        assert cache.open().execute("SELECT COUNT(*) FROM marker").fetchone() == (0,)
    finally:
        blocker.close()
        cache.close()


def test_lookup_after_close_skips_cache_without_warning(tmp_path, monkeypatch):
    cache = Thumbnails(tmp_path)
    cache.close()
    warnings = []
    monkeypatch.setattr(
        "manga_remake.ui.cache.log",
        lambda level, event, **kw: warnings.append((level, event, kw)),
    )
    result = cache.lookup(PAGE, 8, image)
    assert result.width() == 8 and result.height() == 8
    assert cache._db is None
    assert not any(event == "thumbnail_cache_unavailable" for _, event, _ in warnings)
