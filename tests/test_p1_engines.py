from concurrent.futures import ThreadPoolExecutor
import hashlib
from hashlib import sha256
import sqlite3

import cv2
import numpy as np
from PIL import Image
import pytest

from manga_remake.domain.errors import EngineError, ErrorCode, PipelineStage
from manga_remake.domain.types import PageRef
from manga_remake.engines.match.feature_cache import FeatureCache
from manga_remake.engines.match.pages import load_rgb
from manga_remake.pipeline.cache import StageCacheKey


def _feat_key(tag: str) -> StageCacheKey:
    return StageCacheKey("match.feature", "1", (tag,), "full", "rgb224", "m", "lanczos-cls")


def _make_page(tmp_path, name: str, data: bytes) -> PageRef:
    path = tmp_path / name
    path.write_bytes(data)
    return PageRef("raw", name, path.stem, sha256(data).hexdigest(), path=path)


def test_feature_cache_concurrent_threads_put_and_get(tmp_path):
    cache = FeatureCache(tmp_path)
    rng = np.random.default_rng(42)
    keys = [_feat_key(f"p-{i}") for i in range(40)]
    vecs = [rng.random(32, dtype=np.float32) for _ in range(40)]

    def worker(idx: int) -> np.ndarray | None:
        cache.put(keys[idx], vecs[idx], vecs[idx].nbytes)
        return cache.get(keys[idx])

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(worker, range(len(keys))))
        for expected, got in zip(vecs, results, strict=True):
            assert got is not None
            np.testing.assert_array_equal(got, expected)
        assert not cache.disabled
    finally:
        cache.close()

    reloaded = FeatureCache(tmp_path)
    try:
        for k, expected in zip(keys, vecs, strict=True):
            got = reloaded.get(k)
            assert got is not None
            np.testing.assert_array_equal(got, expected)
    finally:
        reloaded.close()


def test_feature_cache_survives_transient_busy_without_disabling(tmp_path):
    cache = FeatureCache(tmp_path)
    k1 = _feat_key("busy-1")
    k2 = _feat_key("busy-2")
    v1 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    v2 = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32)

    class _BusyOnceDB:
        in_transaction = True

        def __init__(self, real):
            self._real = real
            self.rolled_back = False

        def execute(self, sql, *args):
            if sql == "ROLLBACK":
                self.rolled_back = True
                return self._real.execute(sql, *args)
            if sql.startswith("SELECT"):
                exc = sqlite3.OperationalError("database is locked")
                exc.sqlite_errorcode = sqlite3.SQLITE_BUSY
                raise exc
            return self._real.execute(sql, *args)

        def executemany(self, *args):
            exc = sqlite3.OperationalError("database is busy")
            exc.sqlite_errorcode = sqlite3.SQLITE_LOCKED
            raise exc

        def close(self):
            self._real.close()

    try:
        real_db = cache._open()
        busy_db = _BusyOnceDB(real_db)
        cache.db = busy_db

        # Transient busy on put_batch must roll back, not disable disk cache.
        cache.put_batch([(k1, v1, v1.nbytes)])
        assert busy_db.rolled_back
        assert not cache.disabled

        # Transient busy on get (after clearing RAM) must return None without disabling.
        cache.clear_disk()
        busy_db = _BusyOnceDB(cache._open())
        cache.db = busy_db
        assert cache.get(k2) is None
        assert not cache.disabled

        # Restore real DB and confirm disk caching still works.
        cache.db = busy_db._real
        cache.put(k2, v2, v2.nbytes)
    finally:
        cache.close()

    reloaded = FeatureCache(tmp_path)
    try:
        np.testing.assert_array_equal(reloaded.get(k2), v2)
    finally:
        reloaded.close()


@pytest.mark.parametrize(
    "bad_vec",
    [
        np.array([1.0, np.nan, 3.0], dtype=np.float32),
        np.array([1.0, np.inf, 3.0], dtype=np.float32),
        np.array([-np.inf, 0.0], dtype=np.float32),
    ],
)
def test_feature_cache_rejects_nonfinite_sqlite_blobs(tmp_path, bad_vec):
    cache = FeatureCache(tmp_path)
    k = _feat_key("corrupt-vec")
    digest = k.digest()
    raw = bad_vec.tobytes()
    checksum = hashlib.sha256(digest.encode() + raw).hexdigest()
    try:
        db = cache._open()
        db.execute("INSERT OR REPLACE INTO features VALUES(?,?,?,?)", (digest, 1, raw, checksum))
    finally:
        cache.close()

    reloaded = FeatureCache(tmp_path)
    try:
        assert reloaded.get(k) is None
        assert reloaded.stats()["entries"] == 0
    finally:
        reloaded.close()


def test_feature_cache_clear_disk_also_clears_ram(tmp_path):
    cache = FeatureCache(tmp_path)
    k = _feat_key("ram-and-disk")
    v = np.array([0.25, 0.5, 0.75], dtype=np.float32)
    try:
        cache.put(k, v, v.nbytes)
        assert cache.stats()["entries"] == 1
        cache.clear_disk()
        assert cache.stats()["entries"] == 0
        assert cache.get(k) is None
    finally:
        cache.close()


def test_load_rgb_opaque_rgb_and_grayscale_bit_identical(tmp_path):
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, size=(12, 16, 3), dtype=np.uint8)
    gray = rng.integers(0, 256, size=(10, 14), dtype=np.uint8)

    for ext, arr in (("rgb.png", rgb), ("rgb.jpg", rgb), ("gray.png", gray), ("gray.jpg", gray)):
        path = tmp_path / ext
        Image.fromarray(arr).save(path, quality=95)
        data = path.read_bytes()
        page = _make_page(tmp_path, ext, data)

        got = load_rgb(page)
        expected = cv2.cvtColor(
            cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION),
            cv2.COLOR_BGR2RGB,
        )
        assert got.dtype == np.uint8
        assert got.ndim == 3 and got.shape[2] == 3
        assert got.flags["C_CONTIGUOUS"]
        np.testing.assert_array_equal(got, expected)


def test_load_rgb_rgba_composites_onto_white(tmp_path):
    rgba = np.array(
        [
            [[255, 0, 0, 0], [0, 0, 0, 128]],
            [[20, 40, 60, 255], [100, 150, 200, 64]],
        ],
        dtype=np.uint8,
    )
    path = tmp_path / "alpha.png"
    Image.fromarray(rgba, mode="RGBA").save(path)
    page = _make_page(tmp_path, "alpha.png", path.read_bytes())

    got = load_rgb(page)
    expected = np.array(
        [
            [[255, 255, 255], [127, 127, 127]],
            [[20, 40, 60], [216, 229, 241]],
        ],
        dtype=np.uint8,
    )
    assert got.dtype == np.uint8 and got.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(got, expected)


def test_load_rgb_16bit_png(tmp_path):
    # 16-bit grayscale PNG
    gray16 = np.array([[0, 32768, 65535]], dtype=np.uint16)
    ok, buf_g = cv2.imencode(".png", gray16)
    assert ok
    got_g = load_rgb(_make_page(tmp_path, "g16.png", buf_g.tobytes()))
    assert got_g.dtype == np.uint8 and got_g.shape == (1, 3, 3) and got_g.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(got_g[0, :, 0], np.array([0, 128, 255], dtype=np.uint8))

    # 16-bit BGRA PNG composited onto white
    bgra16 = np.array([[[0, 0, 65535, 0], [0, 65535, 0, 65535]]], dtype=np.uint16)
    ok, buf_a = cv2.imencode(".png", bgra16)
    assert ok
    got_a = load_rgb(_make_page(tmp_path, "a16.png", buf_a.tobytes()))
    assert got_a.dtype == np.uint8 and got_a.shape == (1, 2, 3) and got_a.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(got_a, np.array([[[255, 255, 255], [0, 255, 0]]], dtype=np.uint8))


def test_load_rgb_cmyk_jpeg_and_animated_webp_and_pillow_fallback(tmp_path, monkeypatch):
    cmyk_path = tmp_path / "cmyk.jpg"
    Image.new("CMYK", (8, 6), (0, 255, 255, 0)).save(cmyk_path, format="JPEG")
    cmyk_page = _make_page(tmp_path, "cmyk.jpg", cmyk_path.read_bytes())

    webp_path = tmp_path / "anim.webp"
    f1 = Image.new("RGBA", (8, 6), (10, 20, 30, 128))
    f2 = Image.new("RGBA", (8, 6), (200, 100, 50, 255))
    f1.save(webp_path, format="WEBP", save_all=True, append_images=[f2], lossless=True)
    webp_page = _make_page(tmp_path, "anim.webp", webp_path.read_bytes())

    # Normal path succeeds with valid HxWx3 uint8 arrays.
    for page in (cmyk_page, webp_page):
        arr = load_rgb(page)
        assert arr.dtype == np.uint8 and arr.shape == (6, 8, 3) and arr.flags["C_CONTIGUOUS"]

    # Force Pillow fallback (simulating cv2.imdecode returning None on CMYK/animated WebP).
    monkeypatch.setattr(cv2, "imdecode", lambda *args, **kwargs: None)
    cmyk_fb = load_rgb(cmyk_page)
    assert cmyk_fb.dtype == np.uint8 and cmyk_fb.shape == (6, 8, 3) and cmyk_fb.flags["C_CONTIGUOUS"]
    assert cmyk_fb[0, 0, 0] > 240 and cmyk_fb[0, 0, 1] < 15

    webp_fb = load_rgb(webp_page)
    assert webp_fb.dtype == np.uint8 and webp_fb.shape == (6, 8, 3) and webp_fb.flags["C_CONTIGUOUS"]
    # First frame RGBA (10, 20, 30, 128) composited on white -> (132, 137, 142)
    np.testing.assert_array_equal(webp_fb[0, 0], np.array([132, 137, 142], dtype=np.uint8))


def test_load_rgb_corrupt_bytes_raises_engine_error(tmp_path):
    page = _make_page(tmp_path, "bad.png", b"not-a-valid-image-payload")
    with pytest.raises(EngineError) as exc_info:
        load_rgb(page)
    assert exc_info.value.stage == PipelineStage.MATCH
    assert exc_info.value.code == ErrorCode.IO
