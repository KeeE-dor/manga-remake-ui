"""Regression coverage for visible thumbnails, editor navigation and live mask tiles."""
from dataclasses import replace
import os
from pathlib import Path
from threading import Event
from time import monotonic
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from PyQt6.QtCore import QEvent
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from manga_remake.application import batch
from manga_remake.domain.errors import EngineError
from manga_remake.domain.types import CropRegion, PageLayers, PageBusinessStatus
from manga_remake.editor import Document
from manga_remake.engines.blend import blend_soft_alpha
from manga_remake.ui.pages import PageStore
from manga_remake.ui.thumbnails import Requests, thumbnail_rgb
from manga_remake.ui.window import Window


def wait(predicate):
    end = monotonic() + 6
    while not predicate():
        assert monotonic() < end
        QTest.qWait(3)


def idle(win):
    wait(lambda: not win.tasks.current and not win.files.pending and not win.saves.pending)
    assert not win.last


@pytest.fixture
def book(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    win = Window(tmp_path / "settings.json", tmp_path)
    for edit, name in zip(win.paths, ("base", "trans", "out")):
        folder = tmp_path / name
        folder.mkdir()
        if name != "out":
            for i in range(3):
                Image.new("RGB", (515, 525), (i * 30, 40, 75)).save(folder / f"{i}.jpg")
        edit.setText(str(folder))
    win.show()
    win.match()
    idle(win)
    calls = []
    base = np.zeros((525, 515, 3), np.uint8)
    layers = PageLayers(base, 255 - base, base[..., 0], None, base)

    def render(pair, token):
        calls.append(pair.raw.page_id)
        return SimpleNamespace(layers=layers, status=PageBusinessStatus.COMPLETED, reports=(), warnings=())

    win.tasks.work.render = render
    yield win, calls
    win.clear_preview()
    wait(lambda: not win.saves.pending)
    win.close()
    for pool in (win.model.pool, win.tasks.pool, win.files.pool, win.saves.pool):
        pool.shutdown(wait=True)
    win.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_thumbnail_order_dedup_and_offscreen_drop(book):
    win, _ = book
    q = Requests()
    for key in range(80):
        q.offer(key, key)
    q.offer(73, 73)
    assert len(q.waiting) == 64 and q.take() == (73, 73)
    q.watch(79, win.listing, win.choices.index(0))
    assert q.take() == (78, 78)
    assert 79 not in q.cells


def test_thumbnail_worker_limit_and_latest_request(book, monkeypatch):
    win, _ = book
    wait(lambda: not win.model.pending and not win.model.requests.waiting)
    model = win.model
    calls, gate = [], Event()

    def block(page, size, decoder):
        calls.append(page.display_name)
        assert gate.wait(4)
        return QImage(12, 12, QImage.Format.Format_RGB32)

    monkeypatch.setattr(model.disk, "lookup", block)
    raw = win.pairs.rows[0].raw
    pages = [replace(raw, display_name=str(i), relative_path=f"new{i}.jpg") for i in range(15)]
    try:
        for page in pages:
            model.thumbnail(page)
        model.thumbnail(pages[8])
        wait(lambda: len(calls) == model.workers)
        assert len(model.pending) == model.workers
    finally:
        gate.set()
    wait(lambda: not model.pending and not model.requests.waiting)
    assert "8" in calls[2:4] and len(calls) == len(set(calls)) == 15


def test_lock_preserves_thumbnail_and_rematch_resets(book):
    win, _ = book
    model = win.model
    page = win.pairs.rows[0].raw
    wait(lambda: model.thumbnail(page) is not None)
    stamp = model.thumbnail(page).cacheKey()
    win.choose("lock")
    assert model.thumbnail(page).cacheKey() == stamp
    win.invalidate()
    assert not model.cache and model.cache_bytes == 0


def test_reduced_jpeg_verification_and_odd_spreads(book):
    win, _ = book
    page = win.pairs.rows[0].raw
    assert max(thumbnail_rgb(page, 64).shape[:2]) < 525
    left, right = (thumbnail_rgb(replace(page, region=r), 64)
                   for r in (CropRegion.LEFT_HALF, CropRegion.RIGHT_HALF))
    assert left.shape[1] == 257 and right.shape[1] == 258
    with pytest.raises(EngineError):
        thumbnail_rgb(replace(page, content_fingerprint="stale"), 64)


def save_second(win):
    pair = win.pairs.rows[1]
    work = win.tasks.work
    work.runner.config = win.values()[0]
    job, = batch.preflight(work, [pair], Path(win.paths[2].text()))
    result = batch.execute(work, [job])
    assert result["ok"]
    return job


def test_verified_prefetch_and_explicit_remake(book):
    win, calls = book
    job = save_second(win)
    calls.clear()
    win.preview()
    idle(win)
    prefetched = win.pages.get(job.pair.raw.page_id)
    assert prefetched is not None and prefetched.proof
    win.step(1)
    idle(win)
    assert win.canvas.doc is prefetched.doc
    assert len(calls) == 1 and win.active_page.state == "reused"
    win.ed_remake_btn.click()
    idle(win)
    assert calls[-1] == job.pair.raw.page_id and len(calls) == 2
    assert win.canvas.doc is not prefetched.doc


@pytest.mark.parametrize("change", ["receipt", "project", "config", "pair"])
def test_reject_stale_prefetch(book, change):
    win, calls = book
    job = save_second(win)
    win.preview()
    idle(win)
    assert win.pages.get(job.pair.raw.page_id)
    if change in ("project", "receipt"):
        job.paths[change].write_bytes(b"changed")
    elif change == "pair":
        win.pairs.choose(1, "replace", win.pairs.rows[2].top.page_id, reuse=True)
    else:
        field = win.controls.fields["mask", "mask_coverage"]
        field.setCurrentIndex(1-field.currentIndex())
    calls.clear()
    win.step(1)
    idle(win)
    assert calls == []  # Browsing never starts inference.
    if change == "config":
        assert win.canvas.doc.top == win.pairs.rows[1].top
    else:
        assert win.canvas.doc is None
        assert win.editor_queue_model.load_failed(win.pairs.rows[1])


def test_superseded_preview_and_placeholder(book):
    win, calls = book
    first, second = win.pairs.rows[:2]
    save_second(win)
    wait(lambda: win.model.thumbnail(first.raw) is not None)
    render = win.tasks.work.render
    entered, release = Event(), Event()

    def slow(pair, token):
        if pair == first:
            entered.set()
            assert release.wait(5)
        return render(pair, token)

    win.tasks.work.render = slow
    try:
        win.preview()
        wait(entered.is_set)
        assert not win.ed_loading_spinner.isHidden()
        win.step(1)
        assert win.identity == second.raw.page_id and win.canvas.doc is None
    finally:
        release.set()
    idle(win)
    assert win.canvas.doc.raw == second.raw and win.ed_loading_spinner.isHidden()
    assert not win.pages.get(first.raw.page_id)


def test_edit_survives_roundtrip_and_input_change_is_detected(book):
    win, calls = book
    win.preview()
    idle(win)
    doc = win.canvas.doc
    doc.paint((250, 256), (280, 256), 12, 255)
    doc.finish()
    win.step(1)
    idle(win)
    win.step(-1)
    idle(win)
    assert win.canvas.doc is doc and doc.mask[256, 256] == 255 and len(calls) == 1
    win.canvas.history()
    assert doc.mask[256, 256] == 0
    win.step(1)
    idle(win)
    doc.raw.path.write_bytes(b"new content")
    win.step(-1)
    wait(lambda: not win.tasks.current)
    assert isinstance(win.last, EngineError) and win.canvas.doc is None


def test_cache_byte_limit_and_speculation(book):
    win, _ = book
    win.preview()
    idle(win)
    page = win.active_page
    cache = PageStore(page.size())
    cache.put(page)
    other = replace(page, doc=Document(page.doc.layers, win.pairs.rows[1].raw))
    cache.put(other, prefetch=True)
    assert cache.get(page.doc.raw.page_id) is page and cache.used == page.size()
    cache.put(other)
    assert cache.get(page.doc.raw.page_id) is None and cache.used == other.size()
    cache = PageStore(page.size()-1)
    cache.put(page)
    assert not cache.used and not cache.items


def test_overlay_reads_live_pixels_and_history(book):
    win, _ = book
    win.preview()
    idle(win)
    canvas = win.canvas
    doc = canvas.doc
    overlay = canvas._ensure_overlay()
    assert int(overlay.constBits()) == doc.mask.ctypes.data
    for i in range(256):
        doc.mask[0, i] = i
        assert overlay.pixelColor(i, 0).getRgb() == (239, 68, 68, i * 115 // 255)
    doc.mask[0, :256] = 0
    doc.paint((243, 256), (275, 256), 20, 255, hardness=50)
    doc.finish()
    assert overlay.pixelIndex(256, 256) == 255
    canvas.history()
    assert overlay.pixelIndex(256, 256) == 0
    canvas.history(True)
    assert overlay.pixelIndex(256, 256) == 255 and canvas._ensure_overlay() is overlay
    assert win.frame.pixelColor(256, 256).red() == 255


@pytest.mark.parametrize("hardness", [0, 50, 99, 100])
def test_local_composite_and_undo_roundtrip(book, hardness):
    win, _ = book
    win.preview()
    idle(win)
    doc = win.canvas.doc
    for a, b, value in [((-8, 2), (275, 269), 255), ((253, 256), (523, 530), 255),
                        ((129, 120), (264, 235), None), ((7, 4), (7, 8), 0)]:
        before = doc.mask.copy()
        dirty = doc.paint(a, b, 9, value, hardness)
        doc.finish()
        expected = blend_soft_alpha(doc.layers.base, doc.layers.top, doc.mask)
        np.testing.assert_array_equal(doc.composite, expected)
        if dirty:
            assert set(doc.change()) == set(dirty)
            np.testing.assert_array_equal(doc.mask, before)
            doc.change(True)
            np.testing.assert_array_equal(doc.composite, expected)


def test_prefetch_in_flight_transfers_and_freezes_previous_page(book, monkeypatch):
    from manga_remake.ui import window
    win, calls = book
    job = save_second(win)
    calls.clear()
    original = window.read_saved
    entered, release = Event(), Event()
    reads = []

    def delayed(pair, *args):
        if pair == job.pair:
            reads.append(pair)
            entered.set()
            assert release.wait(5)
        return original(pair, *args)

    monkeypatch.setattr(window, "read_saved", delayed)
    try:
        win.preview()
        wait(entered.is_set)
        previous = win.canvas.doc
        win.step(1)
        assert win.canvas.doc is None and win.ref_canvas.doc is None
        assert win.canvas.held[0] is previous
        assert win.ed_canvas_stack.currentWidget() is win.ed_well
        assert "prefetch" not in win.files.pending
    finally:
        release.set()
    idle(win)
    assert reads == [job.pair] and len(calls) == 1
    assert win.canvas.doc.raw == job.pair.raw
    assert win.canvas.held is None and win.ref_canvas.held is None


def test_cached_navigation_avoids_repeat_digest_and_pipeline(book, monkeypatch):
    from manga_remake.ui import pages
    win, _ = book
    job = save_second(win)
    win.preview()
    idle(win)
    cached = win.pages.get(job.pair.raw.page_id)
    assert cached and cached.versions
    with monkeypatch.context() as patch:
        def unexpected(*args, **kwargs):
            raise AssertionError("unexpected full read or render")
        patch.setattr(pages, "digest", unexpected)
        patch.setattr(batch, "_verify_inputs", unexpected)
        patch.setattr(win.tasks.pool, "submit", unexpected)
        win.step(1)
        idle(win)
    assert win.canvas.doc is cached.doc


def test_superseded_read_cannot_replace_latest_page(book, monkeypatch):
    from manga_remake.ui import window
    win, _ = book
    first, second, third = win.pairs.rows
    work = win.tasks.work
    work.runner.config = win.values()[0]
    jobs = batch.preflight(work, [third], win.paths[2].text())
    assert batch.execute(work, jobs)["ok"]
    win.preview()
    idle(win)
    entered, release = Event(), Event()
    original = window.browse_project

    def delayed(pair, *args):
        if pair == second:
            entered.set()
            assert release.wait(5)
        return original(pair, *args)

    monkeypatch.setattr(window, "browse_project", delayed)
    try:
        win.step(1)
        wait(entered.is_set)
        win.step(1)
        assert win.canvas.held[0].raw == first.raw
        wait(lambda: win.canvas.doc is not None)
        assert win.canvas.doc.raw == third.raw
    finally:
        release.set()
    idle(win)
    assert win.canvas.doc.raw == third.raw


def test_mipmap_does_not_hide_brush_pixels_or_mutate_layers(book):
    from manga_remake.editor.canvas import build_levels
    win, _ = book
    base = np.zeros((1801, 1201, 3), np.uint8)
    layers = PageLayers(base, 255 - base, base[..., 0], None, base)
    doc = Document(layers, win.pairs.rows[0].raw)
    doc.display_levels = build_levels(layers, Event())
    doc._result_levels_version = doc.version
    win.canvas.attach(doc)
    win.canvas.zoom = .1
    assert len(doc.display_levels["result"]) >= 2
    assert win.canvas._frame_layers()[0][0].width() < base.shape[1]
    dirty = doc.paint((20, 20), (25, 25), 5, 255)
    win.canvas._update_tiles(dirty)
    assert win.canvas._frame_layers()[0][0].width() == base.shape[1]
    assert win.canvas.composite_image().pixelColor(20, 20).red() == 255
    assert not np.any(layers.flattened)
    win.canvas.history()
    assert win.canvas.composite_image().pixelColor(20, 20).red() == 0
