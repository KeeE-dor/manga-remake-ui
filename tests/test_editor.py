from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
import os
from threading import Event
from time import monotonic

import numpy as np
import pytest
from PIL import Image, ImageDraw
from PyQt6.QtCore import QEvent
from PyQt6.QtGui import QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from manga_remake.application.batch import preflight
from manga_remake.application.flow import Flow
from manga_remake.application.workflow import Workspace
from manga_remake.domain.config import ConfigV2
from manga_remake.domain.errors import PipelineStage
from manga_remake.domain.types import (
    CropRegion,
    PageBusinessStatus,
    PageLayers,
    PageOutcome,
    PageRef,
    PairDecision,
    VersionGuard,
)
from manga_remake.editor import Document
from manga_remake.editor.saves import Saves
from manga_remake.pipeline import BoundedMemoryCache, CancelToken, PipelineGraph, SerialPipelineRunner, StageSpec
from manga_remake.storage.files import digest, open_project
from manga_remake.ui.cache import Thumbnails
from manga_remake.ui.window import Window


def _fixture(run):
    raw, top = run / "base", run / "translation"
    image = Image.new("RGB", (384, 512), "white")
    pen = ImageDraw.Draw(image)
    for y in range(30, 480, 35):
        pen.rectangle((y // 5, y, 365, y + 17), outline="black", width=2)
    pen.ellipse((60, 50, 260, 230), fill="white", outline="black", width=3)
    for directory, message in ((raw, "123"), (top, "ABC")):
        directory.mkdir()
        pen.rectangle((100, 100, 200, 160), fill="white")
        pen.text((120, 120), message, fill="black", font_size=24)
        image.save(directory / "001.png")
    return raw, top


@pytest.fixture(scope="session")
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def _wait_window(window, timeout=8.0):
    deadline = monotonic() + timeout
    while window.tasks.current:
        assert monotonic() < deadline, window.message
        QTest.qWait(15)


@pytest.fixture
def doc(tmp_path):
    a = np.zeros((515,525,3),np.uint8)
    raw = tmp_path/"a.png"
    Image.fromarray(a).save(raw)
    page = PageRef("raw","a.png","a",digest(raw),path=raw)
    return Document(PageLayers(a,255-a,a[:,:,0],None,a),page)


def brush(doc,x=256):
    doc.paint((x,x),(x+15,x),12,255)
    doc.finish()


@pytest.mark.parametrize("pos",[0,255,256,511,514])
def test_brush_tiles(doc,pos):
    brush(doc,pos)
    before = doc.freeze()
    assert before.mask[pos,pos]==255 and not doc.auto.any()
    doc.change()
    assert not doc.mask.any() and not doc.composite.any()
    doc.change(True)
    np.testing.assert_array_equal(before.flattened,doc.composite)
    doc.paint((pos,pos),(pos,pos),12,None)
    assert doc.mask[pos,pos]==0 and before.mask[pos,pos]==255


def test_bound(doc):
    doc.budget=65536
    for x in (30,70,150,450):
        brush(doc,x)
    assert doc.history_bytes<=doc.budget and len(doc.undo)==1


def settle(q):
    for task,_,_ in q.pending.values():
        task.exception(5)
    q.poll(lambda message:None)


def test_late_save(doc,tmp_path,monkeypatch):
    started, release = Event(), Event()
    from manga_remake.editor import saves as saves_mod
    real_write = saves_mod.Save.write

    def gated_write(self, token):
        if self.layers.edit_version == 1:
            started.set()
            assert release.wait(5)
        return real_write(self, token)

    monkeypatch.setattr(saves_mod.Save, "write", gated_write)
    q = Saves()
    brush(doc)
    q.submit(doc, tmp_path/"first.mrp")
    q.submit(doc, tmp_path/"first.mrp")
    assert len(q.pending)==1
    assert started.wait(5)
    brush(doc,40)
    release.set()
    settle(q)
    assert doc.dirty and doc.saved==1 and doc.version==2
    assert open_project(q.last_path)[1].mask[40,40]==0
    q.submit(doc, tmp_path/"second.mrp")
    settle(q)
    assert not doc.dirty
    assert open_project(q.last_path)[1].mask[40,40]==255
    q.pool.shutdown()


def test_failed_save_recovery(doc,tmp_path):
    dest = tmp_path/"occupied.mrp"
    dest.write_bytes(b"old")
    q = Saves()
    brush(doc)
    q.submit(doc,dest)
    settle(q)
    assert q.failed and doc.dirty and dest.read_bytes()==b"old"
    archived = next(iter(q.failed.values())).layers.mask
    np.testing.assert_array_equal(archived, doc.mask)
    brush(doc,60)
    q.submit(doc,tmp_path/"next.mrp")
    settle(q)
    assert q.failed and not doc.dirty
    dest.rename(tmp_path/"preserved")
    q.retry()
    settle(q)
    assert doc.saved==2 and not q.failed
    np.testing.assert_array_equal(open_project(dest)[1].mask, archived)
    q.pool.shutdown()


def test_queue_pause_cancel_resume(tmp_path):
    raw,top = _fixture(tmp_path)
    work = Workspace(ConfigV2(),tmp_path)
    pairs,_ = work.match(raw,top,"name")
    flow = Flow()
    flow.toggle()
    token = CancelToken()
    jobs = preflight(work,pairs,tmp_path/"out")
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(flow.run,work,jobs,"fail",token,lambda *a:None)
        assert not pending.done()
        token.cancel()
        assert pending.result(2)["summary"]["cancelled"]==1
    flow.toggle()
    assert preflight(work,pairs,tmp_path/"out")[0].status=="ready"


def test_edited_receipt_and_manual(tmp_path):
    raw,top = _fixture(tmp_path)
    cfg = ConfigV2()
    work = Workspace(cfg,tmp_path)
    pairs,_ = work.match(raw,top,"name")
    page = pairs[0].raw
    base = np.asarray(Image.open(page.path))
    doc = Document(PageLayers(base,255-base,np.zeros(base.shape[:2],np.uint8),None,base),page)
    brush(doc)
    def plan():
        return preflight(work,pairs,tmp_path/"out",edits={page.page_id:doc.freeze()})
    jobs = plan()
    result = Flow().run(work,jobs,"fail",CancelToken(),lambda *a:None)
    assert result["summary"]["processed"]==1
    assert open_project(jobs[0].paths["project"])[1].mask[256,256]==255
    assert plan()[0].status=="reused"
    brush(doc,40)
    assert plan()[0].status=="conflict"
    work.runner.config = replace(cfg,mask=replace(cfg.mask,manual_mode=True))
    assert preflight(work,pairs,tmp_path/"out")[0].status=="conflict"


def test_race_slow_preview_a_superseded_by_b_preserves_b_edits(tmp_path, qt_app, monkeypatch):
    raw, top = _fixture(tmp_path)
    for folder in (raw, top):
        Image.new("RGB", (64, 64), (20, 40, 60)).save(folder / "002.png")
    win = Window(tmp_path / "config" / "settings.json", tmp_path)
    try:
        for field, path in zip(win.paths, (raw, top, tmp_path / "out")):
            field.setText(str(path))
        win.match()
        _wait_window(win)
        page_a, page_b = win.pairs.rows[0].raw.page_id, win.pairs.rows[1].raw.page_id
        a_started, a_release = Event(), Event()

        def fake_render(pair, token):
            img = np.asarray(Image.open(pair.raw.path))
            mask = np.zeros(img.shape[:2], np.uint8)
            layers = PageLayers(img, 255 - img, mask, None, img)
            if pair.raw.page_id == page_a:
                a_started.set()
                a_release.wait(3)
            return PageOutcome(pair.raw.page_id, PageBusinessStatus.COMPLETED, VersionGuard("r", 1, 0), (), layers)

        monkeypatch.setattr(win.tasks.work, "render", fake_render)
        win.table.selectRow(0)
        win.preview()
        assert a_started.wait(2)
        win.table.selectRow(1)
        win.preview()
        a_release.set()
        _wait_window(win)
        assert win.identity == page_b and win.canvas.doc is not None
        assert win.canvas.doc.raw.page_id == page_b
        win.canvas.doc.paint((10, 10), (20, 10), 4, 255)
        win.canvas.doc.finish()
        snap = win.canvas.doc.mask.copy()
        win.tick()
        assert win.identity == page_b and win.canvas.doc.raw.page_id == page_b
        np.testing.assert_array_equal(win.canvas.doc.mask, snap)
    finally:
        win.clear_preview()
        settle(win.saves)
        win.close()
        win.saves.pool.shutdown(wait=True)
        win.tasks.pool.shutdown(wait=True)
        win.model.pool.shutdown(wait=True)
        win.deleteLater()
        qt_app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        qt_app.processEvents()


def test_race_save_failure_does_not_block_batch_queue(doc, tmp_path):
    raw, top = _fixture(tmp_path)
    work = Workspace(ConfigV2(), tmp_path)
    pairs, _ = work.match(raw, top, "name")
    base_b = np.asarray(Image.open(pairs[0].raw.path))
    layers_b = PageLayers(base_b, 255 - base_b, np.full(base_b.shape[:2], 255, np.uint8), None, 255 - base_b)
    occupied = tmp_path / "a_occupied.mrp"
    occupied.write_bytes(b"original-a")
    saves = Saves()
    try:
        brush(doc)
        saves.submit(doc, occupied)
        settle(saves)
        assert saves.failed and occupied.read_bytes() == b"original-a"
        jobs = preflight(work, pairs, tmp_path / "out", edits={pairs[0].raw.page_id: layers_b})
        res = Flow().run(work, jobs, "fail", CancelToken(), lambda *a: None)
        assert res["ok"] and res["summary"]["processed"] == 1
        assert open_project(jobs[0].paths["project"])[1].mask.min() == 255
        occupied.unlink()
        saves.retry()
        settle(saves)
        assert not saves.failed and open_project(occupied)[1].mask[256, 256] == 255
    finally:
        saves.pool.shutdown()


def test_race_stale_preview_failure_during_active_batch(tmp_path, qt_app):
    raw, top = _fixture(tmp_path)
    win = Window(tmp_path / "config" / "settings.json", tmp_path)
    try:
        for field, path in zip(win.paths, (raw, top, tmp_path / "out")):
            field.setText(str(path))
        win.match()
        _wait_window(win)
        stale_future = Future()
        win.tasks.stale.append(("preview", stale_future))
        batch_started, batch_release = Event(), Event()

        def fake_batch(w, t, n, u, p):
            batch_started.set()
            assert batch_release.wait(3)
            return dict(ok=True, rows=[dict(status="completed", name="001")])

        win.submit("export", fake_batch, win.finished)
        assert batch_started.wait(2)
        stale_future.set_exception(RuntimeError("stale preview boom"))
        win.tick()
        assert win.tasks.current is not None and win.tasks.current[0] == "export"
        assert win.last is None
        assert isinstance(win.task_errors.get("preview"), RuntimeError)
        batch_release.set()
        _wait_window(win)
        assert win.result and win.result["ok"] is True
        assert "export" not in win.task_errors
    finally:
        win.close()
        win.tasks.pool.shutdown(wait=True)
        win.model.pool.shutdown(wait=True)
        win.deleteLater()
        qt_app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        qt_app.processEvents()


def test_race_cancel_restart_and_model_change_selective_reuse(tmp_path):
    raw, top = _fixture(tmp_path)
    for folder in (raw, top):
        Image.new("RGB", (64, 64), (10, 20, 30)).save(folder / "002.png")
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_file = models_dir / "apexD1.safetensors"
    model_file.write_bytes(b"model-v1")
    work1 = Workspace(ConfigV2(), models_dir)
    pairs, _ = work1.match(raw, top, "name")
    token = CancelToken()
    done_pages = []

    def fake_render_inputs(pair, cancel, inputs):
        cancel.check_cancelled(PipelineStage.ALIGN)
        base = inputs["base_rgb"]
        layers = PageLayers(base, 255 - base, np.zeros(base.shape[:2], np.uint8), None, base)
        done_pages.append(pair.raw.display_name)
        if len(done_pages) == 1:
            return PageOutcome(pair.raw.page_id, PageBusinessStatus.COMPLETED, VersionGuard("j", 1, 0), (), layers)
        token.cancel()
        cancel.check_cancelled(PipelineStage.SEGMENT)
        raise AssertionError("unreachable")

    work1.render_inputs = fake_render_inputs
    jobs = preflight(work1, pairs, tmp_path / "out")
    res = Flow().run(work1, jobs, "fail", token, lambda *a: None)
    assert res["summary"]["processed"] == 1 and res["summary"]["cancelled"] == 1

    work2 = Workspace(ConfigV2(), models_dir)
    pairs2, _ = work2.match(raw, top, "name")
    replanned_same = preflight(work2, pairs2, tmp_path / "out")
    assert [j.status for j in replanned_same] == ["reused", "ready"]

    model_file.write_bytes(b"model-v2-changed")
    work3 = Workspace(ConfigV2(), models_dir)
    pairs3, _ = work3.match(raw, top, "name")
    replanned_changed = preflight(work3, pairs3, tmp_path / "out")
    assert [j.status for j in replanned_changed] == ["conflict", "ready"]


def test_race_conflict_batch_retry_zero_inference_and_no_overwrite_escalation(tmp_path):
    raw, top = _fixture(tmp_path)
    out = tmp_path / "out"
    work = Workspace(ConfigV2(), tmp_path)
    pairs, _ = work.match(raw, top, "name")
    render_calls = 0

    def counting_render(pair, cancel, inputs):
        nonlocal render_calls
        render_calls += 1
        base = inputs["base_rgb"]
        return PageOutcome(
            pair.raw.page_id,
            PageBusinessStatus.COMPLETED,
            VersionGuard("j", 1, 0),
            (),
            PageLayers(base, base, np.zeros(base.shape[:2], np.uint8), None, base),
        )

    work.render_inputs = counting_render
    target = out / "remake" / "remake_output" / "001.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"existing-user-art")

    for _ in range(2):
        jobs = preflight(work, pairs, out, policy="fail")
        assert jobs[0].status == "conflict"
        result = Flow().run(work, jobs, "fail", CancelToken(), lambda *a: None)
        assert not result["ok"] and result["summary"]["conflict"] == 1
        assert render_calls == 0
        assert target.read_bytes() == b"existing-user-art"


def test_stage_cache_mode_switch_call_counts_and_recompute():
    counts = {"align": 0, "layout": 0, "mask": 0, "blend": 0}

    class CountStage:
        def __init__(self, spec, key, fn, fp=None):
            self.spec = spec
            self._key = key
            self._fn = fn
            if fp is not None:
                self.params_fingerprint = fp

        def run(self, inputs, ctx):
            counts[self._key] += 1
            return self._fn(inputs, ctx)

    base = np.full((16, 16, 3), 20, np.uint8)
    top = np.full((16, 16, 3), 220, np.uint8)
    raw = PageRef("raw", "001.png", "001", "fp_r", CropRegion.FULL)
    matched = PageRef("top", "001.png", "001", "fp_t", CropRegion.FULL)
    dec = PairDecision.auto(raw.page_id, matched.page_id, 0.99)
    graph = PipelineGraph([
        CountStage(StageSpec("align.geometry", "1", PipelineStage.ALIGN, ("base_rgb", "top_rgb"), ("aligned_top",)),
                   "align", lambda inp, ctx: {"aligned_top": inp["top_rgb"]}),
        CountStage(StageSpec("layout.detect", "1", PipelineStage.ALIGN, ("base_rgb", "aligned_top"), ("layout_ok",)),
                   "layout", lambda inp, ctx: {"layout_ok": True}, fp=lambda cfg: "layout_fixed"),
        CountStage(StageSpec("mask.coverage", "1", PipelineStage.SEGMENT, ("base_rgb", "layout_ok"), ("mask",)),
                   "mask", lambda inp, ctx: {"mask": np.full((16, 16), 255 if ctx.config.mask.mask_expand_px > 0 else 128, np.uint8)}),
        CountStage(StageSpec("blend.soft_alpha", "1", PipelineStage.BLEND, ("base_rgb", "aligned_top", "mask"), ("layers",)),
                   "blend", lambda inp, ctx: {"layers": PageLayers(inp["base_rgb"], inp["aligned_top"], inp["mask"], None, inp["base_rgb"])}),
    ], initial_inputs=("base_rgb", "top_rgb"))
    runner = SerialPipelineRunner(ConfigV2(), cache=BoundedMemoryCache(max_entries=32))
    out1 = runner.run_page(graph, raw, dec, {"base_rgb": base, "top_rgb": top}, VersionGuard("g", 1, 0), matched_ref=matched)
    assert counts == {"align": 1, "layout": 1, "mask": 1, "blend": 1}
    assert out1.layers.mask[0, 0] == 128

    runner.config = replace(runner.config, mask=replace(runner.config.mask, mask_expand_px=2))
    out2 = runner.run_page(graph, raw, dec, {"base_rgb": base, "top_rgb": top}, VersionGuard("g", 1, 0), matched_ref=matched)
    assert counts == {"align": 1, "layout": 1, "mask": 2, "blend": 2}
    assert out2.reports[0].cache_hit and out2.reports[1].cache_hit
    assert not out2.reports[2].cache_hit and out2.layers.mask[0, 0] == 255

    runner.recompute = "blend.soft_alpha"
    runner.run_page(graph, raw, dec, {"base_rgb": base, "top_rgb": top}, VersionGuard("g", 1, 0), matched_ref=matched)
    assert counts == {"align": 1, "layout": 1, "mask": 2, "blend": 3}

    runner.recompute = "mask.coverage"
    runner.run_page(graph, raw, dec, {"base_rgb": base, "top_rgb": top}, VersionGuard("g", 1, 0), matched_ref=matched)
    assert counts == {"align": 1, "layout": 1, "mask": 3, "blend": 4}

    runner.recompute = "align.geometry"
    runner.run_page(graph, raw, dec, {"base_rgb": base, "top_rgb": top}, VersionGuard("g", 1, 0), matched_ref=matched)
    assert counts == {"align": 2, "layout": 2, "mask": 4, "blend": 5}


def test_thumbnail_cache_eviction_and_safe_clear(tmp_path, qt_app):
    cache_dir = tmp_path / "config" / "cache"
    recovery = tmp_path / "config" / "recovery" / "keep.mrp"
    models = tmp_path / "models" / "keep.onnx"
    for p in (recovery, models):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"precious-user-data")
    thumbs = Thumbnails(cache_dir, limit=256)
    for i in range(40):
        page = PageRef("raw", f"{i:03d}.png", f"{i:03d}", f"fp-{i}", CropRegion.FULL)
        img = thumbs.lookup(page, 32, lambda p, s: QImage(s, s, QImage.Format.Format_RGB888))
        assert not img.isNull()
    with thumbs.open() as db:
        total_bytes = db.execute("SELECT sum(length(png)) FROM thumbnails").fetchone()[0] or 0
        assert total_bytes <= 256
    thumbs.clear()
    with thumbs.open() as db:
        assert db.execute("SELECT count(*) FROM thumbnails").fetchone()[0] == 0
    thumbs.close()
    assert recovery.read_bytes() == b"precious-user-data"
    assert models.read_bytes() == b"precious-user-data"


def test_thumbnail_cache_wal_batched_touches_lossless_and_close(tmp_path, qt_app, monkeypatch):
    from PyQt6.QtGui import QColor

    ticks = iter([1000, 2000])
    monkeypatch.setattr("manga_remake.ui.cache.time_ns", lambda: next(ticks))
    thumbs = Thumbnails(tmp_path / "cache", limit=1 << 20)
    page = PageRef("raw", "001.png", "001", "fp-lossless", CropRegion.FULL)
    decodes = []

    def decode(_p, size):
        decodes.append(size)
        img = QImage(size, size, QImage.Format.Format_RGB888)
        img.fill(QColor(17, 123, 231))
        return img

    first = thumbs.lookup(page, 16, decode)
    assert decodes == [16]
    assert first.pixelColor(5, 5) == QColor(17, 123, 231)

    with thumbs.open() as db:
        mode = db.execute("PRAGMA journal_mode").fetchone()[0]
        idx = db.execute("SELECT name FROM sqlite_master WHERE type='index' AND name='idx_thumbnails_t'").fetchone()
        t0 = db.execute("SELECT t FROM thumbnails").fetchone()[0]
        assert str(mode).lower() == "wal" and idx is not None and t0 == 1000

    hit = thumbs.lookup(page, 16, lambda *_: pytest.fail("Cache hit should not decode"))
    assert hit.pixelColor(5, 5) == QColor(17, 123, 231)
    assert len(thumbs._pending_touches) == 1
    with thumbs.open() as db:
        assert db.execute("SELECT t FROM thumbnails").fetchone()[0] == 1000

    thumbs.close()
    assert thumbs._db is None and thumbs._total_bytes is None and not thumbs._pending_touches
    with thumbs.open() as db:
        assert db.execute("SELECT t FROM thumbnails").fetchone()[0] == 2000
    thumbs.close()


def test_save_as_retires_failed_target_only_for_same_version(doc, tmp_path):
    q = Saves()
    blocked = tmp_path/"blocked.mrp"
    blocked.write_bytes(b"keep")
    try:
        brush(doc)
        q.submit(doc, blocked)
        settle(q)
        assert q.failed and doc.dirty
        q.submit(doc, tmp_path/"new.mrp")
        settle(q)
        assert not q.failed and not doc.dirty and blocked.read_bytes() == b"keep"
        np.testing.assert_array_equal(open_project(q.last_path)[1].mask, doc.mask)
    finally:
        q.pool.shutdown()


def test_redirect_preserves_failed_snapshot_if_target_folder_unwritable(doc, tmp_path):
    bad = tmp_path/"not-a-directory"
    bad.write_bytes(b"invalid")
    q = Saves()
    try:
        brush(doc)
        q.submit(doc, bad/"edit.mrp")
        settle(q)
        key = next(iter(q.failed))
        assert q.failed[key].target == bad/"edit.mrp"
        brush(doc, 60)
        q.redirect(key, tmp_path/"rescue.mrp")
        settle(q)
        assert not q.failed and doc.dirty and doc.saved == 1
        mask = open_project(q.last_path)[1].mask
        assert mask[256, 256] == 255 and mask[60, 60] == 0
    finally:
        q.pool.shutdown()


def test_leave_with_save_as_after_conflict(qt_app, doc, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    win = Window(tmp_path/"prefs.json", tmp_path)
    occupied = tmp_path/"existing.mrp"
    occupied.write_bytes(b"original")
    win.canvas.attach(doc)
    brush(doc)
    win.saves.submit(doc, occupied)
    settle(win.saves)
    from PyQt6.QtWidgets import QFileDialog
    recovery = tmp_path/"rescued.mrp"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(recovery), ""))
    monkeypatch.setattr(QMessageBox, "exec", lambda box: None)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: next(
        b for b in box.buttons() if b.text() in ("另存为", "Save as")))
    assert not win.close()
    settle(win.saves)
    assert win.close()
    assert not win.saves.failed and not doc.dirty and occupied.read_bytes() == b"original"
    np.testing.assert_array_equal(open_project(recovery)[1].mask, doc.mask)
    win.tasks.pool.shutdown(wait=True)
    win.model.pool.shutdown(wait=True)
    win.deleteLater()
    qt_app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_undo_all_edits_clears_dirty_and_preserves_monotonic_version(doc):
    assert not doc.dirty
    brush(doc, 256)
    v1 = doc.version
    assert doc.dirty
    brush(doc, 80)
    v2 = doc.version
    assert v2 > v1 and doc.dirty

    # Undo one stroke: still dirty.
    doc.change(redo=False)
    assert doc.version > v2 and doc.dirty
    # Undo back to initial state: clean again, version keeps increasing.
    doc.change(redo=False)
    v_clean = doc.version
    assert v_clean > v2 and not doc.dirty

    # Redo back to first stroke, confirm save, edit again, then undo back to saved state.
    doc.change(redo=True)
    assert doc.dirty
    saved_ver = doc.version
    doc.confirm(saved_ver)
    assert not doc.dirty

    brush(doc, 120)
    assert doc.dirty
    doc.change(redo=False)
    assert not doc.dirty

    # Undo past saved state -> dirty, then branch with a new edit -> stays dirty.
    doc.change(redo=False)
    assert doc.dirty
    brush(doc, 160)
    assert doc.dirty

    # Async save of an older version followed by undo back to that exact saved state.
    pending_ver = doc.version
    brush(doc, 200)
    assert doc.dirty
    doc.confirm(pending_ver)
    assert doc.dirty
    doc.change(redo=False)
    assert not doc.dirty


def test_document_cow_shares_and_ignores_noop_paint(doc):
    assert doc.mask is doc.auto
    assert doc.composite is doc.layers.flattened
    assert doc._cow is True
    assert doc._buffer_gen == 0

    assert doc.paint((10, 10), (30, 30), 8, 0, hardness=100) == []
    assert doc._cow is True and doc._buffer_gen == 0
    assert doc.mask is doc.auto and doc.composite is doc.layers.flattened

    assert doc.paint((10, 10), (30, 30), 8, 0, hardness=50) == []
    assert doc._cow is True and doc._buffer_gen == 0
    assert doc.mask is doc.auto and doc.composite is doc.layers.flattened

    assert doc.clear_mask() == ()
    assert doc._cow is True and doc._buffer_gen == 0


def test_document_cow_promotes_and_rebinds_canvas_buffers(doc, tmp_path, qt_app):
    from PyQt6.QtGui import QColor
    from manga_remake.editor.canvas import Canvas

    orig_auto = doc.auto.copy()
    orig_flat = doc.layers.flattened.copy()
    canvas = Canvas()
    canvas.attach(doc)
    assert canvas.composite_image().pixelColor(256, 256) == QColor(0, 0, 0)
    assert canvas._ensure_overlay().pixelColor(256, 256).alpha() == 0

    dirty = doc.paint((256, 256), (256, 256), 8, 255)
    assert dirty
    assert doc._cow is False and doc._buffer_gen == 1
    assert doc.mask is not doc.auto
    assert doc.composite is not doc.layers.flattened
    np.testing.assert_array_equal(doc.auto, orig_auto)
    np.testing.assert_array_equal(doc.layers.flattened, orig_flat)

    assert canvas.composite_image().pixelColor(256, 256) == QColor(255, 255, 255)
    assert canvas._ensure_overlay().pixelColor(256, 256).alpha() > 0

    # clear_mask on a fresh non-zero Document also promotes CoW cleanly.
    base = np.zeros((64, 64, 3), np.uint8)
    top = np.full((64, 64, 3), 255, np.uint8)
    raw = tmp_path / "nonzero.png"
    Image.fromarray(base).save(raw)
    page = PageRef("raw", "nonzero.png", "nonzero", digest(raw), path=raw)
    doc2 = Document(PageLayers(base, top, np.full((64, 64), 255, np.uint8), None, top), page)
    assert doc2._cow is True and doc2._buffer_gen == 0
    assert doc2.clear_mask() == ((0, 0),)
    assert doc2._cow is False and doc2._buffer_gen == 1
    assert doc2.mask is not doc2.auto and doc2.composite is not doc2.layers.flattened
    assert int(doc2.auto.min()) == 255
    assert int(doc2.layers.flattened.min()) == 255
    assert not doc2.mask.any() and not doc2.composite.any()


def test_dirty_rects_and_disjoint_sync_result_levels(tmp_path, qt_app):
    from manga_remake.editor.canvas import Canvas, _dirty_rects, build_result_levels

    # 1. Adjacent horizontal tiles merge into one run.
    assert _dirty_rects([(256, 0), (0, 0)], 1024, 1024) == [(0, 0, 512, 256)]
    # 2. Compact 2x2 block collapses to a single union rect.
    assert _dirty_rects([(0, 0), (256, 0), (0, 256), (256, 256)], 1024, 1024) == [(0, 0, 512, 512)]
    # 3. Disjoint diagonal tiles stay separate runs.
    assert _dirty_rects([(0, 0), (768, 768)], 1024, 1024) == [(0, 0, 256, 256), (768, 768, 1024, 1024)]

    # 4. Disjoint _sync_result_levels matches full-image build_result_levels across mipmap levels.
    h, w = 2048, 2048
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([(xx * 3) % 256, (yy * 5) % 256, ((xx + yy) * 2) % 256], axis=-1).astype(np.uint8)
    top = (255 - base).astype(np.uint8)
    raw = tmp_path / "big.png"
    Image.fromarray(base).save(raw)
    page = PageRef("raw", "big.png", "big", digest(raw), path=raw)
    layers = PageLayers(base, top, np.zeros((h, w), np.uint8), None, base)

    doc_inc = Document(layers, page)
    doc_full = Document(layers, page)
    base_levels = build_result_levels(doc_inc.composite, Event())
    assert len(base_levels) == 2
    doc_inc.display_levels = {"result": tuple(img.copy() for img in base_levels)}
    doc_inc._result_levels_version = doc_inc.version

    canvas_inc = Canvas()
    canvas_inc.attach(doc_inc)

    prev_ver = doc_inc.version
    dirty = doc_inc.paint((40, 40), (70, 70), 12, 255) + doc_inc.paint((1900, 1900), (1930, 1930), 12, 255)
    doc_inc.finish()
    doc_full.paint((40, 40), (70, 70), 12, 255)
    doc_full.paint((1900, 1900), (1930, 1930), 12, 255)
    doc_full.finish()

    assert len(_dirty_rects(dirty, w, h)) > 1
    canvas_inc._sync_result_levels(dirty, prev_ver)
    full_levels = build_result_levels(doc_full.composite, Event())

    assert doc_inc._result_levels_version == doc_inc.version
    for lvl_inc, lvl_full in zip(doc_inc.display_levels["result"], full_levels):
        assert lvl_inc == lvl_full


def test_screentone_first_stroke_no_mipmap_tile_seam(tmp_path, qt_app):
    from PyQt6.QtCore import Qt
    from manga_remake.editor.canvas import Canvas, build_result_levels

    h, w = 2880, 2030
    yy, xx = np.mgrid[0:h, 0:w]
    tone = np.where(((xx + yy) % 4) < 2, 0, 255).astype(np.uint8)
    base = np.stack([tone, tone, tone], axis=-1)
    top = np.full((h, w, 3), 255, dtype=np.uint8)
    raw = tmp_path / "tone.png"
    Image.fromarray(base).save(raw)
    page = PageRef("raw", "tone.png", "tone", digest(raw), path=raw)
    doc = Document(PageLayers(base, top, np.zeros((h, w), np.uint8), None, base), page)
    doc.display_levels = {"result": build_result_levels(doc.composite, Event())}
    doc._result_levels_version = doc.version

    canvas = Canvas()
    canvas.resize(600, 800)
    canvas.attach(doc)
    assert canvas._uses_result_mipmap()

    canvas.mousePressEvent(_mouse_event(
        QEvent.Type.MouseButtonPress, (260, 320), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
    ))
    canvas.mouseMoveEvent(_mouse_event(
        QEvent.Type.MouseMove, (340, 420), Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
    ))
    assert canvas._stroke_levels_pending == set()
    frame_img = canvas._frame_layers()[0][0]
    assert frame_img is not canvas._images[0]
    assert any(frame_img is lvl for lvl in doc.display_levels["result"])

    canvas.mouseReleaseEvent(_mouse_event(
        QEvent.Type.MouseButtonRelease, (340, 420), Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
    ))
    expected_levels = build_result_levels(doc.composite, Event())
    assert doc._result_levels_version == doc.version
    assert len(doc.display_levels["result"]) == len(expected_levels)
    for lvl_inc, lvl_exp in zip(doc.display_levels["result"], expected_levels):
        a = np.frombuffer(lvl_inc.constBits().asarray(lvl_inc.sizeInBytes()), dtype=np.uint8)
        b = np.frombuffer(lvl_exp.constBits().asarray(lvl_exp.sizeInBytes()), dtype=np.uint8)
        assert int(np.max(np.abs(a.astype(np.int16) - b.astype(np.int16)))) <= 2


def _mouse_event(kind, pos, button, buttons):
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtGui import QMouseEvent

    pt = QPointF(pos[0], pos[1])
    return QMouseEvent(kind, pt, pt, button, buttons, Qt.KeyboardModifier.NoModifier)


def test_canvas_focus_out_finalizes_stroke_and_blocks_hover_paint(doc, qt_app):
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QFocusEvent
    from manga_remake.editor.canvas import Canvas

    canvas = Canvas()
    canvas.resize(525, 515)
    canvas.attach(doc)
    edited_calls = []
    canvas.edited.connect(lambda: edited_calls.append(1))

    canvas.mousePressEvent(_mouse_event(
        QEvent.Type.MouseButtonPress, (100, 100), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
    ))
    assert canvas.pen is not None and bool(doc.before)

    qt_app.sendEvent(canvas, QFocusEvent(QEvent.Type.FocusOut))
    assert canvas.pen is None
    assert canvas._stroke_button is None
    assert doc.before == {}
    assert len(edited_calls) == 1

    mask_snap = doc.mask.copy()
    ver = doc.version
    canvas.mouseMoveEvent(_mouse_event(
        QEvent.Type.MouseMove, (300, 300), Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
    ))
    np.testing.assert_array_equal(doc.mask, mask_snap)
    assert doc.version == ver


@pytest.mark.parametrize("event_type", [QEvent.Type.WindowDeactivate, QEvent.Type.UngrabMouse])
def test_canvas_window_deactivate_and_ungrab_finalize_stroke(doc, qt_app, event_type):
    from PyQt6.QtCore import Qt
    from manga_remake.editor.canvas import Canvas

    canvas = Canvas()
    canvas.resize(525, 515)
    canvas.attach(doc)

    canvas.mousePressEvent(_mouse_event(
        QEvent.Type.MouseButtonPress, (120, 120), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
    ))
    assert canvas.pen is not None and bool(doc.before)

    qt_app.sendEvent(canvas, QEvent(event_type))
    assert canvas.pen is None
    assert doc.before == {}

    mask_snap = doc.mask.copy()
    ver = doc.version
    canvas.mouseMoveEvent(_mouse_event(
        QEvent.Type.MouseMove, (320, 320), Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
    ))
    np.testing.assert_array_equal(doc.mask, mask_snap)
    assert doc.version == ver


def test_canvas_hover_move_without_button_finalizes_dangling_stroke(doc, qt_app):
    from PyQt6.QtCore import Qt
    from manga_remake.editor.canvas import Canvas

    canvas = Canvas()
    canvas.resize(525, 515)
    canvas.attach(doc)
    edited_calls = []
    canvas.edited.connect(lambda: edited_calls.append(1))

    canvas.mousePressEvent(_mouse_event(
        QEvent.Type.MouseButtonPress, (100, 100), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
    ))
    assert canvas.pen is not None and bool(doc.before)
    assert doc.mask[100, 100] == 255

    # Missed mouseReleaseEvent: next hover MouseMove has NoButton held.
    canvas.mouseMoveEvent(_mouse_event(
        QEvent.Type.MouseMove, (350, 350), Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
    ))
    assert canvas.pen is None
    assert canvas._stroke_button is None
    assert doc.before == {}
    assert len(edited_calls) == 1
    assert doc.mask[350, 350] == 0


def test_reference_canvas_focus_out_and_hover_clears_drag(doc, qt_app):
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QFocusEvent
    from manga_remake.editor.canvas import ReferenceCanvas

    ref = ReferenceCanvas()
    ref.resize(525, 515)
    ref.attach(doc)

    ref.mousePressEvent(_mouse_event(
        QEvent.Type.MouseButtonPress, (100, 100), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
    ))
    assert ref.drag is not None
    qt_app.sendEvent(ref, QFocusEvent(QEvent.Type.FocusOut))
    assert ref.drag is None
    before_offset = ref.offset
    ref.mouseMoveEvent(_mouse_event(
        QEvent.Type.MouseMove, (220, 220), Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
    ))
    assert ref.offset == before_offset

    # Missed mouseReleaseEvent followed by NoButton hover move.
    ref.mousePressEvent(_mouse_event(
        QEvent.Type.MouseButtonPress, (100, 100), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
    ))
    assert ref.drag is not None
    ref.mouseMoveEvent(_mouse_event(
        QEvent.Type.MouseMove, (240, 240), Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
    ))
    assert ref.drag is None
    assert ref.offset == before_offset
