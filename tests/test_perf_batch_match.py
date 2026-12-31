"""Focused unit tests for matching, storage, and async render/write pipeline optimizations."""

from __future__ import annotations

from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from manga_remake.application import batch
from manga_remake.application.flow import Flow
from manga_remake.application.workflow import Workspace
from manga_remake.domain.config import AlgorithmId, ConfigV2
from manga_remake.domain.errors import EngineError, ErrorCode, PipelineStage
from manga_remake.domain.types import PageBusinessStatus, PageLayers, PageOutcome, VersionGuard
from manga_remake.engines.match import MatchEngine, load_rgb, scan_pages
from manga_remake.inference.preprocess import preprocess_imagenet_letterbox_rgb
from manga_remake.pipeline.stage import CancelToken
from manga_remake.storage import files


def _save_rgb(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def test_scan_pages_parallel_ordering_cover_and_input_changed(tmp_path):
    names = ["10.png", "2.png", "01.png", "03.png", "11.png"]
    for idx, name in enumerate(names):
        w = 24 if idx == 0 else 16
        arr = np.full((12, w, 3), idx * 30 + 10, dtype=np.uint8)
        _save_rgb(tmp_path / name, arr)

    # First sorted file is 01.png (w=16, h=12 -> wide); preserve_single_cover keeps it unsplit.
    pages = scan_pages(tmp_path, "raw", split_spreads=True, preserve_single_cover=True)
    stems = [p.display_name for p in pages]
    assert stems == ["01", "2_1", "2_2", "03_1", "03_2", "10_1", "10_2", "11_1", "11_2"]

    token = CancelToken()
    token.cancel()
    with pytest.raises(EngineError) as exc_cancel:
        scan_pages(tmp_path, "raw", cancel_token=token)
    assert exc_cancel.value.code == ErrorCode.CANCELLED

    # Mutating a scanned file triggers INPUT_CHANGED on load_rgb.
    _save_rgb(pages[0].path, np.full((12, 16, 3), 250, dtype=np.uint8))
    with pytest.raises(EngineError) as exc_changed:
        load_rgb(pages[0])
    assert exc_changed.value.code == ErrorCode.INPUT_CHANGED


def test_preprocess_imagenet_letterbox_parallel_bit_exact():
    rng = np.random.default_rng(7)
    imgs = [
        rng.integers(0, 256, (17, 31, 3), dtype=np.uint8),
        rng.integers(0, 256, (40, 19, 3), dtype=np.uint8),
        rng.integers(0, 256, (25, 25, 3), dtype=np.uint8),
        rng.integers(0, 256, (13, 29, 3), dtype=np.uint8),
    ]
    batched = preprocess_imagenet_letterbox_rgb(imgs, size=64)
    serial = np.concatenate([preprocess_imagenet_letterbox_rgb([im], size=64) for im in imgs], axis=0)
    assert np.array_equal(batched, serial)


class _DeterministicManager:
    def get_session(self, name):
        return SimpleNamespace(key=(name, "w", "cpu", "fp32"), actual_device="cpu")

    def run_batch(self, name, tensor, cancel_token=None):
        if cancel_token:
            cancel_token.check_cancelled(PipelineStage.MATCH)
        # Deterministic embedding derived from tensor channel sums.
        sums = tensor.reshape(len(tensor), 3, -1).sum(axis=2, dtype=np.float32)
        emb = np.zeros((len(tensor), 16), dtype=np.float32)
        emb[:, :3] = sums
        emb[:, 3] = np.arange(1, len(tensor) + 1, dtype=np.float32)
        return {"embedding": emb}


def test_match_engine_multibatch_prefetch_exact_and_cancel(tmp_path):
    raw_dir, top_dir = tmp_path / "raw", tmp_path / "top"
    rng = np.random.default_rng(11)
    for i in range(5):
        _save_rgb(raw_dir / f"{i:02d}.png", rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))
        _save_rgb(top_dir / f"{i:02d}.png", rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))
    raw = scan_pages(raw_dir, "raw", split_spreads=False)
    top = scan_pages(top_dir, "top", split_spreads=False)

    mgr = _DeterministicManager()
    serial_engine = MatchEngine(mgr, batch_size=32)
    prefetch_engine = MatchEngine(mgr, batch_size=3)

    s_scores = serial_engine.similarity(raw, top, AlgorithmId.MATCHER_RESNET50)
    p_scores = prefetch_engine.similarity(raw, top, AlgorithmId.MATCHER_RESNET50)
    assert np.allclose(s_scores, p_scores, atol=1e-6)
    assert prefetch_engine.extracted == 10

    # Cancel during second batch raises CANCELLED cleanly without leaking threads.
    token = CancelToken()

    class _CancelOnSecondBatch(_DeterministicManager):
        def __init__(self):
            self.calls = 0

        def run_batch(self, name, tensor, cancel_token=None):
            self.calls += 1
            if self.calls == 2:
                token.cancel()
            return super().run_batch(name, tensor, cancel_token=cancel_token)

    cancel_engine = MatchEngine(_CancelOnSecondBatch(), batch_size=3)
    with pytest.raises(EngineError) as exc:
        cancel_engine.similarity(raw, top, AlgorithmId.MATCHER_RESNET50, token=token)
    assert exc.value.code == ErrorCode.CANCELLED


def test_project_bytes_parallel_fast_png_zero_diff(tmp_path):
    rng = np.random.default_rng(3)
    base = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
    top = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
    mask = rng.integers(0, 256, (24, 32), dtype=np.uint8)
    review = rng.integers(0, 256, (24, 32), dtype=np.uint8)
    raw_path = tmp_path / "page.png"
    _save_rgb(raw_path, base)
    raw = scan_pages(tmp_path, "raw", split_spreads=False)[0]

    for rev in (None, review):
        layers = PageLayers(base, top, mask, rev, top)
        blob = files.project_bytes(layers, raw)
        out_path = tmp_path / ("with_rev.mrp" if rev is not None else "no_rev.mrp")
        files.atomic(out_path, blob)
        _, reopened = files.open_project(out_path)
        assert np.array_equal(reopened.base, base)
        assert np.array_equal(reopened.top, top)
        assert np.array_equal(reopened.mask, mask)
        if rev is not None:
            assert np.array_equal(reopened.review_text, rev)
        else:
            assert reopened.review_text is None


def test_flow_true_async_overlap_callbacks_and_fault_isolation(tmp_path, monkeypatch):
    raw_dir, top_dir, out_dir = tmp_path / "raw", tmp_path / "top", tmp_path / "out"
    for i in range(3):
        arr = np.full((16, 16, 3), 20 + i * 40, dtype=np.uint8)
        _save_rgb(raw_dir / f"{i:02d}.png", arr)
        _save_rgb(top_dir / f"{i:02d}.png", arr + 10)

    work = Workspace(ConfigV2(), tmp_path)
    pairs, _ = work.match(raw_dir, top_dir, "name")
    jobs = batch.preflight(work, pairs, out_dir)

    commit0_started = Event()
    allow_commit0_finish = Event()
    overlap_proven = False
    real_commit = batch.commit

    from manga_remake.application import flow as flow_mod

    def gated_commit(job, artifacts, token):
        if job.pair.raw.display_name == "00":
            commit0_started.set()
            assert allow_commit0_finish.wait(5), "page 1 render did not unblock page 0 commit"
        return real_commit(job, artifacts, token)

    monkeypatch.setattr(flow_mod, "commit", gated_commit)

    def fake_render_inputs(pair, cancel, inputs):
        nonlocal overlap_proven
        if pair.raw.display_name == "01":
            # Page 1 render MUST start while page 0 commit is blocked inside writer thread.
            assert commit0_started.wait(5), "page 0 commit did not overlap with page 1 render"
            overlap_proven = True
            allow_commit0_finish.set()
        base = inputs["base_rgb"]
        mask = np.full(base.shape[:2], 255, dtype=np.uint8)
        layers = PageLayers(base, inputs["top_rgb"], mask, None, inputs["top_rgb"])
        return PageOutcome(pair.raw.page_id, PageBusinessStatus.COMPLETED, VersionGuard("t", 1, 0), (), layers)

    work.render_inputs = fake_render_inputs
    done_events = []
    res = Flow().run(
        work,
        jobs,
        "fail",
        CancelToken(),
        lambda *a: None,
        on_page_done=lambda job, row: done_events.append((job.pair.raw.display_name, row["status"])),
    )

    assert overlap_proven is True
    assert res["ok"] is True
    assert res["summary"]["processed"] == 3
    assert done_events == [("00", "completed"), ("01", "completed"), ("02", "completed")]

    # Fault on page 0 write must not abort page 1; cancellation stops remaining pages cleanly.
    out_dir2 = tmp_path / "out2"
    jobs2 = batch.preflight(work, pairs, out_dir2)

    def fail_page0_commit(job, artifacts, token):
        if job.pair.raw.display_name == "00":
            raise OSError("disk full on page 0")
        return real_commit(job, artifacts, token)

    monkeypatch.setattr(flow_mod, "commit", fail_page0_commit)
    done_events2 = []
    res2 = Flow().run(
        work,
        jobs2,
        "fail",
        CancelToken(),
        lambda *a: None,
        on_page_done=lambda job, row: done_events2.append((job.pair.raw.display_name, row["status"])),
    )
    assert res2["ok"] is False
    assert [r["status"] for r in res2["rows"]] == ["failed", "completed", "completed"]
    assert done_events2 == [("00", "failed"), ("01", "completed"), ("02", "completed")]


def test_flow_cancel_and_mixed_reused_callbacks(tmp_path):
    raw_dir, top_dir, out_dir = tmp_path / "raw", tmp_path / "top", tmp_path / "out"
    for i in range(3):
        arr = np.full((16, 16, 3), 30 + i * 20, dtype=np.uint8)
        _save_rgb(raw_dir / f"{i:02d}.png", arr)
        _save_rgb(top_dir / f"{i:02d}.png", arr + 5)

    work = Workspace(ConfigV2(), tmp_path)

    def ok_render(pair, cancel, inputs):
        base = inputs["base_rgb"]
        mask = np.full(base.shape[:2], 255, dtype=np.uint8)
        layers = PageLayers(base, inputs["top_rgb"], mask, None, inputs["top_rgb"])
        return PageOutcome(pair.raw.page_id, PageBusinessStatus.COMPLETED, VersionGuard("t", 1, 0), (), layers)

    work.render_inputs = ok_render
    pairs, _ = work.match(raw_dir, top_dir, "name")
    # Pre-render only page 00 so page 00 becomes "reused" while 01, 02 are "ready".
    jobs_first = batch.preflight(work, pairs[:1], out_dir)
    assert Flow().run(work, jobs_first, "fail", CancelToken(), lambda *a: None)["ok"]

    token = CancelToken()

    def cancel_on_01(pair, cancel, inputs):
        if pair.raw.display_name == "01":
            token.cancel()
        cancel.check_cancelled(PipelineStage.ALIGN)
        return ok_render(pair, cancel, inputs)

    work.render_inputs = cancel_on_01
    jobs_mixed = batch.preflight(work, pairs, out_dir)
    assert [j.status for j in jobs_mixed] == ["reused", "ready", "ready"]
    done = []
    res = Flow().run(
        work,
        jobs_mixed,
        "fail",
        token,
        lambda *a: None,
        on_page_done=lambda job, row: done.append((job.pair.raw.display_name, row["status"])),
    )
    assert [r["status"] for r in res["rows"]] == ["reused", "cancelled", "cancelled"]
    assert res["summary"]["reused"] == 1 and res["summary"]["cancelled"] == 2
    assert done == [("00", "reused"), ("01", "cancelled"), ("02", "cancelled")]

