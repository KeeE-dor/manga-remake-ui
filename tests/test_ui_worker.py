"""Tests for the isolated inference worker subprocess (SharedMemory, cancel, crash recovery)."""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from multiprocessing import AuthenticationError
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import socket
import struct
import sys
import threading
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from manga_remake.application.workflow import Pair, Workspace
from manga_remake.domain.config import AlgorithmId, ConfigV2
from manga_remake.domain.errors import EngineError, ErrorCode, PipelineStage
from manga_remake.domain.types import MatchStatus, PageLayers, PageOutcome, PairDecision
from manga_remake.engines.match import scan_pages
from manga_remake.pipeline import CancelToken
from manga_remake.ui.model import Pairs, Tasks
from manga_remake.ui.pair_scores import PairScores
from conftest import wait_for
from manga_remake.ui.worker_proc import (
    RemoteWorkspace,
    WorkerProcessClient,
    _WorkerServer,
    _attach_stderr_log,
    _authenticate,
    _pack_arrays,
    _pack_layers,
    _read_frame,
    _release_owned,
    _unpack_layers,
)


def test_shared_memory_layers_roundtrip_pixel_exact():
    rng = np.random.default_rng(7)
    base = rng.integers(0, 256, size=(64, 48, 3), dtype=np.uint8)
    top = rng.integers(0, 256, size=(64, 48, 3), dtype=np.uint8)
    mask = rng.integers(0, 256, size=(64, 48), dtype=np.uint8)
    review = rng.integers(0, 256, size=(64, 48), dtype=np.uint8)
    flat = rng.integers(0, 256, size=(64, 48, 3), dtype=np.uint8)
    layers = PageLayers(base, top, mask, review, flat, edit_version=3)

    packed, shm = _pack_layers(layers)
    assert shm is not None
    try:
        restored = _unpack_layers(packed)
    finally:
        _release_owned(shm)
    np.testing.assert_array_equal(restored.base, base)
    np.testing.assert_array_equal(restored.top, top)
    np.testing.assert_array_equal(restored.mask, mask)
    np.testing.assert_array_equal(restored.review_text, review)
    np.testing.assert_array_equal(restored.flattened, flat)
    assert restored.edit_version == 3


def test_worker_spawn_ping_crash_recovery_and_clean_close(tmp_path):
    client = WorkerProcessClient(tmp_path)
    try:
        first = client.request({"cmd": "ping"})
        pid1 = first["pid"]
        assert pid1 != os.getpid()
        assert client.alive and client.spawn_count == 1

        # Simulate sudden worker crash (kill process directly)
        client._proc.kill()
        client._proc.join(timeout=3.0)

        # Next request detects dead pipe or spawns cleanly; force a mid-pipe crash check
        # First respawn and kill mid-request to verify EngineError recovery
        second = client.request({"cmd": "ping"})
        pid2 = second["pid"]
        assert pid2 != pid1 and client.spawn_count == 2

        # Trigger mid-flight crash by killing worker from a helper thread right after sending bad/slow cmd
        # Here we close stdin externally? No, kill directly while reading on a real manual render or match:
        raw_dir = tmp_path / "raw"
        top_dir = tmp_path / "top"
        raw_dir.mkdir()
        top_dir.mkdir()
        raw_img = raw_dir / "001.png"
        top_img = top_dir / "001.png"
        Image.new("RGB", (64, 64), (120, 130, 140)).save(raw_img)
        Image.new("RGB", (64, 64), (200, 180, 160)).save(top_img)

        # Kill worker right before sending so the in-flight request deterministically sees a dead pipe
        proc_to_kill = client._proc
        orig_send = client._send

        def kill_before_send(msg):
            proc_to_kill.kill()
            proc_to_kill.join(timeout=3.0)
            orig_send(msg)

        client._send = kill_before_send
        try:
            with pytest.raises(EngineError) as exc_info:
                client.request({"cmd": "ping"})
            assert exc_info.value.code == ErrorCode.EXTERNAL_TOOL_FAILED
            assert not client.alive
        finally:
            client._send = orig_send

        # Automatic respawn on the very next call!
        third = client.request({"cmd": "ping"})
        assert third["pid"] not in (pid1, pid2)
        assert client.alive and client.spawn_count == 3
    finally:
        client.close()
        assert not client.alive


def test_remote_workspace_render_errors_and_cancel(tmp_path):
    raw_dir, top_dir = tmp_path / "raw", tmp_path / "top"
    raw_dir.mkdir()
    top_dir.mkdir()
    cfg = ConfigV2()
    cfg = replace(
        cfg,
        align=replace(cfg.align, algorithm_id=AlgorithmId.ALIGN_DIRECT_RESIZE),
        mask=replace(cfg.mask, manual_mode=True, roma_refine=False),
        resource=replace(cfg.resource, use_gpu_directml=False),
    )
    work, local = RemoteWorkspace(cfg, tmp_path), Workspace(cfg, tmp_path)
    try:
        # Business error keeps worker alive without respawn.
        pid = work._client.request({"cmd": "ping"})["pid"]
        with pytest.raises(ValueError, match="目录中未找到可用图像"):
            work.match(raw_dir, top_dir, "model")
        assert work._client.pid == pid

        Image.new("RGB", (96, 80), (40, 60, 80)).save(raw_dir / "001.png")
        Image.new("RGB", (96, 80), (200, 210, 220)).save(top_dir / "001.png")
        pairs, candidates = work.match(raw_dir, top_dir, "name")
        assert len(pairs) == 1 and len(candidates) == 1

        # Pre-cancelled token rejects cleanly without hanging.
        cancelled = CancelToken()
        cancelled.cancel()
        with pytest.raises(EngineError) as exc_info:
            work.render(pairs[0], cancelled)
        assert exc_info.value.code == ErrorCode.CANCELLED

        # Subprocess render_inputs preserves exact PageOutcome & layers via SharedMemory.
        progress_events = []
        work.runner.progress = lambda stage, i=None, total=None: progress_events.append(stage)
        inputs = dict(base_rgb=np.full((80, 96, 3), 123, np.uint8),
                      top_rgb=np.full((80, 96, 3), 100, np.uint8))
        expected = local.render_inputs(pairs[0], CancelToken(), inputs)
        result = work.render_inputs(pairs[0], CancelToken(), inputs)
        assert isinstance(result, PageOutcome) and progress_events
        assert result.page_id == expected.page_id and result.status == expected.status
        assert result.layers.reports == result.reports and result.reports
        for name in ("base", "top", "mask", "flattened"):
            np.testing.assert_array_equal(getattr(result.layers, name), getattr(expected.layers, name))
        assert work._client.pid == pid
    finally:
        work.close()
        local.close()


def test_wrong_handshake_key_never_decodes_objects(monkeypatch):
    monkeypatch.setattr("manga_remake.ui.worker_proc.pickle.loads",
                        lambda *_: pytest.fail("Handshake decoded an object"))
    a, b = socket.socketpair()
    with a, b, ThreadPoolExecutor(1) as pool:
        a.settimeout(3)
        b.settimeout(3)
        peer = pool.submit(_authenticate, b, os.urandom(32), parent=False)
        with pytest.raises(AuthenticationError):
            _authenticate(a, os.urandom(32), parent=True)
        with pytest.raises(AuthenticationError):
            peer.result(timeout=4)


def test_cancel_before_dispatch_skips_only_the_requested_job(monkeypatch):
    server = _WorkerServer(None)
    replies = []
    monkeypatch.setattr(server, "_send", replies.append)
    for i in (1, 2):
        server._enqueue({"cmd": "ping", "req_id": i})
    server._cancel_current(1)
    for _ in range(2):
        server._handle_job(server._jobs.get_nowait())
    assert replies[0]["error"]["code"] == ErrorCode.CANCELLED
    assert replies[1]["ok"] and not server._tokens


def test_cancel_running_job_without_progress_or_gui_socket_io(tmp_path, monkeypatch):
    # Exercise the actual request, reader and dispatch paths with a controlled slow stage.
    entered = threading.Event()
    sender_threads = []
    tasks = Tasks(tmp_path, worker_mode="process")
    tasks.work = RemoteWorkspace(ConfigV2(), tmp_path)
    client = tasks.work._client
    a, b = socket.socketpair()
    server = _WorkerServer(b)
    client._sock = a
    monkeypatch.setattr(client, "ensure_started", lambda: a)
    send = client._send

    def record(msg):
        sender_threads.append(threading.get_ident())
        send(msg)

    def slow(req, req_id, token):
        entered.set()
        deadline = monotonic() + 4
        while not token.is_cancelled() and monotonic() < deadline:
            sleep(0.005)
        return token.is_cancelled()

    monkeypatch.setattr(client, "_send", record)
    monkeypatch.setattr(server, "_dispatch", slow)
    with a, b, ThreadPoolExecutor(1) as pool:
        serving = pool.submit(server.serve)
        try:
            def run(work, token, notify):
                return client.request({"cmd": "ping"}, token=token)

            assert tasks.submit("preview", ConfigV2(), run, None)
            assert entered.wait(3)
            tasks.cancel()
            assert tasks.current[1].result(timeout=5) is True
            assert len(sender_threads) == 2
            assert threading.get_ident() not in sender_threads
        finally:
            client._send({"cmd": "shutdown"})
            tasks.close()
            tasks.pool.shutdown(wait=True)
            serving.result(timeout=5)


def test_remote_workspace_use_cache_flag_and_restore(tmp_path, monkeypatch):
    from manga_remake.pipeline.cache import BoundedMemoryCache, NoopCache

    raw_dir, top_dir = tmp_path / "raw", tmp_path / "top"
    raw_dir.mkdir()
    top_dir.mkdir()
    Image.new("RGB", (64, 64), (40, 60, 80)).save(raw_dir / "001.png")
    Image.new("RGB", (64, 64), (200, 210, 220)).save(top_dir / "001.png")

    cfg = ConfigV2()
    cfg = replace(
        cfg,
        align=replace(cfg.align, algorithm_id=AlgorithmId.ALIGN_DIRECT_RESIZE),
        mask=replace(cfg.mask, manual_mode=True, roma_refine=False),
        resource=replace(cfg.resource, use_gpu_directml=False),
    )
    work = RemoteWorkspace(cfg, tmp_path)
    try:
        pairs, _ = work.match(raw_dir, top_dir, "name")
        inputs = dict(
            base_rgb=np.full((64, 64, 3), 120, np.uint8),
            top_rgb=np.full((64, 64, 3), 100, np.uint8),
        )
        seen_flags = []
        orig_request = work._client.request

        def spy_request(payload, **kwargs):
            if payload.get("cmd") in ("render", "render_inputs"):
                seen_flags.append((payload["cmd"], payload.get("use_cache")))
            return orig_request(payload, **kwargs)

        monkeypatch.setattr(work._client, "request", spy_request)

        # Default BoundedMemoryCache passes use_cache=True; second render_inputs hits worker cache.
        out1 = work.render_inputs(pairs[0], CancelToken(), inputs)
        out2 = work.render_inputs(pairs[0], CancelToken(), inputs)
        assert not any(r.cache_hit for r in out1.reports)
        assert out2.reports[0].cache_hit and sum(r.cache_hit for r in out2.reports) >= 4

        # Switching to NoopCache passes use_cache=False, skips worker cache, and restores worker's BoundedMemoryCache.
        work.runner.cache = NoopCache()
        out3 = work.render_inputs(pairs[0], CancelToken(), inputs)
        out4 = work.render(pairs[0], CancelToken())
        assert not any(r.cache_hit for r in out3.reports)
        assert not any(r.cache_hit for r in out4.reports)

        work.runner.cache = BoundedMemoryCache()
        out5 = work.render_inputs(pairs[0], CancelToken(), inputs)
        assert out5.reports[0].cache_hit and sum(r.cache_hit for r in out5.reports) >= 4
        assert seen_flags == [
            ("render_inputs", True),
            ("render_inputs", True),
            ("render_inputs", False),
            ("render", False),
            ("render_inputs", True),
        ]
    finally:
        work.close()


def _wedged_worker_entry(port, token, trusted=(), models=None, stderr_log_path=None):
    if stderr_log_path is not None:
        _attach_stderr_log(stderr_log_path)
    with socket.create_connection(("127.0.0.1", port), timeout=15.0) as sock:
        _authenticate(sock, token, parent=False)
        _read_frame(sock)
        # Deliberately ignore incoming cancel frames and sleep past cancel_timeout_sec.
        sleep(10.0)


def _crashing_stderr_worker_entry(port, token, trusted=(), models=None, stderr_log_path=None):
    _, _, stream = _attach_stderr_log(stderr_log_path) if stderr_log_path else (None, None, None)
    with socket.create_connection(("127.0.0.1", port), timeout=15.0) as sock:
        _authenticate(sock, token, parent=False)
        _read_frame(sock)
        sys.stderr.write("py-stderr-crash-line\n")
        sys.stderr.flush()
        os.write(2, b"native-fd2-crash-line\n")
        if stream is not None:
            stream.flush()
        os._exit(7)


def test_pack_arrays_releases_shm_on_midpack_error(monkeypatch):
    import manga_remake.ui.worker_proc as wp

    created = []
    orig_shm = wp.SharedMemory
    orig_frombuffer = wp.np.frombuffer

    class TrackedSharedMemory(orig_shm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.unlinked = False
            self.closed = False
            created.append(self)

        def unlink(self):
            self.unlinked = True
            super().unlink()

        def close(self):
            self.closed = True
            super().close()

    calls = 0

    def fail_on_second(buf, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("mid-pack copy failure")
        return orig_frombuffer(buf, *args, **kwargs)

    monkeypatch.setattr(wp, "SharedMemory", TrackedSharedMemory)
    monkeypatch.setattr(wp.np, "frombuffer", fail_on_second)

    with pytest.raises(RuntimeError, match="mid-pack copy failure"):
        _pack_arrays({
            "first": np.zeros((4, 4), dtype=np.uint8),
            "second": np.ones((4, 4), dtype=np.uint8),
        })

    assert len(created) == 1
    assert created[0].unlinked and created[0].closed
    with pytest.raises(FileNotFoundError):
        SharedMemory(name=created[0].name, create=False)


def test_vram_stats_and_request_if_idle_nonblocking_when_busy(tmp_path, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    work = RemoteWorkspace(ConfigV2(), tmp_path)
    client = work._client
    a, b = socket.socketpair()
    server = _WorkerServer(b)

    class _FakeAliveProc:
        pid = 99999

        def is_alive(self):
            return True

    client._proc = _FakeAliveProc()
    client._sock = a
    monkeypatch.setattr(client, "ensure_started", lambda: a)

    def slow_dispatch(req, req_id, token):
        if req["cmd"] == "render":
            entered.set()
            assert release.wait(timeout=5.0)
            return {"ok": True}
        if req["cmd"] == "vram":
            return {"pid": 99999, "cuda_used_mb": 12.5}
        return {"pid": 99999}

    monkeypatch.setattr(server, "_dispatch", slow_dispatch)

    with a, b, ThreadPoolExecutor(2) as pool:
        serving = pool.submit(server.serve)
        try:
            idle_vram = work.vram_stats()
            assert idle_vram == {"pid": 99999, "cuda_used_mb": 12.5}

            inflight = pool.submit(client.request, {"cmd": "render"})
            assert entered.wait(timeout=3.0)

            t0 = monotonic()
            assert client.request_if_idle({"cmd": "vram"}) is None
            assert work.vram_stats() == {}
            assert monotonic() - t0 < 0.2

            release.set()
            assert inflight.result(timeout=5.0) == {"ok": True}
            assert work.vram_stats() == {"pid": 99999, "cuda_used_mb": 12.5}
        finally:
            client._send({"cmd": "shutdown"})
            client._proc = None
            client._sock = None
            serving.result(timeout=5.0)


def test_cancel_timeout_kills_wedged_worker_and_respawns(tmp_path, monkeypatch):
    import manga_remake.ui.worker_proc as wp

    real_serve = wp.serve_socket
    monkeypatch.setattr(wp, "serve_socket", _wedged_worker_entry)

    client = WorkerProcessClient(tmp_path, cancel_timeout_sec=0.25)
    try:
        client.ensure_started()
        old_pid = client.pid
        assert old_pid is not None
        token = CancelToken()
        timer = threading.Timer(0.05, token.cancel)
        timer.start()
        try:
            t0 = monotonic()
            with pytest.raises(EngineError) as exc_info:
                client.request({"cmd": "ping"}, token=token)
            elapsed = monotonic() - t0
        finally:
            timer.cancel()

        assert exc_info.value.code == ErrorCode.CANCELLED
        assert elapsed < 3.0
        assert not client.alive
        assert client._req_seq == 0

        # Restore real worker entrypoint and verify clean respawn on next ping.
        monkeypatch.setattr(wp, "serve_socket", real_serve)
        res = client.request({"cmd": "ping"})
        assert res["pid"] not in (os.getpid(), old_pid)
        assert client.alive and client.spawn_count == 2
        assert client._req_seq == 1
    finally:
        client.close()


def test_worker_crash_captures_stderr_and_cleans_temp_log(tmp_path, monkeypatch):
    import manga_remake.ui.worker_proc as wp

    real_serve = wp.serve_socket
    monkeypatch.setattr(wp, "serve_socket", _crashing_stderr_worker_entry)

    client = WorkerProcessClient(tmp_path)
    try:
        client.ensure_started()
        crashed_log = client._stderr_log
        assert crashed_log is not None and crashed_log.exists()
        with pytest.raises(EngineError) as exc_info:
            client.request({"cmd": "ping"})
        assert exc_info.value.code == ErrorCode.EXTERNAL_TOOL_FAILED
        assert "py-stderr-crash-line" in client.last_stderr_tail
        assert "native-fd2-crash-line" in client.last_stderr_tail
        assert client._stderr_log is None
        assert not crashed_log.exists()

        # Verify normal worker close also unlinks its per-spawn temp log file.
        monkeypatch.setattr(wp, "serve_socket", real_serve)
        assert client.request({"cmd": "ping"})["pid"] != os.getpid()
        log_path = client._stderr_log
        assert log_path is not None and log_path.exists()
        client.close()
        assert not log_path.exists()
        assert client._stderr_log is None
    finally:
        client.close()


def test_tasks_close_returns_promptly_when_worker_midflight(tmp_path, monkeypatch):
    import manga_remake.ui.worker_proc as wp

    monkeypatch.setattr(wp, "serve_socket", _wedged_worker_entry)
    tasks = Tasks(tmp_path, worker_mode="process")
    started = threading.Event()

    def run(work, token, notify):
        work._client.ensure_started()
        orig_send = work._client._send

        def mark_sent(msg):
            orig_send(msg)
            started.set()

        work._client._send = mark_sent
        return work._client.request({"cmd": "ping"}, token=token)

    assert tasks.submit("preview", ConfigV2(), run, None)
    assert started.wait(timeout=5.0)

    t0 = monotonic()
    tasks.close()
    elapsed = monotonic() - t0

    assert elapsed < 2.5
    assert tasks.work is None


def _fake_onnx_score_worker_entry(port, token, trusted=(), models=None, stderr_log_path=None):
    import manga_remake.ui.worker_proc as wp

    class _FakeScoreManager:
        def get_session(self, model):
            return SimpleNamespace(actual_device="cpu", key=(model, "fake", "cpu", "fp32"))

        def run_batch(self, model, tensor, cancel_token=None):
            means = tensor.mean(axis=(2, 3)).astype(np.float32)
            emb = np.zeros((len(tensor), 2048), dtype=np.float32)
            emb[:, :3] = means + 1.0
            return {"embedding": emb}

    fake_mgr = _FakeScoreManager()
    Workspace.sessions = lambda self: fake_mgr
    wp.serve_socket(port, token, trusted, models, stderr_log_path)


def test_remote_workspace_score_pairs_runs_in_worker_process(tmp_path, monkeypatch):
    import manga_remake.ui.worker_proc as wp

    monkeypatch.setattr(wp, "serve_socket", _fake_onnx_score_worker_entry)
    raw_dir, top_dir, cache_dir = tmp_path / "raw", tmp_path / "top", tmp_path / "cache"
    raw_dir.mkdir()
    top_dir.mkdir()
    for i, (raw_rgb, top_rgb) in enumerate((((20, 40, 60), (25, 45, 65)), ((200, 100, 50), (190, 110, 55)))):
        Image.new("RGB", (64, 64), raw_rgb).save(raw_dir / f"{i:03d}.png")
        Image.new("RGB", (64, 64), top_rgb).save(top_dir / f"{i:03d}.png")

    raws = scan_pages(raw_dir, "raw")
    tops = scan_pages(top_dir, "top")
    cfg = ConfigV2()
    cfg = replace(cfg, resource=replace(cfg.resource, use_gpu_directml=False))
    work = RemoteWorkspace(cfg, tmp_path)
    try:
        res1 = work.score_pairs(raws, tops, cfg.matching.matcher_id, drawer=False, feature_folder=cache_dir)
        assert res1 is not None
        assert res1["pid"] != os.getpid()
        assert res1["device"] == "cpu"
        assert res1["extracted"] == 4
        assert len(res1["scores"]) == 2
        assert all(math.isfinite(s) for s in res1["scores"])

        # Repeat with the same feature_folder: hits subprocess FeatureCache (0 extractions).
        res2 = work.score_pairs(raws, tops, cfg.matching.matcher_id, drawer=False, feature_folder=cache_dir)
        assert res2["pid"] == res1["pid"]
        assert res2["extracted"] == 0
        assert res2["scores"] == pytest.approx(res1["scores"])

        # Drawer mode scores 1 raw page against all candidate tops.
        res_drawer = work.score_pairs([raws[0]], tops, cfg.matching.matcher_id, drawer=True, feature_folder=cache_dir)
        assert len(res_drawer["scores"]) == 2
        assert res_drawer["scores"][0] == pytest.approx(res1["scores"][0])
        assert all(math.isfinite(s) for s in res_drawer["scores"])
    finally:
        work.close()


def test_pair_scores_routes_to_remote_without_gui_onnx(tmp_path, app):
    raw_dir, top_dir = tmp_path / "raw", tmp_path / "top"
    raw_dir.mkdir()
    top_dir.mkdir()
    for i in range(3):
        Image.new("RGB", (32, 32), (30 * i, 40, 50)).save(raw_dir / f"{i:03d}.png")
        Image.new("RGB", (32, 32), (30 * i, 45, 55)).save(top_dir / f"{i:03d}.png")
    raws = scan_pages(raw_dir, "raw")
    tops = scan_pages(top_dir, "top")
    book = Pairs()
    rows = [
        Pair(r, t, PairDecision.auto(r.page_id, t.page_id, None, status=MatchStatus.CONFIRMED))
        for r, t in zip(raws, tops)
    ]
    book.install(rows, tops)

    class _MockRemote:
        def _use_inproc_fallback(self):
            return False

        def score_pairs(self, raw, cand_tops, matcher, *, drawer=False, feature_folder=None, token=None, cfg=None, models=None):
            if drawer:
                return {
                    "scores": [0.91 - 0.1 * int(t.path.stem) for t in cand_tops],
                    "device": "cpu",
                    "extracted": len(cand_tops),
                }
            if any(p.path.stem == "001" for p in raw):
                raise EngineError(PipelineStage.MATCH, ErrorCode.IO, "simulated io failure")
            return {
                "scores": [0.85 + 0.01 * int(p.path.stem) for p in raw],
                "device": "cpu",
                "extracted": len(raw),
            }

    mock_remote = _MockRemote()
    changes = []
    scores = PairScores(
        lambda lo, hi: changes.append((lo, hi)),
        tmp_path / "cache",
        remote_provider=lambda _cfg: mock_remote,
        is_busy=lambda: False,
    )
    cfg = ConfigV2()
    try:
        scores.reset(book, cfg, tmp_path, True)
        wait_for(lambda: 0 in scores.scores and 1 in scores.failed and 2 in scores.scores)
        assert scores._manager is None
        assert scores.scores[0] == pytest.approx(0.85)
        assert scores.scores[2] == pytest.approx(0.87)
        assert 1 in scores.failed
        assert changes

        cand_items = [(t, None) for t in tops]
        cand_results = {}
        scores.score_candidates(raws[0], cand_items, lambda row, val: cand_results.__setitem__(row, val))
        wait_for(lambda: len(cand_results) == 2)
        assert scores._manager is None
        assert cand_items[0][1] == pytest.approx(0.85)
        assert cand_results[1] == pytest.approx(0.81)
        assert cand_results[2] == pytest.approx(0.71)
    finally:
        scores.close()
        scores.pool.shutdown(wait=True)


def test_pair_scores_yields_when_foreground_busy(tmp_path, app):
    raw_dir, top_dir = tmp_path / "raw", tmp_path / "top"
    raw_dir.mkdir()
    top_dir.mkdir()
    Image.new("RGB", (32, 32), (10, 20, 30)).save(raw_dir / "000.png")
    Image.new("RGB", (32, 32), (15, 25, 35)).save(top_dir / "000.png")
    raws = scan_pages(raw_dir, "raw")
    tops = scan_pages(top_dir, "top")

    book = Pairs()
    book.install(
        [Pair(raws[0], tops[0], PairDecision.auto(raws[0].page_id, tops[0].page_id, None, status=MatchStatus.CONFIRMED))],
        tops,
    )

    calls = []
    busy = True

    class _MockRemote:
        def _use_inproc_fallback(self):
            return False

        def score_pairs(self, raw, cand_tops, matcher, **kwargs):
            calls.append(len(raw))
            return {"scores": [0.88 for _ in raw], "device": "cpu", "extracted": 1}

    scores = PairScores(
        lambda _lo, _hi: None,
        tmp_path / "cache",
        remote_provider=lambda _cfg: _MockRemote(),
        is_busy=lambda: busy,
    )
    cfg = ConfigV2()
    try:
        scores.reset(book, cfg, tmp_path, True)
        sleep(0.15)
        assert calls == []
        assert 0 not in scores.scores

        busy = False
        wait_for(lambda: 0 in scores.scores)
        assert calls == [1]
        assert scores.scores[0] == pytest.approx(0.88)

        # Cancelling while foreground is busy must exit promptly without invoking remote.
        busy = True
        scores.reset(book, cfg, tmp_path, True)
        sleep(0.08)
        assert calls == [1]
        t0 = monotonic()
        scores.close()
        scores.pool.shutdown(wait=True)
        assert monotonic() - t0 < 1.0
        assert calls == [1]
    finally:
        scores.close()
        scores.pool.shutdown(wait=True)


def _stalling_startup_worker_entry(port, token, trusted=(), models=None, stderr_log_path=None):
    if stderr_log_path is not None:
        _attach_stderr_log(stderr_log_path)
    sleep(30.0)


def test_worker_abort_during_startup_unblocks_and_kills_process(tmp_path, monkeypatch):
    import manga_remake.ui.worker_proc as wp

    created_logs = []
    orig_named_tmp = wp.tempfile.NamedTemporaryFile

    def capture_named_tmp(*args, **kwargs):
        f = orig_named_tmp(*args, **kwargs)
        created_logs.append(Path(f.name))
        return f

    monkeypatch.setattr(wp, "serve_socket", _stalling_startup_worker_entry)
    monkeypatch.setattr(wp.tempfile, "NamedTemporaryFile", capture_named_tmp)
    client = WorkerProcessClient(tmp_path)
    try:
        with ThreadPoolExecutor(1) as pool:
            fut = pool.submit(client.ensure_started)
            deadline = monotonic() + 5.0
            while monotonic() < deadline:
                with client._state_lock:
                    proc = client._starting_proc
                if proc is not None and proc.is_alive():
                    break
                sleep(0.01)
            else:
                pytest.fail("Worker process did not start within 5s")
            t0 = monotonic()
            client.abort()
            with pytest.raises(EngineError) as exc_info:
                fut.result(timeout=2.0)
            elapsed = monotonic() - t0
        assert elapsed < 2.0
        assert exc_info.value.code == ErrorCode.CANCELLED
        assert client._proc is None
        assert client._starting_proc is None
        assert not proc.is_alive()
        assert len(created_logs) == 1 and not created_logs[0].exists()
    finally:
        client.close()


def test_worker_cancel_during_partial_frame_times_out_promptly(tmp_path, monkeypatch):
    client = WorkerProcessClient(tmp_path, cancel_timeout_sec=0.25)
    a, b = socket.socketpair()
    client._sock = a
    monkeypatch.setattr(client, "ensure_started", lambda: a)
    stop = threading.Event()

    def stall_mid_frame():
        _read_frame(b)
        b.sendall(struct.pack("<I", 64) + b"xx")
        stop.wait(timeout=5.0)

    token = CancelToken()
    timer = threading.Timer(0.05, token.cancel)
    with a, b, ThreadPoolExecutor(1) as pool:
        peer = pool.submit(stall_mid_frame)
        timer.start()
        try:
            t0 = monotonic()
            with pytest.raises(EngineError) as exc_info:
                client.request({"cmd": "ping"}, token=token)
            elapsed = monotonic() - t0
        finally:
            timer.cancel()
            stop.set()
            peer.result(timeout=5.0)
            client.close()
    assert exc_info.value.code == ErrorCode.CANCELLED
    assert elapsed < 1.5
    assert not client.alive
    assert client._sock is None
    assert client._req_seq == 0


def test_worker_cancel_deadline_enforced_under_trickle_bytes(tmp_path, monkeypatch):
    client = WorkerProcessClient(tmp_path, cancel_timeout_sec=0.25)
    a, b = socket.socketpair()
    client._sock = a
    monkeypatch.setattr(client, "ensure_started", lambda: a)
    stop = threading.Event()

    def trickle_worker():
        _read_frame(b)
        b.sendall(struct.pack("<I", 200))
        while not stop.wait(0.08):
            try:
                b.sendall(b"x")
            except OSError:
                break

    token = CancelToken()
    timer = threading.Timer(0.05, token.cancel)
    with a, b, ThreadPoolExecutor(1) as pool:
        peer = pool.submit(trickle_worker)
        timer.start()
        try:
            t0 = monotonic()
            with pytest.raises(EngineError) as exc_info:
                client.request({"cmd": "ping"}, token=token)
            elapsed = monotonic() - t0
        finally:
            timer.cancel()
            stop.set()
            peer.result(timeout=5.0)
            client.close()
    assert exc_info.value.code == ErrorCode.CANCELLED
    assert elapsed < 1.5
    assert not client.alive
    assert client._sock is None
    assert client._req_seq == 0
