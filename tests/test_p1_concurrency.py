"""Concurrency, IPC timeout, Win32 Job Object, and rename invalidation tests (P1 hardening)."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import socket
import subprocess
import sys
import threading
from time import monotonic, sleep

from PIL import Image
import pytest

from manga_remake.application.workflow import Pair
from manga_remake.domain.config import ConfigV2
from manga_remake.domain.errors import EngineError, ErrorCode, PipelineStage
from manga_remake.domain.types import MatchStatus, PairDecision
from manga_remake.engines.match import scan_pages
from manga_remake.pipeline import CancelToken
from manga_remake.ui.model import Pairs, Tasks
from manga_remake.ui.pair_scores import PairScores
import manga_remake.ui.worker_proc as wp
from manga_remake.ui.worker_proc import (
    RemoteWorkspace,
    WorkerProcessClient,
    _WorkerServer,
    _attach_kill_on_close_job,
    _close_job_handle,
)


def _make_book(tmp_path: Path, count: int = 6):
    raw_dir = tmp_path / "raw"
    top_dir = tmp_path / "top"
    raw_dir.mkdir(exist_ok=True)
    top_dir.mkdir(exist_ok=True)
    for i in range(count):
        Image.new("RGB", (32, 32), (20 * i % 255, 40, 60)).save(raw_dir / f"{i:03d}.png")
        Image.new("RGB", (32, 32), (20 * i % 255, 45, 65)).save(top_dir / f"{i:03d}.png")
    raws = scan_pages(raw_dir, "raw")
    tops = scan_pages(top_dir, "top")
    book = Pairs()
    rows = [
        Pair(r, t, PairDecision.auto(r.page_id, t.page_id, None, status=MatchStatus.CONFIRMED))
        for r, t in zip(raws, tops)
    ]
    book.install(rows, tops)
    return book, raws, tops


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object only applies on win32")
def test_win32_job_object_kills_child_on_close():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    handle = None
    try:
        handle = _attach_kill_on_close_job(proc.pid)
        assert isinstance(handle, int) and handle > 0
        assert proc.poll() is None
        _close_job_handle(handle)
        handle = None
        rc = proc.wait(timeout=3.0)
        assert rc is not None
    finally:
        _close_job_handle(handle)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object only applies on win32")
def test_win32_job_object_failure_is_best_effort(tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(wp, "log", lambda level, event, **kw: warnings.append((level, event, kw)))
    monkeypatch.setattr(wp._KERNEL32, "AssignProcessToJobObject", lambda _job, _proc: 0)

    client = WorkerProcessClient(tmp_path)
    try:
        assert client.request({"cmd": "ping"})["pid"] != 0
        assert client._job_handle is None
        assert any(level == "warning" and event == "worker_job_object_failed" for level, event, _ in warnings)
    finally:
        client.close()


def test_worker_client_clears_job_handle_across_lifecycle(tmp_path, monkeypatch):
    closed_handles = []
    monkeypatch.setattr(wp, "_attach_kill_on_close_job", lambda pid: 0xBEEF if pid else None)
    monkeypatch.setattr(wp, "_close_job_handle", lambda h: closed_handles.append(h) if h else None)

    client = WorkerProcessClient(tmp_path)
    try:
        client.ensure_started()
        assert client._job_handle == 0xBEEF

        # _cleanup_dead clears and closes _job_handle.
        rc, _tail = client._cleanup_dead()
        assert rc is not None or not client.alive
        assert client._job_handle is None
        assert closed_handles == [0xBEEF]

        # abort() clears and closes _job_handle.
        client.ensure_started()
        assert client._job_handle == 0xBEEF
        client.abort()
        assert client._job_handle is None
        assert closed_handles == [0xBEEF, 0xBEEF]
    finally:
        client.close()

    # close() clears and closes _job_handle.
    client2 = WorkerProcessClient(tmp_path)
    try:
        client2.ensure_started()
        assert client2._job_handle == 0xBEEF
        client2.close()
        assert client2._job_handle is None
        assert closed_handles == [0xBEEF, 0xBEEF, 0xBEEF]
    finally:
        client2.close()

    # ensure_started() failure cleanup closes and clears _job_handle.
    client3 = WorkerProcessClient(tmp_path)
    monkeypatch.setattr(wp, "_authenticate", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
    try:
        with pytest.raises(RuntimeError, match="boom"):
            client3.ensure_started()
        assert client3._job_handle is None
        assert closed_handles == [0xBEEF, 0xBEEF, 0xBEEF, 0xBEEF]
    finally:
        client3.close()


def test_request_if_idle_times_out_on_unresponsive_socket(tmp_path):
    client = WorkerProcessClient(tmp_path)
    client._idle_timeout_sec = 0.15
    a, b = socket.socketpair()

    class _FakeAliveProc:
        pid = 12345
        exitcode = None

        def is_alive(self):
            return self.exitcode is None

        def join(self, timeout=None):
            return None

        def terminate(self):
            self.exitcode = -15

        def kill(self):
            self.exitcode = -9

    client._proc = _FakeAliveProc()
    client._sock = a
    try:
        t0 = monotonic()
        res = client.request_if_idle({"cmd": "vram"})
        elapsed = monotonic() - t0
        assert res is None
        assert elapsed < 1.5
        assert not client.alive
        assert client._sock is None
        assert client._request_lock.acquire(blocking=False)
        client._request_lock.release()
    finally:
        b.close()
        client._proc = None
        client.close()


def test_request_if_idle_restores_original_socket_timeout(tmp_path, monkeypatch):
    client = WorkerProcessClient(tmp_path)
    client._idle_timeout_sec = 0.5
    a, b = socket.socketpair()
    a.settimeout(12.5)
    server = _WorkerServer(b)

    class _FakeAliveProc:
        pid = 12345
        exitcode = None

        def is_alive(self):
            return self.exitcode is None

        def join(self, timeout=None):
            return None

        def terminate(self):
            self.exitcode = -15

        def kill(self):
            self.exitcode = -9

    client._proc = _FakeAliveProc()
    client._sock = a
    monkeypatch.setattr(server, "_dispatch", lambda req, req_id, token: {"pid": 12345})

    with a, b, ThreadPoolExecutor(1) as pool:
        serving = pool.submit(server.serve)
        try:
            res = client.request_if_idle({"cmd": "vram"})
            assert res == {"pid": 12345}
            assert a.gettimeout() == pytest.approx(12.5)
        finally:
            client._send({"cmd": "shutdown"})
            client._proc = None
            client._sock = None
            serving.result(timeout=3.0)


def test_worker_close_sets_short_timeout_before_shutdown(tmp_path):
    client = WorkerProcessClient(tmp_path)
    timeouts = []
    killed = []

    class _StubProc:
        pid = 55555

        def is_alive(self):
            return len(killed) == 0

        def join(self, timeout=None):
            return None

        def terminate(self):
            killed.append("terminate")

        def kill(self):
            killed.append("kill")

    class _WedgedSock:
        def __init__(self):
            self.closed = False

        def settimeout(self, val):
            timeouts.append(val)

        def sendall(self, _data):
            raise TimeoutError("wedged send")

        def close(self):
            self.closed = True

    sock = _WedgedSock()
    client._proc = _StubProc()
    client._sock = sock

    client.close()
    assert timeouts == [2.0]
    assert sock.closed
    assert killed


def test_pair_scores_concurrent_operations_and_clean_close(tmp_path, app):
    book, raws, tops = _make_book(tmp_path, count=8)

    class _SlowMockRemote:
        def _use_inproc_fallback(self):
            return False

        def score_pairs(self, raw, cand_tops, matcher, *, drawer=False, feature_folder=None, token=None, cfg=None, models=None):
            sleep(0.01)
            return {"scores": [0.75 for _ in (cand_tops if drawer else raw)], "device": "cpu", "extracted": 1}

    released = []

    class _TrackedManager:
        verified = {"k": object()}

        def release_all(self):
            released.append("manager")

    class _TrackedFeatures:
        def close(self):
            released.append("features")

    scores = PairScores(
        lambda _lo, _hi: None,
        tmp_path / "cache",
        remote_provider=lambda _cfg: _SlowMockRemote(),
        is_busy=lambda: False,
    )
    scores._manager = _TrackedManager()
    scores._features = _TrackedFeatures()

    cfg = ConfigV2()
    errors = []
    stop = threading.Event()

    def hammer_candidates():
        try:
            while not stop.is_set():
                items = [(t, None) for t in tops]
                scores.score_candidates(raws[0], items, lambda _r, _v: None)
                sleep(0.003)
                scores.cancel_candidates()
        except Exception as exc:
            errors.append(exc)

    def hammer_resets():
        try:
            for i in range(6):
                if stop.is_set():
                    break
                scores.reset(book, cfg, tmp_path, i % 2 == 0)
                scores.receive()
                sleep(0.01)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=hammer_candidates)
    t2 = threading.Thread(target=hammer_resets)
    t1.start()
    t2.start()
    sleep(0.08)
    stop.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)

    scores.close()
    assert not errors
    assert scores._closed is True
    assert scores._manager is None
    assert scores._features is None
    assert released == ["manager", "features"]


def test_tasks_workspace_swap_waits_for_active_score_pairs(tmp_path, app, monkeypatch):
    book, _raws, _tops = _make_book(tmp_path, count=2)
    cfg_gpu = ConfigV2()
    cfg_cpu = replace(cfg_gpu, resource=replace(cfg_gpu.resource, use_gpu_directml=False))

    tasks = Tasks(tmp_path, worker_mode="process")
    entered = threading.Event()
    release = threading.Event()
    old_closed = threading.Event()
    swap_done = threading.Event()

    class _ManagedRemote(RemoteWorkspace):
        def score_pairs(self, raw, tops, matcher, **kwargs):
            entered.set()
            assert release.wait(timeout=4.0)
            return {"scores": [0.91 for _ in raw], "device": "cpu", "extracted": 1}

        def close(self):
            old_closed.set()
            super().close()

    old_work = _ManagedRemote(cfg_gpu, tmp_path)
    tasks.work = old_work

    scores = PairScores(
        lambda _lo, _hi: None,
        tmp_path / "cache",
        remote_provider=tasks.score_workspace,
        is_busy=lambda: False,
    )
    try:
        scores.reset(book, cfg_gpu, tmp_path, True)
        assert entered.wait(timeout=3.0)

        def on_swap(_work, _token, _notify):
            swap_done.set()
            return "swapped"

        assert tasks.submit("preview", cfg_cpu, on_swap, None)
        # While score_pairs is active, old_work.close() must not execute yet.
        assert not old_closed.wait(timeout=0.15)
        assert not swap_done.is_set()

        release.set()
        assert old_closed.wait(timeout=3.0)
        assert swap_done.wait(timeout=3.0)
        assert tasks.current[1].result(timeout=3.0) == "swapped"
        assert tasks.work is not old_work
    finally:
        release.set()
        tasks.close()
        tasks.pool.shutdown(wait=True)
        scores.close()


def test_tasks_close_while_pair_scores_active_exits_cleanly(tmp_path, app):
    book, _raws, _tops = _make_book(tmp_path, count=2)
    cfg = ConfigV2()
    tasks = Tasks(tmp_path, worker_mode="process")
    entered = threading.Event()
    aborted = threading.Event()

    class _AbortableRemote(RemoteWorkspace):
        def score_pairs(self, raw, tops, matcher, **kwargs):
            entered.set()
            aborted.wait(timeout=4.0)
            raise EngineError(PipelineStage.MATCH, ErrorCode.CANCELLED, "aborted")

        def abort(self):
            aborted.set()
            super().abort()

    tasks.work = _AbortableRemote(cfg, tmp_path)
    scores = PairScores(
        lambda _lo, _hi: None,
        tmp_path / "cache",
        remote_provider=tasks.score_workspace,
        is_busy=lambda: False,
    )
    try:
        scores.reset(book, cfg, tmp_path, True)
        assert entered.wait(timeout=3.0)
        tasks.close()
        assert aborted.wait(timeout=2.0)
        scores.close()
        assert not scores.failed
    finally:
        aborted.set()
        tasks.close()
        tasks.pool.shutdown(wait=True)
        scores.close()


def test_window_rename_error_invalidates_on_needs_invalidate_attr(window, monkeypatch):
    invalidated = []
    failed = []
    monkeypatch.setattr(window, "invalidate", lambda: invalidated.append(True))
    monkeypatch.setattr(window, "fail", lambda exc, task=None: failed.append((exc, task)))

    class _NeedsInvalidateError(OSError):
        needs_invalidate = True

    fut_typed = Future()
    fut_typed.set_exception(_NeedsInvalidateError("english rename failure"))
    window.tasks.current = ("rename", fut_typed, CancelToken(), lambda _res: None, 0.0)
    window.tick()
    assert invalidated == [True]
    assert len(failed) == 1 and failed[0][1] == "rename"

    # Without needs_invalidate or fallback substring, rename error does not invalidate.
    fut_plain = Future()
    fut_plain.set_exception(OSError("regular io error"))
    window.tasks.current = ("rename", fut_plain, CancelToken(), lambda _res: None, 0.0)
    window.tick()
    assert invalidated == [True]
    assert len(failed) == 2
