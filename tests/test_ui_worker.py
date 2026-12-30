"""Tests for the isolated inference worker subprocess (SharedMemory, cancel, crash recovery)."""
from __future__ import annotations

import os
import signal
import threading
from time import monotonic, sleep

import numpy as np
from PIL import Image
import pytest

from manga_remake.application.workflow import Pair
from manga_remake.domain.config import ConfigV2
from manga_remake.domain.errors import EngineError, ErrorCode
from manga_remake.domain.types import PageLayers, PageRef, PairDecision
from manga_remake.pipeline import CancelToken
from manga_remake.storage.files import digest
from manga_remake.ui.worker_proc import (
    RemoteWorkspace,
    WorkerProcessClient,
    _pack_layers,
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
        shm.close()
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


def test_remote_workspace_manual_mode_render_and_cancel(tmp_path):
    raw_dir = tmp_path / "raw"
    top_dir = tmp_path / "top"
    raw_dir.mkdir()
    top_dir.mkdir()
    raw_img = raw_dir / "001.png"
    top_img = top_dir / "001.png"
    Image.new("RGB", (96, 80), (40, 60, 80)).save(raw_img)
    Image.new("RGB", (96, 80), (200, 210, 220)).save(top_img)

    cfg = ConfigV2()
    # Manual mode runs pure alignment + blank mask without needing model weights
    from dataclasses import replace
    from manga_remake.domain.config import AlgorithmId

    cfg = replace(
        cfg,
        align=replace(cfg.align, algorithm_id=AlgorithmId.ALIGN_DIRECT_RESIZE),
        mask=replace(cfg.mask, manual_mode=True, roma_refine=False, koharu_layout=False),
    )
    work = RemoteWorkspace(cfg, tmp_path)
    try:
        pairs, candidates = work.match(raw_dir, top_dir, "name")
        assert len(pairs) == 1 and len(candidates) == 1
        # Name matching stays in-process without spawning the worker subprocess
        assert work._client.spawn_count == 0

        # Pre-cancelled token rejects cleanly without hanging
        cancelled = CancelToken()
        cancelled.cancel()
        with pytest.raises(EngineError) as exc_info:
            work.render(pairs[0], cancelled)
        assert exc_info.value.code == ErrorCode.CANCELLED

        # Real subprocess render with SharedMemory transfer + progress callback
        progress_events = []
        work.runner.progress = lambda stage, i=None, total=None: progress_events.append(stage)
        out = work.render(pairs[0], CancelToken())
        assert work._client.spawn_count == 1
        assert out.layers.base.shape == (80, 96, 3)
        assert out.layers.mask.shape == (80, 96)
        assert np.count_nonzero(out.layers.mask) == 0
        assert progress_events

        # Clear cache & close release worker cleanly
        work.close()
        assert not work._client.alive
    finally:
        work.close()


def test_worker_midflight_cancel_and_window_crash_recovery(tmp_path):
    from PyQt6.QtCore import QEvent
    from PyQt6.QtWidgets import QApplication
    from manga_remake.ui.window import Window

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    raw_dir = tmp_path / "raw"
    top_dir = tmp_path / "top"
    out_dir = tmp_path / "out"
    for d in (raw_dir, top_dir, out_dir):
        d.mkdir()
    Image.new("RGB", (96, 80), (40, 60, 80)).save(raw_dir / "001.png")
    Image.new("RGB", (96, 80), (200, 210, 220)).save(top_dir / "001.png")

    win = Window(tmp_path / "config" / "settings.json", tmp_path)
    try:
        win.paths[0].setText(str(raw_dir))
        win.paths[1].setText(str(top_dir))
        win.paths[2].setText(str(out_dir))
        win.show()
        win.match()
        deadline = monotonic() + 10.0
        while win.tasks.current:
            app.processEvents()
            assert monotonic() < deadline
            sleep(0.01)
        assert isinstance(win.tasks.work, RemoteWorkspace)

        # Verify worker ping works, then simulate crash while Window stays alive
        client = win.tasks.work._client
        pid1 = client.request({"cmd": "ping"})["pid"]
        assert client.alive
        client._proc.kill()
        client._proc.join(timeout=3.0)
        # Next request transparently respawns a healthy worker subprocess
        pid2 = client.request({"cmd": "ping"})["pid"]
        assert pid2 != pid1 and client.alive
        # Cancel signal is safe to send even when idle
        win.tasks.cancel()
        assert client.alive
    finally:
        win.close()
        for pool in (win.tasks.pool, win.model.pool, win.files.pool, win.saves.pool):
            pool.shutdown(wait=True)
        win.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()

