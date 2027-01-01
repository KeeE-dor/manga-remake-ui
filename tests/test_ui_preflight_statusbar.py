"""Tests for overwrite setting, zero-modal export preflight, status bar redesign, and Flow timing."""
from __future__ import annotations

import os
from pathlib import Path
from threading import Timer
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from PyQt6.QtCore import QEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox

from manga_remake.application import batch
from manga_remake.application.flow import Flow
from manga_remake.application.workflow import Workspace
from manga_remake.domain.config import ConfigV2
from manga_remake.domain.types import PageBusinessStatus, PageLayers, PageOutcome, VersionGuard
from manga_remake.pipeline import CancelToken
from manga_remake.storage.files import digest, open_project
from manga_remake.ui.model import Preferences
from manga_remake.ui.status_bar import StatusBarWidget, format_eta
from manga_remake.ui.window import Window
from tools.reference.cli_checks import fixture


def _wait(window: Window, timeout: float = 8.0) -> None:
    deadline = monotonic() + timeout
    while window.tasks.current or window.files.pending:
        assert monotonic() < deadline, window.message
        QTest.qWait(15)
    assert not window.last, f"Unexpected error: {window.last}"


@pytest.fixture(scope="session")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(tmp_path: Path, app):
    raw, top = fixture(tmp_path)
    for folder in (raw, top):
        Image.new("RGB", (90, 140), "white").save(folder / "002.png")
    win = Window(tmp_path / "config" / "settings.json", tmp_path)
    for field, path in zip(win.paths, (raw, top, tmp_path / "out")):
        field.setText(str(path))
    win.show()
    win.match()
    _wait(win)
    yield win
    win.clear_preview()
    for task, _, _ in list(win.saves.pending.values()):
        task.result(timeout=5)
    win.saves.poll(win.say)
    win.close()
    for pool in (win.model.pool, win.tasks.pool, win.files.pool, win.saves.pool):
        pool.shutdown(wait=True)
    win.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def _make_fake_outcome(pair, *, rgb_fill: tuple[int, int, int], mask_val: int = 0) -> PageOutcome:
    base = np.asarray(Image.open(pair.raw.path))
    flat = np.empty_like(base)
    flat[...] = rgb_fill
    mask = np.full(base.shape[:2], mask_val, dtype=np.uint8)
    layers = PageLayers(base, 255 - base, mask, None, flat)
    return PageOutcome(
        pair.raw.page_id,
        PageBusinessStatus.COMPLETED,
        VersionGuard("test", 1, 0),
        (),
        layers,
    )


def test_overwrite_toggle_defaults_persists_and_preserved_by_live_paths(window: Window):
    toggle = window.controls.fields["output", "overwrite_existing_remake"]
    assert toggle.isChecked() is False
    assert window.values()[0].output.overwrite_existing_remake is False

    for target in (True, False):
        toggle.setChecked(target)
        assert window.values()[0].output.overwrite_existing_remake is target
        assert window._with_live_paths(window.values()[0]).output.overwrite_existing_remake is target

        window.save()
        _wait(window)
        assert window._finish_settings_write()
        assert Preferences(window.prefs.path).cfg.output.overwrite_existing_remake is target

        reopened = Window(window.prefs.path, window.tasks.models)
        try:
            assert reopened.controls.fields["output", "overwrite_existing_remake"].isChecked() is target
            assert reopened.values()[0].output.overwrite_existing_remake is target
        finally:
            reopened.close()
            for pool in (reopened.model.pool, reopened.tasks.pool, reopened.files.pool, reopened.saves.pool):
                pool.shutdown(wait=True)
            reopened.deleteLater()


def test_export_conflicts_never_open_dialog_and_respect_toggle_and_editor_edits(
    window: Window, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        QMessageBox,
        "exec",
        lambda *_args, **_kwargs: pytest.fail("QMessageBox.exec must not be called during export"),
    )

    fill_rgb = [(10, 20, 30)]
    mask_fill = [0]
    window.tasks.work.render_inputs = lambda pair, _tok, _inp: _make_fake_outcome(
        pair, rgb_fill=fill_rgb[0], mask_val=mask_fill[0]
    )
    window.tasks.work.render = lambda pair, _tok: _make_fake_outcome(
        pair, rgb_fill=fill_rgb[0], mask_val=mask_fill[0]
    )

    # Initial export creates 001.png / 002.png and .mrp files.
    window.export(True)
    _wait(window)
    assert window.result and window.result["ok"] is True

    out_dir = Path(window.paths[2].text())
    img0 = out_dir / "remake" / "remake_output" / "001.png"
    mrp0 = out_dir / "remake" / "remake_projects" / "001.mrp"
    assert img0.is_file() and mrp0.is_file()
    orig_img_sha = digest(img0)
    orig_mrp_sha = digest(mrp0)

    # Change setting to trigger conflict against existing exported files, with toggle OFF.
    fill_rgb[0] = (200, 150, 100)
    mask_fill[0] = 128
    window.controls.fields["mask", "mask_coverage"].setCurrentIndex(1)
    assert window.controls.fields["output", "overwrite_existing_remake"].isChecked() is False

    window.export(True)
    _wait(window)
    assert window.result["counts"]["conflict"] == 2
    assert digest(img0) == orig_img_sha
    assert digest(mrp0) == orig_mrp_sha

    # Enable overwrite toggle: existing conflicting files are overwritten cleanly.
    window.controls.fields["output", "overwrite_existing_remake"].setChecked(True)
    window.export(True)
    _wait(window)
    assert window.result["ok"] is True
    assert window.result["counts"].get("completed", 0) == 2
    assert digest(img0) != orig_img_sha
    assert digest(mrp0) != orig_mrp_sha
    assert open_project(mrp0)[1].mask[0, 0] == 128
    actual_rgb = np.asarray(Image.open(img0).convert("RGB"))
    assert tuple(actual_rgb[0, 0]) == (200, 150, 100)

    # Single-page Editor manual edit save must still overwrite even when toggle is OFF.
    window.controls.fields["output", "overwrite_existing_remake"].setChecked(False)
    window.table.selectRow(0)
    window.preview()
    _wait(window)
    doc = window.canvas.doc
    assert doc is not None
    doc.paint((10, 10), (40, 10), 6, 255)
    doc.finish()
    assert doc.dirty

    window.export(False)
    _wait(window)
    assert window.result["ok"] is True
    saved_layers = open_project(mrp0)[1]
    assert saved_layers.edit_version > 0
    assert saved_layers.mask[10, 25] == 255


def test_format_eta_and_status_bar_states(app):
    tr = lambda cn, _en: cn
    assert format_eta(17.2, tr) == "17秒"
    assert format_eta(125.0, tr) == "2分05秒"
    assert format_eta(3720.0, tr) == "1小时02分"

    sb = StatusBarWidget(tr)
    sb.show()
    app.processEvents()

    # Environment status remains visible while idle.
    assert sb.pace_label.text() == "正在检查运行环境…"
    sb.set_environment(([], [], None))
    assert sb.pace_label.isVisible() and sb.pace_label.text() == "就绪"
    for widget in (sb.progress, sb.pause_btn, sb.stop, sb.badge, sb.info, sb.retry_btn, sb.details_btn):
        assert widget.isHidden()
    assert not sb.stop.isEnabled()

    # Legacy set_status/set_retry_count never show clutter.
    sb.set_status("运行", "mid", "tip")
    sb.set_retry_count(3)
    assert sb.badge.isHidden() and sb.retry_btn.isHidden() and sb.details_btn.isHidden() and sb.info.isHidden()

    # Remake running before page 1 completes.
    sb.set_running(True, done=0, total=10, paused=False, pausable=True, remaking=True)
    assert not sb.progress.isHidden()
    assert not sb.pace_label.isHidden()
    assert sb.pace_label.text() == "0/10 · 计算预计时间中…"
    assert sb.progress.width() == 140
    assert not sb.pause_btn.isHidden() and sb.pause_btn.kind == "pause"
    assert sb.pause_btn.accessibleName() == "暂停" and sb.stop.kind == "stop"
    assert not sb.stop.isHidden() and sb.stop.isEnabled()

    # Mid-batch & paused: progress, avg/ETA, paused prefix, no FIFO or stage IDs.
    sb.set_running(
        True, done=3, total=10, avg_sec=2.5, eta_sec=17.2, paused=True, pausable=True, remaking=True
    )
    QTest.qWait(250)
    assert (sb._done, sb._total) == (3, 10)
    assert sb.progress.value() / sb.progress.maximum() == pytest.approx(0.3)
    text = sb.pace_label.text()
    assert text == "已暂停 · 3/10 · 平均 2.50 秒/页 · 预计剩余 17秒"
    assert "FIFO" not in text and "mask." not in text
    assert sb.pause_btn.kind == "play" and sb.pause_btn.accessibleName() == "继续"

    # Non-export tasks show a busy message and a stop button.
    sb.set_running(True, remaking=False)
    assert sb.progress.isHidden()
    assert sb.pace_label.isVisible() and sb.pace_label.text() == "处理中…"
    assert sb.pause_btn.isHidden()
    assert not sb.stop.isHidden() and sb.stop.isEnabled()

    # Back to idle.
    sb.set_running(False)
    assert sb.pace_label.isVisible() and sb.pace_label.text() == "就绪"
    for widget in (sb.progress, sb.pause_btn, sb.stop):
        assert widget.isHidden()
    assert not sb.stop.isEnabled()
    sb.deleteLater()


def test_flow_timing_excludes_skipped_pages_and_pause_duration(tmp_path: Path):
    raw, top = fixture(tmp_path)
    for name in ("002.png", "003.png", "004.png"):
        for folder in (raw, top):
            Image.new("RGB", (64, 64), "white").save(folder / name)

    work = Workspace(ConfigV2(), tmp_path)
    try:
        pairs, _ = work.match(raw, top, "name")
        assert len(pairs) == 4
        jobs = batch.preflight(work, pairs, tmp_path / "out")

        # Mark pages 0 and 2 as skipped (conflict / excluded); only pages 1 and 3 are active.
        jobs[0].status = "conflict"
        jobs[2].status = "excluded"

        def render_fast(pair, _tok):
            sleep(0.03)
            return _make_fake_outcome(pair, rgb_fill=(50, 60, 70))

        jobs[1].renderer = render_fast
        jobs[3].renderer = render_fast

        flow = Flow()
        res = flow.run(work, jobs, "skip", CancelToken(), lambda *_: None)
        assert res["ok"] is True
        assert flow.total_pages == 2
        assert flow.done_pages == 2
        assert flow.avg_sec_per_page is not None and 0.02 <= flow.avg_sec_per_page < 0.25
        assert flow.eta_seconds == 0.0

        # Fresh jobs to verify paused duration is subtracted from avg_sec_per_page.
        jobs2 = batch.preflight(work, pairs[:2], tmp_path / "out_pause")
        flow2 = Flow()
        timers: list[Timer] = []

        def render_first_then_pause(pair, _tok):
            sleep(0.02)
            flow2.paused.set()
            t = Timer(0.5, flow2.paused.clear)
            t.start()
            timers.append(t)
            return _make_fake_outcome(pair, rgb_fill=(80, 90, 100))

        def render_second(pair, _tok):
            sleep(0.02)
            return _make_fake_outcome(pair, rgb_fill=(80, 90, 100))

        jobs2[0].renderer = render_first_then_pause
        jobs2[1].renderer = render_second
        try:
            res2 = flow2.run(work, jobs2, "fail", CancelToken(), lambda *_: None)
        finally:
            for t in timers:
                t.cancel()
        assert res2["ok"] is True
        assert flow2.total_pages == 2 and flow2.done_pages == 2
        assert flow2.avg_sec_per_page is not None and flow2.avg_sec_per_page < 0.15
    finally:
        work.close()


def test_flow_eta_isolates_warmup_and_uses_rolling_10_page_window(monkeypatch):
    import manga_remake.application.flow as flow_mod

    now = [0.0]
    monkeypatch.setattr(flow_mod, "monotonic", lambda: now[0])
    flow = Flow()
    flow._reset_progress(20)

    # Page 1 includes 25s cold model load -> tracked separately in warmup_sec.
    now[0] = 25.0
    flow._update_progress(0.0, 0.0, 1, 20)
    assert flow.warmup_sec == pytest.approx(25.0)
    assert flow.total_elapsed_sec == pytest.approx(25.0)
    assert flow.avg_sec_per_page == pytest.approx(25.0)

    # Pages 2..6 take 5.0s each -> ETA immediately drops to steady-state 5.0s/page.
    for done in range(2, 7):
        now[0] += 5.0
        flow._update_progress(0.0, 0.0, done, 20)
    assert flow.warmup_sec == pytest.approx(25.0)
    assert flow.total_elapsed_sec == pytest.approx(50.0)
    assert flow.avg_sec_per_page == pytest.approx(5.0)
    assert flow.eta_seconds == pytest.approx(5.0 * 14)

    # Pages 7..16 take 2.0s each (10 pages) -> rolling window completely replaces older 5.0s intervals.
    for done in range(7, 17):
        now[0] += 2.0
        flow._update_progress(0.0, 0.0, done, 20)
    assert flow.warmup_sec == pytest.approx(25.0)
    assert flow.total_elapsed_sec == pytest.approx(70.0)
    assert flow.avg_sec_per_page == pytest.approx(2.0)
    assert flow.eta_seconds == pytest.approx(2.0 * 4)
