"""Batch timing uses active work only, including writer backpressure."""
import time

from manga_remake.application import flow
from manga_remake.pipeline import CancelToken


def test_recent_ten_exclude_load_and_failures():
    queue = flow.Flow()
    queue._reset_progress(20)
    ok = {"status": "completed"}
    queue._update_progress(dict(ok, model_load_sec=20), 22)
    queue._update_progress({"status": "failed"}, 100)
    queue._update_progress(ok, 3)
    assert queue.avg_sec_per_page is queue.eta_seconds is None
    queue._update_progress({"status": "needs_review"}, 4)
    assert queue.avg_sec_per_page == 3 and queue.eta_seconds == 48
    for n in range(1, 11):
        queue._update_progress(ok, n)
    assert queue.avg_sec_per_page == 5.5 and queue.eta_seconds == 33
    queue._reset_progress(1)
    assert queue.avg_sec_per_page is None and not queue._recent_intervals


def test_pause_and_export_clock(monkeypatch):
    queue = flow.Flow()
    now = [10.]
    monkeypatch.setattr(flow, "monotonic", lambda: now[0])

    def resume(_):
        now[0] += 42
        assert queue.active_time(5) == 5
        queue.toggle()

    monkeypatch.setattr(time, "sleep", resume)
    queue.toggle()
    queue.gate(CancelToken())
    assert queue.active_time(5) == 5
    monkeypatch.setattr(flow, "commit", lambda: now.__setitem__(0, 54.5))
    row = {}
    flow._timed_commit(row)
    assert row["export_sec"] == 2.5 and queue.active_time(5) == 7.5


def test_status_breakdown(window):
    bar = window.status_bar
    bar.set_running(True, done=2, total=8, remaking=True, model_sec=15, export_sec=1.5)
    text = bar.pace_label.text()
    assert "正在估算" in text and "模型加载" not in text
    assert "15.0" in bar.progress.toolTip() and "1.5" in bar.progress.toolTip()
    assert bar.progress.height() == 5 and not bar.counter.isHidden()
    bar.set_running(True, done=3, total=8, remaking=True, avg_sec=2, eta_sec=10)
    assert "剩余" in bar.pace_label.text()
    bar.result_banner(8, 0, 30, False, timing=(15, 4.5))
    assert bar.progress.isHidden() and bar.pace_label.isHidden()
    assert bar.height() == 42 and not bar.summary.isHidden()
    assert bar.summary.counts["failed"].isHidden()
    assert [value for _, value in bar.summary.detail_rows()][-2:] == ["15.0 秒", "4.5 秒"]
    bar.dismiss.click()
    assert bar.summary.isHidden() and bar.height() == 36


def test_cached_models_do_not_add_load_time(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from manga_remake.inference import layout_service

    clock = iter([1, 4, 10, 15])
    service = layout_service.LayoutInferenceService(
        tmp_path, requested_device="cpu", detector_factory=lambda _: object(), roma_loader=lambda _: object()
    )
    monkeypatch.setattr(service, "_resolve_service_device", lambda _: "cpu")
    monkeypatch.setattr(layout_service, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    assert service.get_apex_detector() is service.get_apex_detector()
    assert service.get_roma() is service.get_roma()
    assert service.model_load_sec == 8


def test_result_filter_and_details(window, app):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QMenu

    bar = window.status_bar
    jobs = [SimpleNamespace(pair=pair, edited=None) for pair in window.pairs.rows]
    rows = [{"status": key} for key in ("needs_review", "conflict", "completed")]
    window._record_export_outcomes({"rows": rows}, jobs)
    bar.result_banner(2, 0, 59, False, conflicts=1, review=1, timing=(7.4, 5.8))
    app.processEvents()
    bar.summary.details.click()
    app.processEvents()
    menu = bar.summary.findChild(QMenu)
    assert menu.isVisible()
    menu.close()
    for key, index in (("needs_review", 0), ("conflict", 1)):
        bar.summary.counts[key].click()
        assert window.proxy.rowCount() == 1
        assert window.proxy.mapToSource(window.proxy.index(0, 0)).row() == index
    bar.summary.counts["conflict"].click()
    assert window.proxy.rowCount() == 3
    bar.summary.counts["needs_review"].click()
    bar.dismiss.click()
    assert window.proxy.rowCount() == 3
    bar.set_running(True, remaking=True, total=3)
    assert bar.summary.isHidden() and not bar.progress.isHidden()
