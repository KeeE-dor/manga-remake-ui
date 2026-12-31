"""Real native-window 60 Hz (16.7 ms frame budget) benchmark for U6 animations, scroll, zoom, and brush."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from time import perf_counter, sleep
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from PyQt6.QtCore import QEvent, QPointF, QTimer, Qt
from PyQt6.QtGui import QEnterEvent
from PyQt6.QtWidgets import QApplication

from manga_remake.application.workflow import Workspace
from manga_remake.ui.window import Window
from tools.reference.perf_ui import make_pair, prepared_result

FRAME_BUDGET_MS = 16.7


def _frame_stats(intervals_ms: list[float]) -> dict:
    arr = np.asarray(intervals_ms or [0.0], dtype=np.float64)
    return {
        "n": int(arr.size),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "dropped_over_16_7ms": int(np.sum(arr > FRAME_BUDGET_MS)),
        "dropped_over_33_3ms": int(np.sum(arr > 33.3)),
    }


def _pump(app: QApplication, duration_s: float) -> list[float]:
    """Measure real wall-clock event/frame callback gaps while animations run."""
    gaps: list[float] = []
    last = [perf_counter()]
    timer = QTimer()
    timer.setTimerType(Qt.TimerType.PreciseTimer)

    def tick():
        now = perf_counter()
        gaps.append((now - last[0]) * 1000.0)
        last[0] = now

    timer.timeout.connect(tick)
    timer.start(16)
    end = perf_counter() + duration_s
    while perf_counter() < end:
        app.processEvents()
        sleep(0.0005)
    timer.stop()
    return gaps


def _measure_animations(win: Window, app: QApplication) -> dict:
    # 1. Sidebar spring (12 rapid transitions)
    sb_ticks: list[float] = []
    last = [perf_counter()]

    def on_frame():
        now = perf_counter()
        sb_ticks.append((now - last[0]) * 1000.0)
        last[0] = now

    win.anim_driver.frameAdvanced.connect(on_frame)
    try:
        sb_gaps = []
        for idx in (2, 0, 1, 2, 0, 2):
            last[0] = perf_counter()
            win.sidebar.nav_buttons[idx].click()
            sb_gaps.extend(_pump(app, 0.24))
        # 2. Settings SubTabBar spring
        win.sidebar.nav_buttons[2].click()
        _pump(app, 0.25)
        tab_gaps = []
        for idx in (3, 0, 2, 1, 0):
            win.controls.tab_bar._tabs[idx].click()
            tab_gaps.extend(_pump(app, 0.24))
        # 3. Dropdown pull-out (160 ms ease_out_cubic)
        combo = win.controls.desktop["color"]
        dd_gaps = []
        for _ in range(4):
            combo.showPopup()
            dd_gaps.extend(_pump(app, 0.22))
            combo.hidePopup()
            app.processEvents()
        # 4. Tooltip 500 ms wait + 240 ms fade-in
        title = win.controls._cards[0]._rows[0]._title
        pt = title.rect().center().toPointF()
        g = title.mapToGlobal(title.rect().center()).toPointF()
        QApplication.sendEvent(title, QEnterEvent(pt, pt, g))
        tip_gaps = _pump(app, 0.85)
        tip_visible = win.tooltips.popup.isVisible()
        QApplication.sendEvent(title, QEvent(QEvent.Type.Leave))
        app.processEvents()
        # 5. Idle settle verification (200 ms real dwell -> 0 frame ticks)
        _pump(app, 0.15)
        ticks_before_idle = win.anim_driver.frame_ticks
        _pump(app, 0.25)
        idle_ticks = win.anim_driver.frame_ticks - ticks_before_idle
    finally:
        try:
            win.anim_driver.frameAdvanced.disconnect(on_frame)
        except TypeError:
            pass
    return {
        "sidebar_spring": _frame_stats(sb_gaps),
        "settings_tab_spring": _frame_stats(tab_gaps),
        "dropdown_pullout": _frame_stats(dd_gaps),
        "tooltip_fade": {**_frame_stats(tip_gaps), "popup_became_visible": tip_visible},
        "idle_ticks_after_settle": idle_ticks,
    }


def _measure_scroll(win: Window, app: QApplication, steps: int) -> dict:
    win.sidebar.nav_buttons[0].click()
    _pump(app, 0.25)
    bar = win.table.verticalScrollBar()
    span = max(1, bar.maximum())
    times: list[float] = []
    for i in range(steps):
        target = int((i / max(1, steps - 1)) * span)
        t0 = perf_counter()
        bar.setValue(target)
        win.table.viewport().repaint()
        app.processEvents()
        times.append((perf_counter() - t0) * 1000.0)
    bar.setValue(0)
    app.processEvents()
    return _frame_stats(times)


def _measure_editor_zoom_and_brush(win: Window, app: QApplication, steps: int) -> dict:
    win.table.selectRow(0)
    with patch.object(Workspace, "render", return_value=prepared_result()):
        win.preview(browse=False)
        deadline = perf_counter() + 10.0
        while win.tasks.current or win.canvas.doc is None:
            app.processEvents()
            assert perf_counter() < deadline
            sleep(0.001)
    _pump(app, 0.25)
    canvas = win.canvas
    zoom_ms: list[float] = []
    for i in range(steps):
        t0 = perf_counter()
        win._zoom_step(1.12 if i % 2 == 0 else 1.0 / 1.12)
        canvas.repaint()
        win.ref_canvas.repaint()
        app.processEvents()
        zoom_ms.append((perf_counter() - t0) * 1000.0)
    canvas.fit()
    app.processEvents()
    canvas.hardness = 50
    canvas.pen = (900, 1536)
    brush_ms: list[float] = []
    for i in range(steps):
        pt = canvas.transform().map(QPointF(900 + (i + 1) * 8, 1536))
        t0 = perf_counter()
        canvas.segment(pt)
        canvas.repaint()
        app.processEvents()
        brush_ms.append((perf_counter() - t0) * 1000.0)
    canvas.pen = None
    canvas.doc.finish()
    canvas.doc.confirm(canvas.doc.version)
    return {
        "dual_zoom": _frame_stats(zoom_ms),
        "soft_brush": _frame_stats(brush_ms),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--platform", default="windows")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    os.environ["QT_QPA_PLATFORM"] = args.platform
    app = QApplication([])
    root = Path(__file__).resolve().parents[2] / ".local" / ("win-perf-" + uuid4().hex)
    (root / "remake" / "remake_projects").mkdir(parents=True, exist_ok=True)
    win = Window(root / "config" / "settings.json", root)
    win.paths[2].setText(str(root))
    win.show()
    app.processEvents()
    try:
        rows = [make_pair(i) for i in range(args.pages)]
        win.model.thumbnail = lambda page: None
        win.matched((rows, [r.top for r in rows]))
        app.processEvents()

        result = {
            "platform": app.platformName(),
            "frame_budget_ms": FRAME_BUDGET_MS,
            "pages": args.pages,
            "steps": args.steps,
            "window_size": [win.width(), win.height()],
            "animations": _measure_animations(win, app),
            "table_scroll": _measure_scroll(win, app, args.steps),
            **_measure_editor_zoom_and_brush(win, app, args.steps),
        }
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
        print(text)
    finally:
        win.close()
        for pool in (win.tasks.pool, win.model.pool, win.files.pool, win.saves.pool):
            pool.shutdown(wait=True)
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
