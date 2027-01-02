"""Offline Qt responsiveness benchmark. No models or user files required."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
from time import perf_counter, sleep
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from PIL import Image
from PyQt6.QtCore import QPointF, QTimer, Qt
from PyQt6.QtWidgets import QApplication

from manga_remake.application.workflow import Pair, Workspace
from manga_remake.domain.types import PageBusinessStatus, PageLayers, PageRef, PairDecision
from manga_remake.editor.canvas import Canvas
from manga_remake.storage.files import digest
from manga_remake.ui.window import Window


def summarize_series(values: list[float]) -> dict[str, object]:
    """Compute sample count, median, P95, min, max, mean, and Tukey 1.5*IQR outliers."""
    if not values:
        raise ValueError("Cannot summarize empty sample series")
    arr = np.asarray(values, dtype=np.float64)
    q1, q3 = np.percentile(arr, [25, 75])
    iqr = float(q3 - q1)
    lo, hi = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
    outliers = [round(float(v), 5) for v in arr if v < lo or v > hi]
    return {
        "n": int(arr.size),
        "median": round(float(np.median(arr)), 5),
        "p95": round(float(np.percentile(arr, 95)), 5),
        "min": round(float(arr.min()), 5),
        "max": round(float(arr.max()), 5),
        "mean": round(float(arr.mean()), 5),
        "outlier_count": len(outliers),
        "outliers": outliers,
    }


def summary(samples):
    stats = summarize_series(samples)
    return {**{k: stats[k] for k in ("n", "median", "p95", "max")},
            "p99": round(float(np.percentile(samples, 99)), 3),
            "over_50ms": sum(x > 50 for x in samples)}


def make_pair(i):
    def ref(side):
        return PageRef(side, f"{i}.jpg", str(i), f"{i:064d}")
    raw, top = ref("raw"), ref("top")
    return Pair(raw, top, PairDecision.by_order(raw.page_id, top.page_id))


def prepared_result():
    base = np.full((2880, 2030, 3), 64, np.uint8)
    layers = PageLayers(base, 255 - base, np.zeros(base.shape[:2], np.uint8), None, base)
    return SimpleNamespace(layers=layers, status=PageBusinessStatus.COMPLETED, reports=())


class Probe:
    def __init__(self, window):
        self.window = window
        self.paint_end = None
        self.resets = 0
        self.gaps = []
        self.last = perf_counter()
        self.timer = QTimer(window)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.beat)
        self.timer.start(5)
        window.editor_queue_model.modelReset.connect(self.reset)

    def reset(self):
        self.resets += 1

    def beat(self):
        now = perf_counter()
        self.gaps.append((now - self.last) * 1000)
        self.last = now

    def switch(self, delta):
        self.paint_end = None
        self.gaps = []
        start = self.last = perf_counter()
        self.window.step(delta)
        submit = perf_counter()
        while self.paint_end is None:
            QApplication.processEvents()
            if self.window.last or perf_counter() - start > 10:
                raise RuntimeError("No completed canvas paint") from self.window.last
            sleep(0.0005)
        self.beat()
        assert self.window.canvas.doc.raw.page_id == self.window.pairs.rows[self.window.current()].raw.page_id
        return (submit - start) * 1000, (self.paint_end - start) * 1000, max(self.gaps)


def measure(window, count, renderer=None):
    paint = Canvas.paintEvent
    probe = Probe(window)

    def timed_paint(canvas, event):
        paint(canvas, event)
        if canvas.doc is not None and probe.paint_end is None:
            probe.paint_end = perf_counter()

    with patch.object(Canvas, "paintEvent", timed_paint):
        probe.switch(1)
        probe.switch(-1)
        probe.resets = 0
        if renderer is not None:
            renderer.reset_mock()
        records = [probe.switch(1 if i % 2 == 0 else -1) for i in range(count)]
    probe.timer.stop()
    return dict(queue_resets=probe.resets, **dict(zip(
        ("submit_ms", "first_paint_ms", "max_event_gap_ms"), map(summary, zip(*records))
    )))


def interactions(window, count):
    canvas = window.canvas
    zoom, brush = [], []
    for i in range(count):
        start = perf_counter()
        window._zoom_step(1.18 if i % 2 == 0 else 1 / 1.18)
        QApplication.processEvents()
        zoom.append(1000 * (perf_counter() - start))
    canvas.fit()
    QApplication.processEvents()
    canvas.hardness = 50
    canvas.pen = (900, 1536)
    for i in range(count):
        point = canvas.transform().map(QPointF(900 + (i + 1) * 8, 1536))
        start = perf_counter()
        canvas.segment(point)
        QApplication.processEvents()
        brush.append(1000 * (perf_counter() - start))
    canvas.pen = None
    canvas.doc.finish()
    assert canvas.doc.dirty
    canvas.doc.confirm(canvas.doc.version)  # Synthetic page, no save on close.
    overlay = []
    canvas.mask_overlay = True
    for _ in range(count):
        canvas._overlay_img = None
        start = perf_counter()
        canvas.repaint()
        assert canvas._overlay_img is not None
        overlay.append(1000 * (perf_counter() - start))
    canvas.mask_overlay = False
    return dict(zoom_ms=summary(zoom), soft_brush_ms=summary(brush),
                overlay_first_paint_ms=summary(overlay))


def thumbnails(window, root, count):
    path = root / "thumb.jpg"
    Image.new("RGB", (2030, 2880), "white").save(path)
    fingerprint = digest(path)
    times = []
    for i in range(count):
        page = PageRef("thumb", f"{i}.jpg", str(i), fingerprint, path=path)
        start = perf_counter()
        assert window.model.thumbnail(page) is None
        while window.model.thumbnail(page) is None:
            QApplication.processEvents()
            if perf_counter() - start > 5:
                raise TimeoutError("Thumbnail missing")
            sleep(0.0005)
        times.append(1000 * (perf_counter() - start))
    return summary(times)


def run(root, pages, count):
    rows = [make_pair(i) for i in range(pages)]
    (root / "remake" / "remake_projects").mkdir(parents=True)
    window = Window(root / "config" / "settings.json", root)
    window.paths[2].setText(str(root))
    window.show()
    try:
        result = {"thumbnail_ms": thumbnails(window, root, count)}
        window.model.thumbnail = lambda page: None
        window.matched((rows, [row.top for row in rows]))
        QApplication.processEvents()
        with patch.object(Workspace, "render", return_value=prepared_result()):
            result.update(measure(window, count))
        result.update(interactions(window, count))
        # Bind actual files so the page cache has to validate both input fingerprints.
        image = root / "thumb.jpg"
        fields = dict(path=image, content_fingerprint=digest(image))
        for i, pair in enumerate(rows[:2]):
            rows[i] = replace(pair, raw=replace(pair.raw, **fields), top=replace(pair.top, **fields))
        window.matched((rows, [row.top for row in rows]))
        QApplication.processEvents()
        with patch.object(Workspace, "render", return_value=prepared_result()) as render:
            result["warm_navigation"] = measure(window, count, render)
            result["warm_navigation"]["render_calls"] = render.call_count
        if os.name == "nt":
            from tools.reference.editor_checks import memory
            result.update(memory())
        return result
    finally:
        window.close()
        window.tasks.pool.shutdown(wait=True)
        window.model.pool.shutdown(wait=True)
        window.files.pool.shutdown(wait=True)
        window.saves.pool.shutdown(wait=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=1000)
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    if args.pages < 2 or args.count < 1:
        parser.error("Require >=2 pages and >=1 measured switch")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication([])
    root = Path(__file__).resolve().parents[2] / ".local" / ("ui-" + uuid4().hex)
    result = run(root, args.pages, args.count)
    print(json.dumps(dict(platform=app.platformName(), pages=args.pages, **result), indent=2))


if __name__ == "__main__":
    main()
