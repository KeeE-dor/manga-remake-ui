"""CPU-only synthetic editor benchmark. Pass a fresh directory, then use
editor_load.rs on its page.mrp. No input folders or inference are needed.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr
import json
import os
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from PIL import Image
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QApplication

from manga_remake.application import batch
from manga_remake.application.workflow import Pair
from manga_remake.domain.types import PageLayers, PageRef, PairDecision
from manga_remake.engines.blend import blend_soft_alpha
from manga_remake.storage.files import digest, open_project, project_bytes, json_bytes
from manga_remake.ui.pages import _project_key
from manga_remake.ui.window import Window


def fixture(root):
    y, x = np.ogrid[:2880, :2030]
    paper = np.where(((x // 127 + y // 233) % 2) == 0, 235, 210).astype(np.uint8)
    paper[(x % 127 < 5) | (y % 233 < 6)] = 24
    raw = np.repeat(paper[..., None], 3, axis=2)
    top = 255 - raw
    mask = np.where((x % 307 < 87) & (y % 229 < 72), 255, 0).astype(np.uint8)
    flat = blend_soft_alpha(raw, top, mask)
    layers = PageLayers(raw, top, mask, None, flat, edit_version=1)
    pairs = []
    for i in range(3):
        def make(kind, image):
            path = root / kind / f"{i:03d}.png"
            path.parent.mkdir(exist_ok=True)
            Image.fromarray(image).save(path)
            return PageRef(kind, path.name, path.stem, digest(path), path=path)
        a, b = make("raw", raw), make("top", top)
        pairs.append(Pair(a, b, PairDecision.auto(a.page_id, b.page_id, .98)))
    mask.tofile(root / "mask.bin")
    flat.tofile(root / "flat.bin")
    (root / "page.mrp").write_bytes(project_bytes(layers, pairs[0].raw, pairs[0].top))
    return pairs, layers


def stats(times):
    return dict(n=len(times), p50=round(float(np.median(times)), 2),
                p95=round(float(np.percentile(times, 95, method="inverted_cdf")), 2),
                worst=round(max(times), 2))


def measure(action, count=20):
    times = []
    for i in range(count + 3):
        start = perf_counter()
        action(i)
        if i >= 3:
            times.append((perf_counter() - start) * 1000)
    return stats(times)


def benchmark(root):
    app = QApplication.instance() or QApplication([])
    pairs, layers = fixture(root)
    project = root / "page.mrp"
    _, checked = open_project(project)
    assert np.array_equal(layers.flattened, checked.flattened)
    assert np.array_equal(layers.mask, checked.mask)
    report = dict(platform=app.platformName(), pixels="exact",
                  mrp_ms=measure(lambda _: open_project(project)))
    win = Window(root / "config" / "settings.json", root)
    win.resize(1440, 960)

    def reject_render(*args):
        raise AssertionError("benchmark requires a saved page")

    win._render_preview = reject_render
    paints = []
    win.canvas.firstPainted.connect(lambda: paints.append(perf_counter()))

    def wait(predicate):
        timeout = perf_counter() + 15
        while not predicate():
            app.processEvents()
            sleep(.0005)
            if perf_counter() > timeout or win.last:
                raise RuntimeError(str(win.last or "timeout"))
    try:
        for field, folder in zip(win.paths, ("raw", "top", "out")):
            (root / folder).mkdir(exist_ok=True)
            field.setText(str(root / folder))
        win.show()
        app.processEvents()
        cfg = win.values()[0]
        for pair in pairs:
            paths = batch._paths(pair, root / "out", cfg, "render", "")
            for path in paths.values():
                path.parent.mkdir(parents=True, exist_ok=True)
            paths["project"].write_bytes(project_bytes(layers, pair.raw, pair.top))
            paths["receipt"].write_bytes(json_bytes(dict(complete=True, version=batch.VERSION,
                key=_project_key(pair, cfg, root, layers), files={"project": digest(paths["project"])})))
        win.matched((pairs, [pair.top for pair in pairs]))
        start = perf_counter()
        win.preview(browse=True)
        wait(lambda: not win.tasks.current and not win.files.pending)
        wait(lambda: paints)
        report["first_page_ms"] = round((paints[0] - start) * 1000, 2)
        assert win.active_page.proof
        routes = []
        flip_times = []
        def flip(i, evict=False):
            dest = (win.current() + 1) % 3
            if evict:
                wait(lambda: not win.files.pending)
                win.pages.discard(pairs[dest].raw.page_id)
            paints.clear()
            start = perf_counter()
            win.step(dest - win.current())
            wait(lambda: paints and not win.tasks.current and win.canvas.doc is not None)
            if i >= 3:
                routes.append(win._page_route)
                flip_times.append((paints[-1] - start) * 1000)
            app.processEvents()
            assert win.canvas.doc.raw == pairs[dest].raw and win.active_page.proof
        for i in range(23):
            flip(i)
        report["routes"] = {route: routes.count(route) for route in set(routes)}
        report["flip_to_paint_ms"] = stats(flip_times)
        routes.clear()
        flip_times.clear()
        for i in range(23):
            flip(i, evict=True)
        assert routes == ["mrp"] * 20, routes
        report["uncached_to_paint_ms"] = stats(flip_times)
        wait(lambda: not win.files.pending)
        report["window"] = [win.width(), win.height()]
        report["dpr"] = win.devicePixelRatioF()
        report["canvas"] = [win.canvas.width(), win.canvas.height()]
        def zoom(i):
            win._zoom_step(1.08 if i % 2 == 0 else 1 / 1.08)
            win.canvas.repaint()
            win.ref_canvas.repaint()
            app.processEvents()
        report["zoom_ms"] = measure(zoom, 40)
        canvas = win.canvas
        canvas.fit()
        canvas.hardness = 50
        canvas.pen = (900, 1536)
        def stroke(i):
            canvas.segment(canvas.transform().map(QPointF(900 + (i+1)*8, 1536)))
            app.processEvents()
        report["brush_ms"] = measure(stroke, 40)
        canvas.pen = None
        canvas.doc.finish()
        assert not np.array_equal(canvas.doc.mask, layers.mask)
        assert np.array_equal(canvas.doc.composite, blend_soft_alpha(
            canvas.doc.layers.base, canvas.doc.layers.top, canvas.doc.mask))
        canvas.history()
        assert np.array_equal(canvas.doc.composite, layers.flattened)
        canvas.doc.confirm(canvas.doc.version)
        return report
    finally:
        win.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["MANGA_LAYOUT_FORCE_CPU"] = "1"
    with (args.root / "editor.log").open("w", encoding="utf-8") as log, redirect_stderr(log):
        print(json.dumps(benchmark(args.root)))
