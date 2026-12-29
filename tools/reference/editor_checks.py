"""Native-window brush stress, batch and recovery probes. Synthetic fixtures only."""
import ctypes
from time import perf_counter
import numpy as np
from PyQt6.QtCore import Qt,QPointF
from PyQt6.QtTest import QTest

from manga_remake.storage.files import open_project


def memory():
    import torch
    stats = (ctypes.c_size_t*16)()
    stats[0] = 72
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),
                                                     ctypes.byref(stats),72):
        raise OSError("process memory unavailable")
    return dict(peak_rss=stats[1],rss=stats[2],gpu_peak_allocated=torch.cuda.max_memory_allocated(),
                gpu_allocated=torch.cuda.memory_allocated())


def strokes(w):
    c = w.canvas
    center = QPointF(c.rect().center())
    for factor in (1000,.0001):
        c.magnify(center,factor)
        assert abs(c.position(center)[0]-192)<=1
    c.fit()
    frames = []
    for i in range(100):
        start = perf_counter()
        c.value = 255 if i%2==0 else 0
        p = c.transform().map(QPointF(254,255)).toPoint()
        end = c.transform().map(QPointF(266+i%30,261)).toPoint()
        QTest.mousePress(c,Qt.MouseButton.LeftButton,pos=p)
        QTest.mouseMove(c,end)
        QTest.mouseRelease(c,Qt.MouseButton.LeftButton,pos=end)
        QTest.qWait(1)
        frames.append((perf_counter()-start)*1000)
    assert c.doc.version>=99
    c.history()
    assert c.doc.mask[255,255]==255
    c.history(True)
    assert c.doc.mask[255,255]==0
    return dict(samples=len(frames),p50_ms=float(np.median(frames)),p95_ms=float(np.percentile(frames,95)),
                over_16ms=sum(v>1000/60 for v in frames))


def check(w,root,wait,accept):
    w.stack.setCurrentIndex(0)
    w.paths[2].setText(str(root/"batch"))
    w.table.selectRow(0)
    w.preview()
    wait(w)
    assert w.canvas.doc
    metrics = dict(start=memory(),brush=strokes(w))
    latest = w.canvas.doc.mask.copy()
    w.step(1)
    wait(w)
    for _ in range(300):
        if not w.saves.pending:
            break
        QTest.qWait(20)
    assert not w.saves.pending and not w.saves.failed
    np.testing.assert_array_equal(latest,open_project(w.saves.last_path)[1].mask)
    w.step(-1)
    wait(w)
    w.controls.fields["mask","mask_coverage"].setCurrentIndex(0)
    t = perf_counter()
    w.preview()
    wait(w)
    metrics["switch_ms"] = (perf_counter()-t)*1000
    reports = w.canvas.doc.layers.reports
    assert reports[0].cache_hit and reports[1].cache_hit
    metrics["reused_geometry_layout"] = True
    w.stack.setCurrentIndex(0)
    for expected in ("processed","reused"):
        accept("继续")
        w.export(True)
        wait(w)
        assert w.result["ok"] and w.result["summary"][expected]==2,w.message
        metrics[expected] = w.result["summary"]
        metrics["peak_pages"] = max(metrics.get("peak_pages",0),w.flow.peak)
    metrics["before_clear"] = memory()
    w.clear_cache()
    wait(w)
    metrics["after_clear"] = memory()
    return metrics
