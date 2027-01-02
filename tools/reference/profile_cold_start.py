"""Cold-start GUI stall timeline profiler & 005/006 dual-mode real-model benchmark.

Correlates 5 ms Qt GUI heartbeat gaps against Python GC callbacks, lazy imports,
ONNX session creation, Koharu/RoMa model loading, main-thread paint/attach work,
time-to-first-interactive, and GPU VRAM / process RSS.
"""
from __future__ import annotations

import argparse
import builtins
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from time import perf_counter, sleep
import traceback
from uuid import uuid4

import numpy as np


_HEAVY_IMPORT_PREFIXES = (
    "onnxruntime",
    "torch",
    "timm",
    "safetensors",
    "cv2",
    "scipy",
    "PIL",
    "manga_remake.layout",
    "manga_remake.vendor_vision",
    "manga_remake.engines",
)


class TimelineTracer:
    """Thread-safe monotonic timeline for phases, GC pauses, imports, and GUI stalls."""

    def __init__(self, t0: float) -> None:
        self.t0 = t0
        self.main_tid = threading.get_ident()
        self._lock = threading.Lock()
        self.phases: list[dict] = []
        self.active_phases: dict[int, list[dict]] = {}
        self.gc_events: list[dict] = []
        self._gc_open: dict[tuple[int, int], dict] = {}
        self.imports: list[dict] = []
        self._orig_import = None
        self._gc_cb = None

    def ms(self, t: float | None = None) -> float:
        return round(((perf_counter() if t is None else t) - self.t0) * 1000.0, 2)

    def begin_phase(self, name: str, **meta) -> dict:
        tid = threading.get_ident()
        entry = {
            "name": name,
            "start_ms": self.ms(),
            "end_ms": None,
            "duration_ms": None,
            "tid": tid,
            "main": tid == self.main_tid,
            **meta,
        }
        with self._lock:
            self.phases.append(entry)
            self.active_phases.setdefault(tid, []).append(entry)
        return entry

    def end_phase(self, entry: dict) -> None:
        end = self.ms()
        entry["end_ms"] = end
        entry["duration_ms"] = round(end - entry["start_ms"], 2)
        with self._lock:
            stack = self.active_phases.get(entry["tid"])
            if stack and entry in stack:
                stack.remove(entry)

    def install_gc_hook(self) -> None:
        def _cb(phase: str, info: dict) -> None:
            gen = int(info.get("generation", -1))
            tid = threading.get_ident()
            key = (tid, gen)
            now = self.ms()
            with self._lock:
                if phase == "start":
                    ev = {
                        "gen": gen,
                        "start_ms": now,
                        "end_ms": None,
                        "duration_ms": None,
                        "tid": tid,
                        "main": tid == self.main_tid,
                    }
                    self._gc_open[key] = ev
                    self.gc_events.append(ev)
                elif phase == "stop":
                    ev = self._gc_open.pop(key, None)
                    if ev is not None:
                        ev["end_ms"] = now
                        ev["duration_ms"] = round(now - ev["start_ms"], 2)
                        ev["collected"] = int(info.get("collected", 0))
                        ev["uncollectable"] = int(info.get("uncollectable", 0))

        self._gc_cb = _cb
        gc.callbacks.append(_cb)

    def install_import_hook(self) -> None:
        orig = builtins.__import__
        self._orig_import = orig
        seen: set[str] = set()

        def _traced_import(name, globals=None, locals=None, fromlist=(), level=0):
            watch = (
                level == 0
                and name not in seen
                and any(name == p or name.startswith(p + ".") for p in _HEAVY_IMPORT_PREFIXES)
            )
            if not watch:
                return orig(name, globals, locals, fromlist, level)
            seen.add(name)
            start = self.ms()
            tid = threading.get_ident()
            try:
                return orig(name, globals, locals, fromlist, level)
            finally:
                end = self.ms()
                dur = round(end - start, 2)
                if dur >= 15.0:
                    with self._lock:
                        self.imports.append(
                            {
                                "module": name,
                                "start_ms": start,
                                "end_ms": end,
                                "duration_ms": dur,
                                "main": tid == self.main_tid,
                            }
                        )

        builtins.__import__ = _traced_import

    def uninstall(self) -> None:
        if self._orig_import is not None:
            builtins.__import__ = self._orig_import
            self._orig_import = None
        if self._gc_cb is not None and self._gc_cb in gc.callbacks:
            gc.callbacks.remove(self._gc_cb)
            self._gc_cb = None

    def correlate_interval(self, start_ms: float, end_ms: float) -> dict:
        def overlaps(ev: dict) -> bool:
            ev_end = ev["end_ms"] if ev["end_ms"] is not None else end_ms + 1.0
            return ev["start_ms"] <= end_ms and ev_end >= start_ms

        with self._lock:
            phases = [
                {
                    "name": p["name"],
                    "main": p["main"],
                    "start_ms": p["start_ms"],
                    "end_ms": p["end_ms"],
                    "duration_ms": p["duration_ms"],
                    **({k: v for k, v in p.items() if k in ("model_id", "page", "mode")}),
                }
                for p in self.phases
                if overlaps(p)
            ]
            gcs = [
                {
                    "gen": g["gen"],
                    "main": g["main"],
                    "start_ms": g["start_ms"],
                    "end_ms": g["end_ms"],
                    "duration_ms": g["duration_ms"],
                    "collected": g.get("collected", 0),
                }
                for g in self.gc_events
                if overlaps(g)
            ]
            imps = [i for i in self.imports if overlaps(i)]
        return {"phases": phases, "gc": gcs, "imports": imps}


def _wrap_method(cls, attr: str, tracer: TimelineTracer, label: str, extra_fn=None):
    orig = getattr(cls, attr)

    def wrapped(*args, **kwargs):
        meta = extra_fn(*args, **kwargs) if extra_fn else {}
        entry = tracer.begin_phase(label, **meta)
        try:
            return orig(*args, **kwargs)
        finally:
            tracer.end_phase(entry)

    setattr(cls, attr, wrapped)
    return orig


def _capture_worker_stacks(main_tid: int) -> list[str]:
    frames = sys._current_frames()
    stacks: list[str] = []
    for tid, frame in frames.items():
        if tid == main_tid or tid == threading.get_ident():
            continue
        tb = traceback.extract_stack(frame, limit=6)
        top = " -> ".join(f"{Path(f.filename).name}:{f.lineno}:{f.name}" for f in tb[-4:])
        stacks.append(f"tid={tid}: {top}")
    return stacks


def _vram_snapshot(win=None) -> dict:
    if win is not None and getattr(win, "tasks", None) and getattr(win.tasks, "work", None):
        work = win.tasks.work
        if hasattr(work, "vram_stats"):
            remote = work.vram_stats()
            if remote:
                return remote
    info: dict = {}
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            info["torch_alloc_mb"] = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
            info["torch_max_alloc_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            info["torch_max_reserved_mb"] = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
            info["cuda_used_mb"] = round((total_b - free_b) / (1024 * 1024), 1)
            info["cuda_total_mb"] = round(total_b / (1024 * 1024), 1)
    except Exception as exc:
        info["vram_error"] = str(exc)
    return info


class HeartbeatMonitor:
    """5 ms Qt GUI heartbeat recorder with stall correlation and stack capture."""

    def __init__(self, window, tracer: TimelineTracer, stall_threshold_ms: float = 30.0) -> None:
        from PyQt6.QtCore import QTimer, Qt

        self.tracer = tracer
        self.threshold = float(stall_threshold_ms)
        self.gaps: list[float] = []
        self.stalls: list[dict] = []
        self.last = perf_counter()
        self.timer = QTimer(window)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.beat)
        self.timer.start(5)

    def reset(self) -> None:
        self.gaps = []
        self.stalls = []
        self.last = perf_counter()

    def beat(self) -> None:
        now = perf_counter()
        gap_ms = (now - self.last) * 1000.0
        prev = self.last
        self.last = now
        self.gaps.append(gap_ms)
        if gap_ms >= self.threshold:
            start_ms = self.tracer.ms(prev)
            end_ms = self.tracer.ms(now)
            corr = self.tracer.correlate_interval(start_ms, end_ms)
            self.stalls.append(
                {
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "gap_ms": round(gap_ms, 2),
                    "phases": corr["phases"],
                    "gc": corr["gc"],
                    "imports": corr["imports"],
                    "worker_stacks_at_exit": _capture_worker_stacks(self.tracer.main_tid),
                }
            )

    def stop(self) -> None:
        self.timer.stop()

    def stats(self) -> dict:
        arr = np.asarray(self.gaps or [0.0], dtype=np.float64)
        return {
            "beats": len(self.gaps),
            "median_gap_ms": round(float(np.median(arr)), 2),
            "p95_gap_ms": round(float(np.percentile(arr, 95)), 2),
            "p99_gap_ms": round(float(np.percentile(arr, 99)), 2),
            "max_gap_ms": round(float(np.max(arr)), 2),
            "over_50ms": int(np.sum(arr > 50.0)),
            "over_100ms": int(np.sum(arr > 100.0)),
        }


def _find_page_row(win, stem: str) -> int:
    for r in range(win.proxy.rowCount()):
        src = win.proxy.mapToSource(win.proxy.index(r, 0)).row()
        pair = win.pairs.rows[src]
        if Path(pair.raw.display_name).stem == stem or Path(pair.raw.relative_path).stem == stem:
            return r
    raise RuntimeError(f"Page {stem!r} not found in matched rows")


def _wait_idle(win, app, timeout_s: float = 120.0) -> None:
    deadline = perf_counter() + timeout_s
    while win.tasks.current or win.files.pending or win.saves.pending:
        app.processEvents()
        if perf_counter() > deadline:
            raise TimeoutError("Timed out waiting for UI tasks")
        sleep(0.001)
    app.processEvents()
    if win.last:
        raise RuntimeError(f"UI task failed: {win.last!r}") from win.last


def _run_preview_case(win, app, hb: HeartbeatMonitor, stem: str, coverage_idx: int, *, browse: bool = False) -> dict:
    row = _find_page_row(win, stem)
    win.table.selectRow(row)
    cov = win.controls.fields["mask", "mask_coverage"]
    if cov.currentIndex() != coverage_idx:
        cov.setCurrentIndex(coverage_idx)
    app.processEvents()

    hb.reset()
    t0 = perf_counter()
    win.preview(browse=browse)
    _wait_idle(win, app, timeout_s=180.0)
    hb.beat()
    elapsed_s = round(perf_counter() - t0, 3)

    doc = win.canvas.doc
    assert doc is not None, f"Preview {stem} produced no doc"
    nonzero = int(np.count_nonzero(doc.mask))
    canvas_eq = bool(np.array_equal(doc.composite, doc.layers.flattened))
    state = win.active_page.state if win.active_page else ""
    devices = list(win.active_page.devices) if win.active_page else []
    return {
        "page": stem,
        "coverage": "text" if coverage_idx == 0 else "bubble",
        "elapsed_s": elapsed_s,
        "nonzero_mask_px": nonzero,
        "status": state,
        "devices": devices,
        "canvas_equals_composite": canvas_eq,
        "heartbeat": hb.stats(),
        "stalls": list(hb.stalls),
        "vram": _vram_snapshot(win),
    }


def _run_hot_ops(win, app, hb: HeartbeatMonitor, count: int) -> dict:
    from PyQt6.QtCore import QPointF

    hb.reset()
    t0 = perf_counter()
    canvas = win.canvas
    assert canvas.doc is not None
    row_005 = _find_page_row(win, "005")
    row_006 = _find_page_row(win, "006")
    for i in range(count):
        op = i % 5
        if op == 0:
            win.sidebar.nav_buttons[2].click()
            win.controls.tab_bar.set_current_index(i % 4)
            app.processEvents()
            win.sidebar.nav_buttons[1].click()
        elif op == 1:
            win._zoom_step(1.18 if (i // 5) % 2 == 0 else 1.0 / 1.18)
        elif op == 2:
            canvas.hardness = 50
            canvas.pen = (300, 300)
            pt = canvas.transform().map(QPointF(320 + (i % 6) * 8, 300))
            canvas.segment(pt)
            canvas.pen = None
            canvas.doc.finish()
            canvas.doc.change(False)  # undo synthetic stroke
            canvas.doc.confirm(canvas.doc.version)
        elif op == 3:
            win.ed_mask_btn.click()
            canvas.repaint()
            win.ed_mask_btn.click()
            canvas.repaint()
        else:
            target_row = row_005 if (i // 5) % 2 == 0 else row_006
            win.table.selectRow(target_row)
            win.preview(browse=True)
            _wait_idle(win, app, timeout_s=30.0)
        app.processEvents()
    hb.beat()
    return {
        "ops": count,
        "elapsed_s": round(perf_counter() - t0, 3),
        "heartbeat": hb.stats(),
        "stalls": list(hb.stalls),
    }


def run_single_cold(
    raw_dir: Path,
    top_dir: Path,
    models_dir: Path,
    hot_ops: int,
    *,
    platform: str = "offscreen",
    full_regression: bool = True,
    worker_mode: str = "process",
) -> dict:
    t0 = perf_counter()
    tracer = TimelineTracer(t0)
    tracer.install_gc_hook()
    tracer.install_import_hook()

    os.environ["QT_QPA_PLATFORM"] = platform
    os.environ["MANGA_UI_WORKER_MODE"] = "inproc" if worker_mode in ("inproc", "warmup") else "process"
    from PyQt6.QtWidgets import QApplication

    from manga_remake.application.workflow import Workspace
    from manga_remake.editor.canvas import Canvas
    from manga_remake.inference.layout_service import LayoutInferenceService
    from manga_remake.inference.onnx_service import OnnxSessionManager
    from manga_remake.ui.window import Window
    from manga_remake.ui.worker_proc import RemoteWorkspace

    if worker_mode in ("inproc", "warmup"):
        _wrap_method(OnnxSessionManager, "get_session", tracer, "onnx.get_session",
                     lambda self, model_id, **kw: {"model_id": model_id})
        _wrap_method(OnnxSessionManager, "_create_session_with_policy", tracer, "onnx.create_session",
                     lambda self, path, spec, dev: {"model_id": spec.model_id})
        _wrap_method(LayoutInferenceService, "get_detector", tracer, "layout.get_detector")
        _wrap_method(LayoutInferenceService, "get_roma", tracer, "layout.get_roma")
        _wrap_method(LayoutInferenceService, "detect_layout", tracer, "layout.detect_layout")
        _wrap_method(LayoutInferenceService, "predict_roma_correspondence", tracer, "layout.predict_roma")
        _wrap_method(Workspace, "match", tracer, "workspace.match")
        _wrap_method(Workspace, "render", tracer, "workspace.render",
                     lambda self, pair, *a, **kw: {"page": pair.raw.display_name})
    else:
        _wrap_method(RemoteWorkspace, "match", tracer, "remote.match")
        _wrap_method(RemoteWorkspace, "render", tracer, "remote.render",
                     lambda self, pair, *a, **kw: {"page": pair.raw.display_name})
    _wrap_method(Window, "_accept_preview", tracer, "ui.accept_preview")
    _wrap_method(Canvas, "attach", tracer, "ui.canvas_attach")
    _wrap_method(Canvas, "paintEvent", tracer, "ui.canvas_paint")

    app = QApplication.instance() or QApplication([])
    run_root = Path(__file__).resolve().parents[2] / ".local" / ("cold-" + uuid4().hex)
    out_dir = run_root / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    win = Window(run_root / "config" / "settings.json", models_dir)
    win.paths[0].setText(str(raw_dir))
    win.paths[1].setText(str(top_dir))
    win.paths[2].setText(str(out_dir))
    win.show()
    app.processEvents()
    first_interactive_ms = round((perf_counter() - t0) * 1000.0, 2)

    hb = HeartbeatMonitor(win, tracer, stall_threshold_ms=30.0)
    warmup_stats = None
    try:
        # Name match first (instant, deterministic pairing for 005/006)
        idx = win.strategy.findData("name")
        if idx >= 0:
            win.strategy.setCurrentIndex(idx)
        win.match()
        _wait_idle(win, app, timeout_s=60.0)

        if worker_mode == "warmup":
            hb.reset()
            tw = perf_counter()

            def _warmup_job(w, _t, _n, _u, _p):
                from manga_remake.engines.mask import build_page_graph
                from manga_remake.inference.layout_service import LayoutInferenceService

                w.sessions().get_session("ctd.onnx")
                if w.layout is None:
                    w.layout = LayoutInferenceService(w.models, **w.options)
                w.layout.get_detector()
                w.layout.get_roma()
                if w.graph is None:
                    w.graph = build_page_graph(w.sessions(), w.layout)

            win.submit("warmup", _warmup_job, lambda _: None)
            _wait_idle(win, app, timeout_s=120.0)
            hb.beat()
            warmup_stats = {
                "elapsed_s": round(perf_counter() - tw, 3),
                "heartbeat": hb.stats(),
                "stalls": list(hb.stalls),
            }

        cases = [_run_preview_case(win, app, hb, "005", 0, browse=False)]
        if full_regression:
            cases.append(_run_preview_case(win, app, hb, "005", 1, browse=False))
            cases.append(_run_preview_case(win, app, hb, "006", 0, browse=False))
            cases.append(_run_preview_case(win, app, hb, "006", 1, browse=False))

        hot = _run_hot_ops(win, app, hb, hot_ops) if hot_ops > 0 else None
        mem = {}
        if os.name == "nt":
            from tools.reference.editor_checks import memory

            mem = memory()

        # Summarize significant phases & GC pauses
        heavy_phases = [p for p in tracer.phases if (p["duration_ms"] or 0) >= 25.0]
        gc_by_gen = {}
        for gen in (0, 1, 2):
            evs = [g for g in tracer.gc_events if g["gen"] == gen and g["duration_ms"] is not None]
            gc_by_gen[f"gen{gen}"] = {
                "count": len(evs),
                "max_ms": round(max((g["duration_ms"] for g in evs), default=0.0), 2),
                "total_ms": round(sum(g["duration_ms"] for g in evs), 2),
            }

        return {
            "worker_mode": worker_mode,
            "platform": app.platformName(),
            "first_interactive_ms": first_interactive_ms,
            "warmup": warmup_stats,
            "cold_005_text": cases[0],
            "cases": cases,
            "hot_ops": hot,
            "gc_summary": gc_by_gen,
            "heavy_imports": tracer.imports,
            "heavy_phases_count": len(heavy_phases),
            "top_phases": sorted(heavy_phases, key=lambda p: p["duration_ms"] or 0, reverse=True)[:12],
            "vram_final": _vram_snapshot(win),
            "memory": mem,
        }
    finally:
        hb.stop()
        tracer.uninstall()
        win.close()
        for pool in (win.tasks.pool, win.model.pool, win.files.pool, win.saves.pool):
            pool.shutdown(wait=True)
        import shutil

        shutil.rmtree(run_root, ignore_errors=True)


def run_multi(args) -> dict:
    runs = []
    for idx in range(args.cold_runs):
        cmd = [
            sys.executable,
            "-m",
            "tools.reference.profile_cold_start",
            "--single-cold",
            "--raw-dir",
            str(args.raw_dir),
            "--top-dir",
            str(args.top_dir),
            "--models-dir",
            str(args.models_dir),
            "--platform",
            args.platform,
            "--worker-mode",
            args.worker_mode,
            "--hot-ops",
            str(args.hot_ops if idx == 0 else 0),
        ]
        if idx > 0 and not args.all_cases_each_run:
            cmd.append("--cold-only")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=240)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Cold run {idx + 1} failed rc={proc.returncode}:\n{proc.stderr[-1500:]}"
            )
        # Extract JSON block from stdout
        out = proc.stdout.strip()
        start = out.find("{")
        runs.append(json.loads(out[start:]))

    cold_max_gaps = [r["cold_005_text"]["heartbeat"]["max_gap_ms"] for r in runs]
    cold_over50 = [r["cold_005_text"]["heartbeat"]["over_50ms"] for r in runs]
    first_inter = [r["first_interactive_ms"] for r in runs]
    vram_peaks = [r["vram_final"].get("cuda_used_mb", 0.0) for r in runs]
    return {
        "cold_runs": len(runs),
        "cold_max_gap_ms": cold_max_gaps,
        "cold_max_gap_median_ms": round(float(np.median(cold_max_gaps)), 2),
        "cold_max_gap_worst_ms": round(float(np.max(cold_max_gaps)), 2),
        "cold_over_50ms_total": int(sum(cold_over50)),
        "cold_over_50ms_per_run": cold_over50,
        "first_interactive_ms": first_inter,
        "first_interactive_median_ms": round(float(np.median(first_inter)), 2),
        "cuda_used_mb_per_run": vram_peaks,
        "hot_ops": runs[0]["hot_ops"],
        "regression_005_006": [
            {k: c[k] for k in ("page", "coverage", "elapsed_s", "nonzero_mask_px", "status", "devices", "canvas_equals_composite", "heartbeat")}
            for c in runs[0]["cases"]
        ],
        "runs": runs,
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=project_root / "测试图集" / "底图")
    parser.add_argument("--top-dir", type=Path, default=project_root / "测试图集" / "顶图")
    parser.add_argument("--models-dir", type=Path, default=project_root / "models")
    parser.add_argument("--platform", default="offscreen")
    parser.add_argument("--worker-mode", choices=("process", "inproc", "warmup"), default="process")
    parser.add_argument("--single-cold", action="store_true")
    parser.add_argument("--cold-only", action="store_true")
    parser.add_argument("--cold-runs", type=int, default=5)
    parser.add_argument("--hot-ops", type=int, default=20)
    parser.add_argument("--all-cases-each-run", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.single_cold:
        result = run_single_cold(
            args.raw_dir,
            args.top_dir,
            args.models_dir,
            args.hot_ops,
            platform=args.platform,
            full_regression=not args.cold_only,
            worker_mode=args.worker_mode,
        )
    else:
        result = run_multi(args)

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
