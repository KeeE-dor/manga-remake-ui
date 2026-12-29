"""P9 release acceptance checks: packaging, clean-room, device matrix, E2E, benchmarks, rollback."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from tools.reference.cli_checks import fixture as small_fixture

_REPO_ROOT = Path(__file__).resolve().parents[2]


def load_packaging_module(name: str):
    """Load `packaging/<name>.py` by file path without shadowing PyPI's `packaging`."""
    mod_name = f"_manga_packaging_{name}"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    path = _REPO_ROOT / "packaging" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load packaging module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


_AUDIT = load_packaging_module("audit")
_BUILD = load_packaging_module("build")
audit_production_sources = _AUDIT.audit_production_sources
audit_release_dir = _AUDIT.audit_release_dir
sha256_file = _AUDIT.sha256_file
assemble = _BUILD.assemble

ALLOWED_DECOY_PROFILE_PREFIXES = (
    "appdata\\local\\d3dscache\\",
    "appdata\\local\\nvidia\\",
    "appdata\\local\\amd\\dxcache\\",
    "appdata\\local\\intel\\shadercache\\",
)
STRIP_ENV_PREFIXES = (
    "PYTHON",
    "CONDA_",
    "VIRTUAL_ENV",
    "MANGA_",
    "CARGO",
    "RUSTUP",
    "QT_",
    "HF_",
    "TORCH_",
)


def summarize_series(values: list[float]) -> dict[str, Any]:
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


def build_sandbox_env(decoy_root: Path, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build a stripped process environment free of host Python, Conda, and Rust toolchains."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(STRIP_ENV_PREFIXES)}
    win = os.environ.get("SystemRoot") or r"C:\Windows"
    env["PATH"] = f"{win}\\System32;{win}"
    for sub in ("AppData\\Roaming", "AppData\\Local", "UserProfile", "Temp", "CudaCache"):
        (decoy_root / sub).mkdir(parents=True, exist_ok=True)
    env["APPDATA"] = str(decoy_root / "AppData" / "Roaming")
    env["LOCALAPPDATA"] = str(decoy_root / "AppData" / "Local")
    env["USERPROFILE"] = str(decoy_root / "UserProfile")
    env["HOME"] = str(decoy_root / "UserProfile")
    env["TEMP"] = str(decoy_root / "Temp")
    env["TMP"] = str(decoy_root / "Temp")
    env["CUDA_CACHE_PATH"] = str(decoy_root / "CudaCache")
    env["CUDA_CACHE_DISABLE"] = "1"
    if extra_env:
        env.update(extra_env)
    return env


def check_decoy_clean(decoy_root: Path) -> list[str]:
    """Return any unexpected files written to decoy AppData/LocalAppData/UserProfile."""
    leaks: list[str] = []
    checks = (
        (decoy_root / "AppData" / "Roaming", "APPDATA", ()),
        (decoy_root / "AppData" / "Local", "LOCALAPPDATA", ()),
        (decoy_root / "UserProfile", "USERPROFILE", ALLOWED_DECOY_PROFILE_PREFIXES),
    )
    for folder, label, allowed in checks:
        if not folder.is_dir():
            continue
        for item in folder.rglob("*"):
            if not item.is_file():
                continue
            rel = str(item.relative_to(folder)).lower()
            if any(rel.startswith(prefix) for prefix in allowed):
                continue
            leaks.append(f"{label}:{rel}")
    return leaks


def run_sandboxed(
    cmd: list[str],
    *,
    cwd: Path,
    decoy_root: Path,
    timeout: int = 300,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=build_sandbox_env(decoy_root, extra_env),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr, round(time.monotonic() - t0, 3)


def run_with_job_peak_memory(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int = 600,
) -> tuple[int, str, str, int]:
    """Run a child command inside a Win32 Job Object to capture tree-wide peak memory."""
    class _BasicLimit(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rt", "wt", "ot")]

    class _ExtendedLimit(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimit),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    k32 = ctypes.windll.kernel32
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.OpenProcess.restype = wintypes.HANDLE
    job = k32.CreateJobObjectW(None, None)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    attached = False
    hproc = k32.OpenProcess(0x001F0FFF, False, proc.pid)
    if job and hproc:
        attached = bool(k32.AssignProcessToJobObject(job, hproc))
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        peak_bytes = 0
        if attached:
            info = _ExtendedLimit()
            if k32.QueryInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info), None):
                peak_bytes = int(info.PeakJobMemoryUsed or info.PeakProcessMemoryUsed)
        return proc.returncode, stdout, stderr, peak_bytes
    finally:
        if hproc:
            k32.CloseHandle(hproc)
        if job:
            k32.CloseHandle(job)


def build_benchmark_fixture(root: Path, *, pages: int = 3, size: tuple[int, int] = (800, 1200)) -> Path:
    """Create deterministic synthetic manga-like pages (base + translation) for benchmarking."""
    w, h = size
    raw_dir, top_dir = root / "base", root / "translation"
    raw_dir.mkdir(parents=True, exist_ok=True)
    top_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(1, pages + 1):
        img = Image.new("RGB", (w, h), "white")
        draw = ImageDraw.Draw(img)
        draw.rectangle((30, 30, w - 30, h // 2 - 20), outline="black", width=4)
        draw.rectangle((30, h // 2 + 20, w - 30, h - 30), outline="black", width=4)
        for y in range(60, h - 60, 48):
            draw.line((50, y, w - 50, y + (idx * 7 % 19)), fill=(220, 220, 220), width=2)
        draw.ellipse((90, 90, 390, 330), fill="white", outline="black", width=4)
        draw.ellipse((420, h // 2 + 70, 720, h // 2 + 310), fill="white", outline="black", width=4)
        for folder, msg in ((raw_dir, f"JP{idx}"), (top_dir, f"ZH{idx}")):
            page = img.copy()
            pen = ImageDraw.Draw(page)
            pen.text((170, 180), msg, fill="black", font_size=44)
            pen.text((500, h // 2 + 160), msg, fill="black", font_size=44)
            page.save(folder / f"{idx:03d}.png")
    return root


def ensure_rust_probe_example(project_root: Path, example_name: str) -> Path:
    target_dir = project_root / ".local" / "rust_ref_target"
    manifest = project_root / "tools" / "reference" / "rust_ref_probe" / "Cargo.toml"
    exe = target_dir / "release" / "examples" / f"{example_name}.exe"
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--example",
            example_name,
            "--manifest-path",
            str(manifest),
            "--target-dir",
            str(target_dir),
        ],
        cwd=str(project_root),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    if not exe.is_file():
        raise FileNotFoundError(f"Built probe missing: {exe}")
    return exe


def verify_clean_room(skeleton_pkg: Path, full_pkg: Path, run_dir: Path) -> dict[str, Any]:
    """Verify isolated startup, offline missing-models hint, special-char paths, and zero host leaks."""
    neutral = run_dir / "neutral_cwd"
    neutral.mkdir(parents=True, exist_ok=True)
    decoy_skel = run_dir / "decoy_skeleton"
    decoy_full = run_dir / "decoy_full"

    sk_doc_rc, sk_doc_out, _, _ = run_sandboxed(
        ["cmd.exe", "/d", "/c", "call", str(skeleton_pkg / "start.cmd"), "doctor"],
        cwd=neutral,
        decoy_root=decoy_skel,
    )
    sk_gui_rc, sk_gui_out, _, _ = run_sandboxed(
        ["cmd.exe", "/d", "/c", "call", str(skeleton_pkg / "start.cmd"), "gui", "--check-launch"],
        cwd=neutral,
        decoy_root=decoy_skel,
    )
    sk_gui_json = json.loads(sk_gui_out.strip().splitlines()[-1])
    sk_leaks = check_decoy_clean(decoy_skel)
    sk_logs = (skeleton_pkg / "logs" / "app.log").is_file() and (skeleton_pkg / "logs" / "events.jsonl").is_file()

    fl_doc_rc, fl_doc_out, fl_doc_err, fl_doc_s = run_sandboxed(
        ["cmd.exe", "/d", "/c", "call", str(full_pkg / "start.cmd"), "doctor"],
        cwd=neutral,
        decoy_root=decoy_full,
    )
    fl_doc_json = json.loads(fl_doc_out.strip().splitlines()[-1]) if fl_doc_out.strip() else {}
    fl_gui_rc, fl_gui_out, _, _ = run_sandboxed(
        ["cmd.exe", "/d", "/c", "call", str(full_pkg / "start.cmd"), "gui", "--check-launch"],
        cwd=neutral,
        decoy_root=decoy_full,
    )
    fl_gui_json = json.loads(fl_gui_out.strip().splitlines()[-1]) if fl_gui_out.strip() else {}
    fl_leaks = check_decoy_clean(decoy_full)
    special_path_ok = all(ch in str(full_pkg) for ch in (" ", "[", "]", "漫"))

    passed = (
        sk_doc_rc == 1
        and sk_gui_rc == 2
        and sk_gui_json.get("code") == "missing_models"
        and len(sk_gui_json.get("missing", [])) == 7
        and sk_logs
        and not sk_leaks
        and fl_doc_rc == 0
        and fl_doc_json.get("ok") is True
        and fl_gui_rc == 0
        and fl_gui_json.get("code") == "ready"
        and fl_gui_json.get("qt_platform") == "windows"
        and not fl_leaks
        and special_path_ok
    )
    return {
        "passed": passed,
        "special_path_checked": special_path_ok,
        "skeleton": {
            "doctor_exit": sk_doc_rc,
            "gui_check_exit": sk_gui_rc,
            "missing_count": len(sk_gui_json.get("missing", [])),
            "logs_written": sk_logs,
            "decoy_leaks": sk_leaks,
        },
        "full_candidate": {
            "doctor_exit": fl_doc_rc,
            "doctor_elapsed_s": fl_doc_s,
            "doctor_ok": fl_doc_json.get("ok"),
            "python_version": fl_doc_json.get("python"),
            "gui_check_exit": fl_gui_rc,
            "gui_code": fl_gui_json.get("code"),
            "qt_platform": fl_gui_json.get("qt_platform"),
            "decoy_leaks": fl_leaks,
            "stderr_tail": fl_doc_err[-300:] if fl_doc_rc != 0 else "",
        },
    }


def verify_forced_cpu(full_pkg: Path, fixture: Path, run_dir: Path) -> dict[str, Any]:
    """Exercise the launcher override with default GPU preferences and a real ONNX session."""
    plan = run_dir / "forced_cpu_plan.json"
    rc, _, err, elapsed = run_sandboxed(
        ["cmd.exe", "/d", "/c", "call", str(full_pkg / "start.cmd"), "--force-cpu", "match",
         "--raw", str(fixture / "base"), "--top", str(fixture / "translation"),
         "--settings", str(run_dir / "forced_defaults.json"), "--strategy", "model", "--plan", str(plan)],
        cwd=run_dir, decoy_root=run_dir / "decoy_device",
    )
    events = [json.loads(line.removeprefix("@INFER_LOG ")) for line in err.splitlines()
              if line.startswith("@INFER_LOG ")]
    sessions = [event for event in events if event.get("event") == "onnx_session_loaded"]
    passed = rc == 0 and plan.is_file() and bool(sessions) and all(
        event["requested_device"] == event["actual_device"] == "cpu"
        and event["providers"] == ["CPUExecutionProvider"] for event in sessions)
    return dict(passed=passed, exit_code=rc, elapsed_s=elapsed, sessions=sessions)


def verify_device_matrix(full_pkg: Path, project_root: Path, run_dir: Path) -> dict[str, Any]:
    """Run CPU, CUDA, VRAM release, and strict fallback checks inside the standalone package."""
    fx = run_dir / "device_fixture"
    fx.mkdir(parents=True, exist_ok=True)
    small_fixture(fx)
    forced = verify_forced_cpu(full_pkg, fx, run_dir)
    out_json = run_dir / "device_matrix.json"
    probe_script = project_root / "tools" / "reference" / "standalone_gui_probe.py"
    decoy = run_dir / "decoy_device"
    rc, stdout, stderr, elapsed = run_sandboxed(
        [
            str(full_pkg / "python" / "python.exe"),
            "-I",
            "-B",
            "-X",
            "utf8",
            str(probe_script),
            "device-matrix",
            "--package",
            str(full_pkg),
            "--fixture",
            str(fx),
            "--out",
            str(out_json),
        ],
        cwd=run_dir,
        decoy_root=decoy,
        timeout=300,
    )
    leaks = check_decoy_clean(decoy)
    data = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
    data["exit_code"] = rc
    data["elapsed_s"] = elapsed
    data["decoy_leaks"] = leaks
    if rc != 0:
        data["stderr_tail"] = stderr[-800:]
    data["forced_cpu"] = forced
    data["passed"] = rc == 0 and bool(data.get("passed")) and forced["passed"] and not leaks
    return data


def verify_standalone_e2e(
    full_pkg: Path,
    project_root: Path,
    rollback_probe: Path,
    run_dir: Path,
) -> dict[str, Any]:
    """Run full CLI + native Qt desktop workflow strictly from the standalone release directory."""
    fx = run_dir / "e2e_fixture"
    build_benchmark_fixture(fx, pages=2, size=(640, 960))
    raw_dir, top_dir = fx / "base", fx / "translation"
    legacy_mrp = fx / "legacy_rust.mrp"
    subprocess.run(
        [str(rollback_probe), "create", str(raw_dir / "001.png"), str(top_dir / "001.png"), str(legacy_mrp)],
        check=True,
        capture_output=True,
        timeout=60,
    )
    decoy = run_dir / "decoy_e2e"
    neutral = run_dir / "e2e_cwd"
    neutral.mkdir(parents=True, exist_ok=True)
    plan = fx / "cli_plan.json"

    cli_steps: list[dict[str, Any]] = []
    for label, cmd_args in (
        ("match", ["match", "--raw", str(raw_dir), "--top", str(top_dir), "--strategy", "name", "--plan", str(plan)]),
        ("render_png", ["render", "--plan", str(plan), "--mode", "text", "--format", "png", "--out", str(fx / "cli_png")]),
        ("render_psd", ["render", "--plan", str(plan), "--mode", "bubble", "--format", "psd", "--out", str(fx / "cli_psd")]),
        ("render_layers", ["render", "--plan", str(plan), "--mode", "text", "--format", "layers", "--out", str(fx / "cli_layers")]),
    ):
        rc, out, err, elapsed = run_sandboxed(
            ["cmd.exe", "/d", "/c", "call", str(full_pkg / "start.cmd"), *cmd_args],
            cwd=neutral,
            decoy_root=decoy,
            timeout=300,
        )
        parsed = json.loads(out.strip().splitlines()[-1]) if out.strip() else {"ok": False}
        cli_steps.append({
            "step": label,
            "exit_code": rc,
            "ok": parsed.get("ok") is True,
            "elapsed_s": elapsed,
            "stderr_tail": err[-400:] if rc != 0 else "",
        })

    gui_out = run_dir / "standalone_gui_e2e.json"
    probe_script = project_root / "tools" / "reference" / "standalone_gui_probe.py"
    gui_rc, _, gui_err, gui_s = run_sandboxed(
        [
            str(full_pkg / "python" / "python.exe"),
            "-I",
            "-B",
            "-X",
            "utf8",
            str(probe_script),
            "gui-e2e",
            "--package",
            str(full_pkg),
            "--fixture",
            str(fx),
            "--legacy-mrp",
            str(legacy_mrp),
            "--out",
            str(gui_out),
        ],
        cwd=neutral,
        decoy_root=decoy,
        timeout=480,
    )
    gui_data = json.loads(gui_out.read_text(encoding="utf-8")) if gui_out.is_file() else {}
    leaks = check_decoy_clean(decoy)
    logs_ok = (full_pkg / "logs" / "app.log").is_file() and (full_pkg / "logs" / "events.jsonl").is_file()
    cli_ok = all(step["exit_code"] == 0 and step["ok"] for step in cli_steps)
    gui_ok = gui_rc == 0 and gui_data.get("passed") is True
    return {
        "passed": cli_ok and gui_ok and logs_ok and not leaks,
        "cli_steps": cli_steps,
        "gui": gui_data,
        "gui_exit_code": gui_rc,
        "gui_elapsed_s": gui_s,
        "gui_stderr_tail": gui_err[-800:] if gui_rc != 0 else "",
        "logs_written": logs_ok,
        "decoy_leaks": leaks,
    }


def _aggregate_bench(raw_samples: list[dict[str, Any]]) -> dict[str, Any]:
    decode_s = [float(s["decode_s"]) for s in raw_samples]
    compute_s = [float(s["compute_s"]) for s in raw_samples]
    write_s = [float(s["write_s"]) for s in raw_samples]
    total_s = [float(s["total_s"]) for s in raw_samples]
    total_sum = sum(total_s)
    return {
        "decode_s": summarize_series(decode_s),
        "compute_s": summarize_series(compute_s),
        "write_s": summarize_series(write_s),
        "total_s": summarize_series(total_s),
        "throughput_pages_per_min": round(len(total_s) / (total_sum / 60.0), 3) if total_sum > 0 else 0.0,
    }


def _run_bench_device(
    device: str,
    full_pkg: Path,
    runtime_dir: Path,
    bench_exe: Path,
    rs_root: Path,
    models_dir: Path,
    project_root: Path,
    fx: Path,
    run_dir: Path,
    *,
    rounds: int = 3,
    cold_runs: int = 3,
) -> dict[str, Any]:
    py_exe = full_pkg / "python" / "python.exe"
    bench_script = project_root / "packaging" / "benchmark.py"
    decoy = run_dir / f"decoy_bench_{device}"
    py_env = build_sandbox_env(decoy)
    rs_tmp = run_dir / f"rs_tmp_{device}"
    rs_tmp.mkdir(parents=True, exist_ok=True)
    rs_env = dict(os.environ)
    rs_env["MANGA_LAYOUT_PYTHON"] = str(runtime_dir / "python.exe")
    rs_env["TEMP"] = str(rs_tmp)
    rs_env["TMP"] = str(rs_tmp)
    rs_dist = rs_root / "dist" / "manga-remake-ui"
    if rs_dist.is_dir():
        rs_env["PATH"] = str(rs_dist) + os.pathsep + rs_env.get("PATH", "")
    if device == "cpu":
        rs_env["MANGA_LAYOUT_FORCE_CPU"] = "1"
    else:
        rs_env.pop("MANGA_LAYOUT_FORCE_CPU", None)

    rs_cold, py_cold = [], []
    for idx in range(cold_runs):
        rs_out = run_dir / f"rs_cold_{device}_{idx}.json"
        rc, _, err, _ = run_with_job_peak_memory(
            [str(bench_exe), str(fx), str(models_dir), "--cold-only", "--out", str(rs_out)],
            cwd=rs_root,
            env=rs_env,
        )
        if rc != 0:
            raise RuntimeError(f"Rust cold bench failed ({device}): {err[-500:]}")
        rs_cold.append(float(json.loads(rs_out.read_text("utf-8"))["startup_s"]))

        py_out = run_dir / f"py_cold_{device}_{idx}.json"
        rc, _, err, _ = run_with_job_peak_memory(
            [
                str(py_exe), "-I", "-B", "-X", "utf8", str(bench_script),
                "--package", str(full_pkg), "--fixture", str(fx),
                "--device", device, "--cold-only", "--out", str(py_out),
            ],
            cwd=run_dir,
            env=py_env,
        )
        if rc != 0:
            raise RuntimeError(f"Python cold bench failed ({device}): {err[-500:]}")
        py_cold.append(float(json.loads(py_out.read_text("utf-8"))["startup_s"]))

    rs_hot_out = run_dir / f"rs_hot_{device}.json"
    rc, _, err, rs_job_peak = run_with_job_peak_memory(
        [str(bench_exe), str(fx), str(models_dir), "--rounds", str(rounds), "--out", str(rs_hot_out)],
        cwd=rs_root,
        env=rs_env,
        timeout=900,
    )
    if rc != 0:
        raise RuntimeError(f"Rust hot bench failed ({device}): {err[-500:]}")
    rs_data = json.loads(rs_hot_out.read_text("utf-8"))

    py_hot_out = run_dir / f"py_hot_{device}.json"
    rc, _, err, py_job_peak = run_with_job_peak_memory(
        [
            str(py_exe), "-I", "-B", "-X", "utf8", str(bench_script),
            "--package", str(full_pkg), "--fixture", str(fx),
            "--device", device, "--rounds", str(rounds), "--out", str(py_hot_out),
        ],
        cwd=run_dir,
        env=py_env,
        timeout=900,
    )
    if rc != 0:
        raise RuntimeError(f"Python hot bench failed ({device}): {err[-500:]}")
    py_data = json.loads(py_hot_out.read_text("utf-8"))

    rs_agg = _aggregate_bench(rs_data["samples"])
    py_agg = _aggregate_bench(py_data["samples"])
    compute_ratio = round(100.0 * py_agg["compute_s"]["median"] / rs_agg["compute_s"]["median"], 2)
    tp_ratio = round(100.0 * py_agg["throughput_pages_per_min"] / rs_agg["throughput_pages_per_min"], 2)
    return {
        "device": device,
        "page_count": int(rs_data["page_count"]),
        "rounds": rounds,
        "rust": {
            "cold_startup_s": summarize_series(rs_cold),
            "hot": rs_agg,
            "peak_job_rss_bytes": rs_job_peak,
        },
        "python": {
            "observed_devices": py_data["observed_devices"],
            "cold_startup_s": summarize_series(py_cold),
            "hot": py_agg,
            "cache_hit_ms": summarize_series(py_data["cache_hit_ms"]),
            "mode_switch_ms": summarize_series(py_data["mode_switch_ms"]),
            "peak_rss_bytes": int(py_data["peak_rss"]),
            "peak_job_rss_bytes": py_job_peak,
            "gpu_peak_allocated_bytes": int(py_data["gpu_peak_allocated"]),
            "gpu_peak_reserved_bytes": int(py_data["gpu_peak_reserved"]),
            "gpu_after_close_bytes": int(py_data["gpu_after_close"]),
        },
        "comparison": {
            "compute_median_ratio_pct": compute_ratio,
            "throughput_ratio_pct": tp_ratio,
            "peak_rss_ratio_pct": round(100.0 * max(py_job_peak, int(py_data["peak_rss"])) / rs_job_peak, 2) if rs_job_peak > 0 else None,
            "mode_switch_median_ms": round(float(np.median(py_data["mode_switch_ms"])), 2),
        },
    }


def verify_benchmark(
    full_pkg: Path,
    runtime_dir: Path,
    bench_exe: Path,
    rs_root: Path,
    models_dir: Path,
    project_root: Path,
    run_dir: Path,
) -> dict[str, Any]:
    """Run identical-machine, identical-fixture Rust vs Python benchmarks on CPU and CUDA."""
    fx = build_benchmark_fixture(run_dir / "bench_fixture", pages=3, size=(640, 960))
    cpu = _run_bench_device("cpu", full_pkg, runtime_dir, bench_exe, rs_root, models_dir, project_root, fx, run_dir)
    cuda = _run_bench_device("cuda", full_pkg, runtime_dir, bench_exe, rs_root, models_dir, project_root, fx, run_dir)
    passed = (
        cpu["rust"]["hot"]["total_s"]["n"] >= 9
        and cpu["python"]["hot"]["total_s"]["n"] >= 9
        and cuda["rust"]["hot"]["total_s"]["n"] >= 9
        and cuda["python"]["hot"]["total_s"]["n"] >= 9
        and "cuda" in cuda["python"]["observed_devices"]
        and cpu["python"]["observed_devices"] == ["cpu"]
    )
    return {"passed": passed, "fixture_pages": 3, "fixture_resolution": "640x960", "cpu": cpu, "cuda": cuda}


def verify_rollback_drill(
    full_pkg: Path,
    rollback_probe: Path,
    legacy_exe: Path | None,
    run_dir: Path,
) -> dict[str, Any]:
    """Side-by-side rollback drill: legacy import -> Python edit -> partial batch -> legacy reopen -> retry."""
    drill = run_dir / "rollback_drill"
    (drill / "inputs").mkdir(parents=True, exist_ok=True)
    raw_dir, top_dir = small_fixture(drill / "inputs")
    for folder in (raw_dir, top_dir):
        Image.new("RGB", (384, 512), "white").save(folder / "002.png")
    orig_hashes = {
        p.relative_to(drill / "inputs").as_posix(): sha256_file(p)
        for p in sorted((drill / "inputs").rglob("*.png"))
    }
    rust_cfg_dir = drill / "rust_config"
    rust_cfg_dir.mkdir(parents=True, exist_ok=True)
    legacy_settings = rust_cfg_dir / "settings.json"
    legacy_settings.write_text('{"jpeg_quality": 87, "legacy_custom": "keep_me"}\n', encoding="utf-8")
    legacy_settings_sha = sha256_file(legacy_settings)

    legacy_mrp = drill / "legacy_v1.mrp"
    subprocess.run(
        [str(rollback_probe), "create", str(raw_dir / "001.png"), str(top_dir / "001.png"), str(legacy_mrp)],
        check=True,
        capture_output=True,
        timeout=60,
    )
    legacy_mrp_sha = sha256_file(legacy_mrp)

    # Standalone Python opens legacy settings + legacy MRP, edits mask, writes new MRP + expected PNGs,
    # and runs a 2-page batch where page 1 finishes and page 2 is cancelled, then resumes cleanly.
    py_script = drill / "drill_py.py"
    py_out_json = drill / "drill_py.json"
    py_script.write_text(
        "\n".join([
            "import json, runpy, sys",
            "from pathlib import Path",
            "import numpy as np",
            "from PIL import Image",
            "pkg, drill = Path(sys.argv[1]), Path(sys.argv[2])",
            "runpy.run_path(str(pkg / 'boot.py'))['setup'](force_cpu=True)",
            "from manga_remake.application.batch import preflight",
            "from manga_remake.application.flow import Flow",
            "from manga_remake.application.workflow import Workspace",
            "from manga_remake.domain.config import ConfigV2",
            "from manga_remake.domain.errors import PipelineStage",
            "from manga_remake.domain.types import PageBusinessStatus, PageLayers, PageOutcome, VersionGuard",
            "from manga_remake.editor import Document",
            "from manga_remake.pipeline import CancelToken",
            "from manga_remake.storage.files import atomic, open_project, project_bytes, settings",
            "from manga_remake.ui.editor import read_document",
            "cfg, orig = settings(drill / 'rust_config' / 'settings.json')",
            "assert cfg.output.jpeg_quality == 87 and orig['legacy_custom'] == 'keep_me'",
            "doc = read_document(drill / 'legacy_v1.mrp')",
            "doc.paint((150, 150), (220, 200), 16, 255)",
            "doc.finish()",
            "edited_mrp = drill / 'python_edited.mrp'",
            "atomic(edited_mrp, project_bytes(doc.freeze(), doc.raw, doc.top))",
            "Image.fromarray(doc.mask).save(drill / 'expected_mask.png')",
            "Image.fromarray(doc.composite).save(drill / 'expected_flat.png')",
            "work = Workspace(ConfigV2())",
            "pairs, _ = work.match(drill / 'inputs' / 'base', drill / 'inputs' / 'translation', 'name')",
            "tok = CancelToken()",
            "seen = []",
            "def partial_render(pair, cancel, inputs):",
            "    cancel.check_cancelled(PipelineStage.ALIGN)",
            "    b = inputs['base_rgb']",
            "    layers = PageLayers(b, 255 - b, np.zeros(b.shape[:2], np.uint8), None, b)",
            "    seen.append(pair.raw.display_name)",
            "    if len(seen) == 1:",
            "        return PageOutcome(pair.raw.page_id, PageBusinessStatus.COMPLETED, VersionGuard('d', 1, 0), (), layers)",
            "    tok.cancel()",
            "    cancel.check_cancelled(PipelineStage.SEGMENT)",
            "    raise AssertionError('unreachable')",
            "work.render_inputs = partial_render",
            "jobs1 = preflight(work, pairs, drill / 'batch_out')",
            "r1 = Flow().run(work, jobs1, 'fail', tok, lambda *a: None)",
            "assert r1['summary']['processed'] == 1 and r1['summary']['cancelled'] == 1",
            "work2 = Workspace(ConfigV2())",
            "work2.render_inputs = lambda p, c, inp: PageOutcome(p.raw.page_id, PageBusinessStatus.COMPLETED, VersionGuard('d2', 1, 0), (), PageLayers(inp['base_rgb'], 255 - inp['base_rgb'], np.zeros(inp['base_rgb'].shape[:2], np.uint8), None, inp['base_rgb']))",
            "pairs2, _ = work2.match(drill / 'inputs' / 'base', drill / 'inputs' / 'translation', 'name')",
            "jobs2 = preflight(work2, pairs2, drill / 'batch_out')",
            "r2 = Flow().run(work2, jobs2, 'fail', CancelToken(), lambda *a: None)",
            "assert r2['summary']['reused'] == 1 and r2['summary']['processed'] == 1",
            "(drill / 'drill_py.json').write_text(json.dumps({'ok': True, 'first': r1['summary'], 'retry': r2['summary']}), encoding='utf-8')",
        ]),
        encoding="utf-8",
    )
    decoy = run_dir / "decoy_rollback"
    rc, _, err, _ = run_sandboxed(
        [str(full_pkg / "python" / "python.exe"), "-I", "-B", "-X", "utf8", str(py_script), str(full_pkg), str(drill)],
        cwd=drill,
        decoy_root=decoy,
        timeout=180,
    )
    if rc != 0:
        raise RuntimeError(f"Rollback Python step failed: {err[-600:]}")
    py_res = json.loads(py_out_json.read_text("utf-8"))

    # Legacy Rust reopens the Python-edited MRP with 0 px difference!
    rs_verify = subprocess.run(
        [
            str(rollback_probe),
            "verify",
            str(drill / "python_edited.mrp"),
            str(drill / "expected_mask.png"),
            str(drill / "expected_flat.png"),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    rs_res = json.loads(rs_verify.stdout.strip().splitlines()[-1])

    # Verify legacy Rust release binary still launches side-by-side if installed.
    legacy_bin_checked = False
    legacy_bin_ok = True
    if legacy_exe is not None and legacy_exe.is_file():
        legacy_bin_checked = True
        b_rc, _, _, _ = run_sandboxed(
            [str(legacy_exe), "--version"],
            cwd=legacy_exe.parent,
            decoy_root=decoy,
            timeout=60,
        )
        legacy_bin_ok = b_rc == 0

    after_hashes = {
        p.relative_to(drill / "inputs").as_posix(): sha256_file(p)
        for p in sorted((drill / "inputs").rglob("*.png"))
    }
    originals_intact = (
        orig_hashes == after_hashes
        and sha256_file(legacy_settings) == legacy_settings_sha
        and sha256_file(legacy_mrp) == legacy_mrp_sha
    )
    leaks = check_decoy_clean(decoy)
    passed = (
        py_res.get("ok") is True
        and rs_res.get("ok") is True
        and rs_res.get("mask_diff_px") == 0
        and rs_res.get("flat_diff_px") == 0
        and originals_intact
        and legacy_bin_ok
        and not leaks
    )
    return {
        "passed": passed,
        "python_partial_then_retry": py_res,
        "legacy_rust_reopen": rs_res,
        "legacy_reopen_pixel_diff": int(rs_res.get("mask_diff_px", 1)) + int(rs_res.get("flat_diff_px", 1)),
        "legacy_exe_checked": legacy_bin_checked,
        "legacy_exe_ok": legacy_bin_ok,
        "originals_intact": originals_intact,
        "decoy_leaks": leaks,
    }


def evaluate_p9_report(report: dict[str, Any], *, profile: str) -> tuple[int, list[str]]:
    """Strict P9 pass/fail gate used by `tools/verify.py` and fault-injection tests."""
    failures: list[str] = []
    executed = int(report.get("executed_test_count", 0))
    if executed <= 0:
        failures.append("zero_executed_tests")
    if report.get("skips") is True:
        failures.append("tests_skipped")
    tests = report.get("tests") or {}
    if tests.get("passed") is not True:
        failures.append("pytest_failed")
    src_audit = report.get("source_audit") or {}
    if src_audit.get("passed") is not True:
        failures.append("source_audit_failed")
    if profile == "fast":
        if failures == ["zero_executed_tests"] or failures == ["tests_skipped"]:
            return 2, failures
        return (0 if not failures else 1), failures

    required_sections = (
        "skeleton_package",
        "full_package",
        "clean_room",
        "device_matrix",
        "standalone_e2e",
        "benchmark",
        "rollback_drill",
    )
    for sec in required_sections:
        data = report.get(sec)
        if not isinstance(data, dict) or data.get("passed") is not True:
            failures.append(f"section_failed:{sec}")
    dm = report.get("device_matrix") or {}
    platforms = dm.get("platforms") or {}
    for unverified_plat in ("windows_directml", "macos_mps", "macos_coreml", "linux_cuda", "linux_cpu"):
        if platforms.get(unverified_plat) != "unverified":
            failures.append(f"unverified_platform_mislabeled:{unverified_plat}")
    bench = report.get("benchmark") or {}
    for dev in ("cpu", "cuda"):
        part = bench.get(dev) or {}
        if ((part.get("rust") or {}).get("hot") or {}).get("total_s", {}).get("n", 0) < 9:
            failures.append(f"benchmark_insufficient_rust_samples:{dev}")
        if ((part.get("python") or {}).get("hot") or {}).get("total_s", {}).get("n", 0) < 9:
            failures.append(f"benchmark_insufficient_python_samples:{dev}")
        if ((part.get("rust") or {}).get("cold_startup_s") or {}).get("n", 0) < 3:
            failures.append(f"benchmark_insufficient_rust_cold:{dev}")
        if ((part.get("python") or {}).get("cold_startup_s") or {}).get("n", 0) < 3:
            failures.append(f"benchmark_insufficient_python_cold:{dev}")
    rb = report.get("rollback_drill") or {}
    if rb.get("legacy_reopen_pixel_diff") != 0 or rb.get("originals_intact") is not True:
        failures.append("rollback_integrity_failed")
    return (0 if not failures else 1), failures


def verify_release_full(
    project_root: Path,
    rs_root: Path,
    run_dir: Path,
) -> dict[str, Any]:
    """Run all P9 full checks: build both variants, clean-room, devices, E2E, benchmark, rollback."""
    runtime_dir = Path(
        os.environ.get("MANGA_PORTABLE_RUNTIME", str(rs_root / "dist" / "python-cache" / "cu130"))
    )
    models_dir = Path(os.environ.get("MANGA_MODELS_DIR", str(rs_root / "models")))
    if not (runtime_dir / "python312.dll").is_file():
        raise FileNotFoundError(f"Standalone CPython 3.12 runtime missing: {runtime_dir}")
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Models directory missing: {models_dir}")

    skeleton_dest = run_dir / "骨架 包 [no-models]" / "MangaRemake"
    full_dest = run_dir / "漫画 重嵌 [v2.0]" / "MangaRemake"
    skeleton_summary = assemble(skeleton_dest, runtime_dir, None, backend="cu130", verify_sums=True)
    skeleton_summary["passed"] = bool(skeleton_summary["audit"]["passed"])
    full_summary = assemble(full_dest, runtime_dir, models_dir, backend="cu130", verify_sums=True)
    full_summary["passed"] = bool(full_summary["audit"]["passed"])

    clean_room = verify_clean_room(skeleton_dest, full_dest, run_dir)
    device_matrix = verify_device_matrix(full_dest, project_root, run_dir)
    rollback_probe = ensure_rust_probe_example(project_root, "p9_rollback")
    bench_exe = ensure_rust_probe_example(project_root, "p9_bench")
    standalone_e2e = verify_standalone_e2e(full_dest, project_root, rollback_probe, run_dir)
    benchmark = verify_benchmark(full_dest, runtime_dir, bench_exe, rs_root, models_dir, project_root, run_dir)
    legacy_exe = rs_root / "dist" / "manga-remake-ui" / "manga-remake-ui.exe"
    rollback_drill = verify_rollback_drill(full_dest, rollback_probe, legacy_exe, run_dir)

    return {
        "runtime_source": str(runtime_dir),
        "skeleton_package": skeleton_summary,
        "full_package": full_summary,
        "clean_room": clean_room,
        "device_matrix": device_matrix,
        "standalone_e2e": standalone_e2e,
        "benchmark": benchmark,
        "rollback_drill": rollback_drill,
    }
