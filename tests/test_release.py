"""P9 release-readiness unit tests and negative fault-injection proofs."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.reference.release_checks import (
    audit_production_sources,
    audit_release_dir,
    check_decoy_clean,
    evaluate_p9_report,
    load_packaging_module,
    sha256_file,
    summarize_series,
)

boot = load_packaging_module("boot")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_mini_release(dest: Path, *, with_models: bool = False) -> Path:
    """Create a minimal structurally valid release directory for fast audit & fault tests."""
    dest.mkdir(parents=True, exist_ok=True)
    for folder in (
        "config",
        "logs",
        "models",
        "python",
        "python/Lib/site-packages/opencv_python_headless-4.14.0.94.dist-info",
        "python/Lib/site-packages/PyQt6/Qt6/plugins/platforms",
        "python/Lib/site-packages/onnxruntime/capi",
        "src/manga_remake/inference",
    ):
        (dest / folder).mkdir(parents=True, exist_ok=True)
    (dest / "python/Lib/site-packages/opencv_python_headless-4.14.0.94.dist-info/METADATA").write_text(
        "Metadata-Version: 2.1\nName: opencv-python-headless\nVersion: 4.14.0.94\n",
        encoding="utf-8",
    )
    for rel, content in (
        ("LICENSE", b"MIT License\n"),
        ("THIRD_PARTY_NOTICES.md", b"# Notices\n"),
        ("boot.py", b"# boot\n"),
        ("start.cmd", b"@echo off\r\nsetlocal\r\nexit /b 0\r\n"),
        ("python/python.exe", b"MZ"),
        ("python/python312.dll", b"MZ"),
        ("python/vcruntime140.dll", b"MZ"),
        ("python/vcruntime140_1.dll", b"MZ"),
        ("python/Lib/site-packages/PyQt6/Qt6/plugins/platforms/qwindows.dll", b"MZ"),
        ("python/Lib/site-packages/onnxruntime/capi/onnxruntime_pybind11_state.pyd", b"MZ"),
        ("src/manga_remake/__main__.py", b"def main(): return 0\n"),
    ):
        (dest / rel).write_bytes(content)

    model_a = b"fake-onnx-model-bytes"
    model_b = b"fake-external-data-bytes"
    if with_models:
        (dest / "models/xfeat_backbone.onnx").write_bytes(model_a)
        (dest / "models/xfeat_backbone.onnx.data").write_bytes(model_b)
    manifest = {
        "models": {
            "xfeat_backbone.onnx": {
                "size": len(model_a),
                "sha256": sha256_file(dest / "models/xfeat_backbone.onnx") if with_models else "0" * 64,
            },
            "xfeat_backbone.onnx.data": {
                "size": len(model_b),
                "sha256": sha256_file(dest / "models/xfeat_backbone.onnx.data") if with_models else "1" * 64,
            },
        }
    }
    (dest / "src/manga_remake/inference/models_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (dest / "runtime-lock.json").write_text(
        json.dumps({"opencv-python-headless": "4.14.0.94"}, indent=2) + "\n", encoding="utf-8"
    )
    (dest / "PACKAGE_MANIFEST.json").write_text(
        json.dumps({"models_included": with_models}, indent=2) + "\n", encoding="utf-8"
    )
    _rewrite_sums(dest)
    return dest


def _rewrite_sums(dest: Path) -> None:
    sums = dest / "SHA256SUMS.txt"
    rows = [
        f"{sha256_file(p)}  {p.relative_to(dest).as_posix()}"
        for p in sorted(dest.rglob("*"))
        if p.is_file() and p != sums
    ]
    sums.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")


def test_packaging_dir_does_not_shadow_pypi_packaging():
    from packaging import version

    assert not (PROJECT_ROOT / "packaging" / "__init__.py").exists()
    assert version.parse("2.0.0") > version.parse("1.1.0")


def test_production_source_audit_passes_and_rejects_injected_faults(tmp_path):
    res = audit_production_sources(PROJECT_ROOT / "src")
    assert res["passed"] is True and res["scanned_files"] > 50 and not res["issues"]

    for tag, bad_code in (
        ("tools_import", "import tools.verify\n"),
        ("subprocess_import", "import subprocess\n"),
        ("rs_literal", 'ROOT = "Z:/fixture/manga-remake-rs"\n'),
        ("conda_literal", 'PY = "Z:\\\\Anaconda\\\\envs\\\\fixture\\\\python.exe"\n'),
        ("directml_literal", 'DLL = "DirectML.dll"\n'),
    ):
        fake = tmp_path / tag / "manga_remake"
        fake.mkdir(parents=True)
        (fake / "bad.py").write_text(bad_code, encoding="utf-8")
        out = audit_production_sources(tmp_path / tag)
        assert out["passed"] is False and out["issues"], f"Expected failure for {tag}"


def test_mini_release_passes_both_variants(tmp_path):
    skel = _make_mini_release(tmp_path / "skel", with_models=False)
    full = _make_mini_release(tmp_path / "full", with_models=True)
    res_s = audit_release_dir(skel, expect_models=False, verify_sums=True)
    res_f = audit_release_dir(full, expect_models=True, verify_sums=True)
    assert res_s["passed"] is True and res_s["models_checked"] == 0, res_s
    assert res_f["passed"] is True and res_f["models_checked"] == 2, res_f


@pytest.mark.parametrize("fault", [
    "lf_start_cmd",
    "missing_license",
    "missing_qwindows",
    "dual_opencv",
    "opencv_5x",
    "lock_drift",
    "leaked_log",
    "leaked_settings",
    "leaked_directml",
    "leaked_mrp",
    "leaked_pycache",
    "leaked_top_tools",
    "model_in_skeleton",
    "missing_companion_model",
    "corrupted_model_byte",
    "tampered_checksum",
    "unindexed_extra_file",
])
def test_release_audit_rejects_every_injected_violation(tmp_path, fault):
    with_models = fault in ("missing_companion_model", "corrupted_model_byte")
    dest = _make_mini_release(tmp_path / fault, with_models=with_models)
    rehash = True
    if fault == "lf_start_cmd":
        (dest / "start.cmd").write_bytes(b"@echo off\nexit /b 0\n")
    elif fault == "missing_license":
        (dest / "LICENSE").unlink()
    elif fault == "missing_qwindows":
        (dest / "python/Lib/site-packages/PyQt6/Qt6/plugins/platforms/qwindows.dll").unlink()
    elif fault == "dual_opencv":
        extra = dest / "python/Lib/site-packages/opencv_python-4.14.0.94.dist-info"
        extra.mkdir()
        (extra / "METADATA").write_text("Metadata-Version: 2.1\nName: opencv-python\nVersion: 4.14.0.94\n", "utf-8")
    elif fault == "opencv_5x":
        meta = dest / "python/Lib/site-packages/opencv_python_headless-4.14.0.94.dist-info/METADATA"
        meta.write_text("Metadata-Version: 2.1\nName: opencv-python-headless\nVersion: 5.0.0\n", "utf-8")
        (dest / "runtime-lock.json").write_text('{"opencv-python-headless": "5.0.0"}\n', "utf-8")
    elif fault == "lock_drift":
        (dest / "runtime-lock.json").write_text('{"opencv-python-headless": "4.99.0"}\n', "utf-8")
    elif fault == "leaked_log":
        (dest / "logs/app.log").write_text("leaked\n", "utf-8")
    elif fault == "leaked_settings":
        (dest / "config/settings.json").write_text("{}\n", "utf-8")
    elif fault == "leaked_directml":
        (dest / "DirectML.dll").write_bytes(b"MZ")
    elif fault == "leaked_mrp":
        (dest / "sample.mrp").write_bytes(b"MRP1")
    elif fault == "leaked_pycache":
        pc = dest / "src/manga_remake/__pycache__"
        pc.mkdir()
        (pc / "x.pyc").write_bytes(b"\x00")
    elif fault == "leaked_top_tools":
        (dest / "tools").mkdir()
        (dest / "tools/verify.py").write_text("# leaked\n", encoding="utf-8")
    elif fault == "model_in_skeleton":
        (dest / "models/extra.onnx").write_bytes(b"onnx")
    elif fault == "missing_companion_model":
        (dest / "models/xfeat_backbone.onnx.data").unlink()
    elif fault == "corrupted_model_byte":
        (dest / "models/xfeat_backbone.onnx").write_bytes(b"corrupted-same-length!")
    elif fault == "tampered_checksum":
        (dest / "boot.py").write_bytes(b"# tampered after sums\n")
        rehash = False
    elif fault == "unindexed_extra_file":
        (dest / "extra.txt").write_text("surprise\n", "utf-8")
        rehash = False
    if rehash:
        _rewrite_sums(dest)
    res = audit_release_dir(dest, expect_models=with_models, verify_sums=True)
    assert res["passed"] is False and res["issues"], f"Audit failed to catch {fault}"


def test_boot_isolation_flags_and_rotating_log_sink(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError):
        boot.setup()
    cleaned, opts = boot._extract_boot_flags(["boot.py", "--force-cpu", "--check-launch", "--qt-scale", "1.5", "--log-level", "warn", "gui"])
    assert cleaned == ["boot.py", "gui"]
    assert opts == {"force_cpu": True, "check_launch": True, "qt_scale": "1.5", "log_level": "warn"}

    monkeypatch.setattr(boot, "MAX_LOG_BYTES", 120)
    sink = boot.RotatingLogSink(tmp_path, level="info")
    # Split one structured log line across multiple write() chunks.
    line = '@INFER_LOG {"level":"info","event":"chunked_ok","page":1}\n'
    sink.write(line[:15])
    sink.write(line[15:])
    sink.flush()
    assert "chunked_ok" in (tmp_path / "events.jsonl").read_text("utf-8")
    for i in range(6):
        sink.write(f'@INFER_LOG {{"level":"info","event":"rot_{i}","pad":"{"x"*40}"}}\n')
    sink.flush()
    assert (tmp_path / "events.jsonl").is_file()
    assert (tmp_path / "events.jsonl.1").is_file()
    assert (tmp_path / "events.jsonl.4").is_file()
    assert not (tmp_path / "events.jsonl.5").exists()
    assert (tmp_path / "app.log").is_file()


def test_decoy_clean_and_benchmark_stats(tmp_path):
    (tmp_path / "AppData" / "Roaming").mkdir(parents=True)
    (tmp_path / "AppData" / "Local").mkdir(parents=True)
    shader = tmp_path / "UserProfile" / "AppData" / "Local" / "NVIDIA" / "DXCache" / "ok.bin"
    shader.parent.mkdir(parents=True)
    shader.write_bytes(b"ok")
    assert check_decoy_clean(tmp_path) == []
    leak = tmp_path / "AppData" / "Roaming" / "bad.json"
    leak.write_text("{}", encoding="utf-8")
    assert check_decoy_clean(tmp_path) == ["APPDATA:bad.json"]

    stats = summarize_series([1.0, 1.02, 0.99, 1.01, 1.0, 1.03, 0.98, 1.01, 4.5])
    assert stats["n"] == 9 and stats["outlier_count"] == 1 and stats["outliers"] == [4.5]
    with pytest.raises(ValueError):
        summarize_series([])


def _healthy_p9_full_report() -> dict:
    bench_side = {"cold_startup_s": {"n": 3}, "hot": {"total_s": {"n": 9}}}
    return {
        "executed_test_count": 100,
        "skips": False,
        "tests": {"passed": True},
        "source_audit": {"passed": True},
        "skeleton_package": {"passed": True},
        "full_package": {"passed": True},
        "clean_room": {"passed": True},
        "device_matrix": {
            "passed": True,
            "platforms": {
                "windows_cpu": "verified",
                "windows_cuda": "verified",
                "windows_directml": "unverified",
                "macos_mps": "unverified",
                "macos_coreml": "unverified",
                "linux_cuda": "unverified",
                "linux_cpu": "unverified",
            },
        },
        "standalone_e2e": {"passed": True},
        "benchmark": {
            "passed": True,
            "cpu": {"rust": bench_side, "python": bench_side},
            "cuda": {"rust": bench_side, "python": bench_side},
        },
        "rollback_drill": {"passed": True, "legacy_reopen_pixel_diff": 0, "originals_intact": True},
    }


@pytest.mark.parametrize("mutation", [
    "zero_tests",
    "skipped",
    "source_audit_fail",
    "skeleton_fail",
    "full_pkg_fail",
    "clean_room_fail",
    "device_matrix_fail",
    "mislabeled_mps",
    "e2e_fail",
    "bench_fail",
    "bench_short_samples",
    "bench_short_cold",
    "rollback_pixel_diff",
    "rollback_originals_mutated",
])
def test_p9_gate_rejects_every_injected_report_failure(mutation):
    ok_code, ok_fails = evaluate_p9_report(_healthy_p9_full_report(), profile="full")
    assert ok_code == 0 and ok_fails == []

    rep = copy.deepcopy(_healthy_p9_full_report())
    if mutation == "zero_tests":
        rep["executed_test_count"] = 0
    elif mutation == "skipped":
        rep["skips"] = True
    elif mutation == "source_audit_fail":
        rep["source_audit"]["passed"] = False
    elif mutation == "skeleton_fail":
        rep["skeleton_package"]["passed"] = False
    elif mutation == "full_pkg_fail":
        rep["full_package"]["passed"] = False
    elif mutation == "clean_room_fail":
        rep["clean_room"]["passed"] = False
    elif mutation == "device_matrix_fail":
        rep["device_matrix"]["passed"] = False
    elif mutation == "mislabeled_mps":
        rep["device_matrix"]["platforms"]["macos_mps"] = "verified"
    elif mutation == "e2e_fail":
        rep["standalone_e2e"]["passed"] = False
    elif mutation == "bench_fail":
        rep["benchmark"]["passed"] = False
    elif mutation == "bench_short_samples":
        rep["benchmark"]["cuda"]["python"]["hot"]["total_s"]["n"] = 2
    elif mutation == "bench_short_cold":
        rep["benchmark"]["cpu"]["rust"]["cold_startup_s"]["n"] = 1
    elif mutation == "rollback_pixel_diff":
        rep["rollback_drill"]["legacy_reopen_pixel_diff"] = 1
    elif mutation == "rollback_originals_mutated":
        rep["rollback_drill"]["originals_intact"] = False

    code, fails = evaluate_p9_report(rep, profile="full")
    assert code != 0 and fails, f"P9 gate failed to catch {mutation}"


def test_launch_probe_cannot_report_ready_on_dll_failure(tmp_path, monkeypatch, capsys):
    def broken():
        raise ImportError("DLL load failed while importing _imaging")
    monkeypatch.setattr(boot, "_probe_runtime", broken)
    assert boot._check_launch(tmp_path) == 1
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert not data["ok"] and data["code"] == "runtime_load_failed"
    assert "launch_failed" in captured.err and "_imaging" in data["detail"]


def test_packaging_is_included_in_source_identity(tmp_path):
    import subprocess
    from tools.verify import _source_identity
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path/"packaging").mkdir()
    path = tmp_path/"packaging"/"boot.py"
    path.write_text("a = 1", encoding="utf8")
    before = _source_identity(tmp_path)
    path.write_text("a = 2", encoding="utf8")
    assert before["source_sha256"] != _source_identity(tmp_path)["source_sha256"]
