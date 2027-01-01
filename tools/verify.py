"""Unified migration verification entrypoint for Manga Remake 2.0.

Exit codes:
  0 - All required checks passed with non-zero executed test count.
  1 - Assertion, test, or behavior check failed.
  2 - Environment, model, or required evidence is missing/insufficient.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.reference.comparator import compare_against_frozen_baseline, run_fault_injection_calibration
from tools.reference.env_probe import collect_env_probe, probe_models
from tools.reference.khl_capture import (
    run_grayscale_matrix_reference,
    run_legacy_reference_checks,
    run_real_dual_mode_capture,
    run_synthetic_replay_determinism,
)
from tools.reference.synthetic_gen import build_synthetic_manifest, write_synthetic_manifest

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_ENV_MISSING = 2


def _make_run_dir() -> tuple[str, Path]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = PROJECT_ROOT / ".local" / "runs" / f"verify_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return stamp, run_dir


def _run_pytest_p0() -> dict[str, Any]:
    test_file = PROJECT_ROOT / "tests" / "test_p0_comparator.py"
    if not test_file.is_file():
        return {"passed": False, "exit_code": EXIT_ENV_MISSING, "executed": 0, "reason": "test_file_missing"}
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(test_file), "-q"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    executed = _parse_pytest_passed_count(proc.stdout)
    return {
        "passed": proc.returncode == 0 and executed > 0,
        "exit_code": proc.returncode,
        "executed": executed,
        "summary_line": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "",
    }


def _parse_pytest_passed_count(stdout: str) -> int:
    for line in reversed(stdout.splitlines()):
        tokens = line.replace(",", " ").split()
        for idx, tok in enumerate(tokens):
            if tok == "passed" and idx > 0 and tokens[idx - 1].isdigit():
                return int(tokens[idx - 1])
    return 0


def _verify_manifest_matches() -> dict[str, Any]:
    manifest_path = PROJECT_ROOT / "tests" / "fixtures" / "synthetic" / "manifest.json"
    if not manifest_path.is_file():
        return {"passed": False, "reason": "manifest_missing"}
    disk = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = build_synthetic_manifest()
    return {
        "passed": disk == expected and expected["scenario_count"] == 11,
        "scenario_count": disk.get("scenario_count", 0),
        "gray_total": disk.get("grayscale_matrix", {}).get("total_count", 0),
    }


def _run_p0_fast(rs_root: Path, run_dir: Path) -> tuple[int, dict[str, Any]]:
    env = collect_env_probe(rs_root, verify_model_hashes=False, check_ort_session=False)
    manifest_check = _verify_manifest_matches()
    if not manifest_check["passed"] and manifest_check.get("reason") == "manifest_missing":
        write_synthetic_manifest(PROJECT_ROOT / "tests" / "fixtures" / "synthetic" / "manifest.json")
        manifest_check = _verify_manifest_matches()
    gray_res = run_grayscale_matrix_reference(rs_root)
    replay_res = run_synthetic_replay_determinism(rs_root, repeats=3)
    fault_res = run_fault_injection_calibration()
    pytest_res = _run_pytest_p0()
    checks = {
        "manifest": manifest_check,
        "grayscale_matrix": gray_res,
        "synthetic_replay": replay_res,
        "fault_injection": fault_res,
        "pytest": pytest_res,
    }
    executed_tests = int(pytest_res.get("executed", 0)) + int(gray_res.get("total_cases", 0))
    all_ok = all(bool(c.get("passed")) for c in checks.values()) and executed_tests > 0
    exit_code = EXIT_PASS if all_ok else EXIT_FAIL
    report = {
        "phase": "P0",
        "profile": "fast",
        "exit_code": exit_code,
        "executed_test_count": executed_tests,
        "env": env,
        "checks": checks,
    }
    _write_outputs(run_dir, report)
    return exit_code, report


def _resolve_fixture_dirs(args: argparse.Namespace, rs_root: Path) -> tuple[Path, Path]:
    raw_dir = Path(args.raw_dir) if args.raw_dir else (rs_root / "测试图集" / "底图")
    top_dir = Path(args.top_dir) if args.top_dir else (rs_root / "测试图集" / "顶图")
    return raw_dir, top_dir


def _run_p0_full(
    rs_root: Path,
    run_dir: Path,
    freeze_baseline: bool,
    raw_dir: Path,
    top_dir: Path,
) -> tuple[int, dict[str, Any]]:
    fast_code, report = _run_p0_fast(rs_root, run_dir)
    if fast_code != EXIT_PASS:
        return fast_code, report
    models = probe_models(rs_root, verify_hashes=True)
    report["env"] = collect_env_probe(rs_root, verify_model_hashes=True, check_ort_session=True)
    if not models.get("all_ok"):
        report["profile"] = "full"
        report["models_verified"] = models
        report["exit_code"] = EXIT_ENV_MISSING
        _write_outputs(run_dir, report)
        return EXIT_ENV_MISSING, report
    legacy = run_legacy_reference_checks(rs_root, sys.executable, run_dir)
    real_capture = run_real_dual_mode_capture(
        rs_root=rs_root,
        models_dir=rs_root / "models",
        raw_dir=raw_dir,
        top_dir=top_dir,
        private_out_dir=run_dir,
    )
    report["profile"] = "full"
    report["models_verified"] = models
    report["legacy_checks"] = legacy
    report["real_dual_mode"] = real_capture
    real_available = bool(real_capture.get("available"))
    real_passed = bool(real_capture.get("passed"))
    ok = legacy["passed"] and real_available and real_passed
    exit_code = EXIT_PASS if ok else (EXIT_ENV_MISSING if not real_available else EXIT_FAIL)

    baseline_path = PROJECT_ROOT / "docs" / "migration" / "baseline.json"
    if not freeze_baseline and exit_code == EXIT_PASS:
        if not baseline_path.is_file():
            report["baseline_regression"] = {"passed": False, "reason": "baseline_missing"}
            exit_code = EXIT_ENV_MISSING
        else:
            frozen = json.loads(baseline_path.read_text(encoding="utf-8"))
            reg = compare_against_frozen_baseline(frozen, report, max_mask_diff_px=0)
            report["baseline_regression"] = reg
            if not reg["passed"]:
                exit_code = EXIT_FAIL

    report["exit_code"] = exit_code
    _write_outputs(run_dir, report)
    if freeze_baseline and exit_code == EXIT_PASS:
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return exit_code, report


def _run_phase_p0(args: argparse.Namespace, run_dir: Path) -> tuple[int, dict[str, Any]]:
    rs_root = Path(args.rs_root)
    if not rs_root.is_dir():
        report = {"phase": "P0", "profile": args.profile, "exit_code": EXIT_ENV_MISSING, "reason": "rs_root_missing"}
        _write_outputs(run_dir, report)
        return EXIT_ENV_MISSING, report
    if args.profile == "full":
        raw_dir, top_dir = _resolve_fixture_dirs(args, rs_root)
        return _run_p0_full(rs_root, run_dir, freeze_baseline=args.freeze_baseline, raw_dir=raw_dir, top_dir=top_dir)
    return _run_p0_fast(rs_root, run_dir)


def _run_pytest_files(rel_paths: tuple[str, ...]) -> dict[str, Any]:
    targets = [str(PROJECT_ROOT / p) for p in rel_paths]
    if any(not Path(t).is_file() for t in targets):
        return {"passed": False, "exit_code": EXIT_ENV_MISSING, "executed": 0, "reason": "test_file_missing"}
    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", *targets, "-q"],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    executed = _parse_pytest_passed_count(proc.stdout)
    return {
        "passed": proc.returncode == 0 and executed > 0,
        "exit_code": proc.returncode,
        "executed": executed,
        "summary_line": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "",
    }


def _run_p1_isolation_check() -> dict[str, Any]:
    code = (
        "import sys; "
        "import manga_remake, manga_remake.domain, manga_remake.pipeline; "
        "bad = [m for m in ('PyQt6','PySide6','torch','onnxruntime') if m in sys.modules]; "
        "assert not bad, f'forbidden: {bad}'"
    )
    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=30)
    return {"passed": proc.returncode == 0, "exit_code": proc.returncode, "stderr": proc.stderr.strip()}


def _run_p1_replay_check() -> dict[str, Any]:
    src = str(PROJECT_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from dataclasses import replace
    import numpy as np
    from manga_remake.domain import ConfigV2, CropRegion, OutputFormat, PageRef, VersionGuard
    from manga_remake.pipeline import BoundedMemoryCache, FakeMatchStage, SerialPipelineRunner, build_fake_page_graph

    rng = np.random.default_rng(2026)
    base = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    top = base.copy()
    top[2:8, 2:8, :] = 255
    raw_ref = PageRef("raw", "001.png", "001.png", "fp_r", CropRegion.FULL)
    top_ref = PageRef("top", "001.png", "001.png", "fp_t", CropRegion.FULL)
    cache = BoundedMemoryCache(max_entries=16, max_bytes=10 * 1024 * 1024)
    runner = SerialPipelineRunner(ConfigV2(), cache=cache, simulated=True)
    decisions, r_match1 = runner.run_batch_match([raw_ref], [top_ref], FakeMatchStage())
    runner_jpg = SerialPipelineRunner(replace(ConfigV2(), output=replace(ConfigV2().output, output_format=OutputFormat.JPG)), cache=cache, simulated=True)
    _, r_match2 = runner_jpg.run_batch_match([raw_ref], [top_ref], FakeMatchStage())
    graph = build_fake_page_graph()
    out1 = runner.run_page(graph, raw_ref, decisions[0], {"base_rgb": base, "top_rgb": top}, VersionGuard("j1", 1, 0))
    out2 = runner.run_page(graph, raw_ref, decisions[0], {"base_rgb": base, "top_rgb": top}, VersionGuard("j2", 1, 0))
    ok = (
        out1.layers is not None and out2.layers is not None
        and out1.layers.flattened is not None and out2.layers.flattened is not None
        and bool(np.array_equal(out1.layers.flattened, out2.layers.flattened))
        and r_match1.simulated and r_match2.cache_hit
    )
    return {"passed": ok, "export_change_kept_match_cache": r_match2.cache_hit}


def _run_p1_fast(run_dir: Path) -> tuple[int, dict[str, Any]]:
    iso = _run_p1_isolation_check()
    pytest_res = _run_pytest_files(("tests/test_contracts.py", "tests/test_pipeline.py"))
    replay = _run_p1_replay_check()
    checks = {"import_isolation": iso, "pytest": pytest_res, "synthetic_replay": replay}
    executed = int(pytest_res.get("executed", 0))
    ok = all(bool(c.get("passed")) for c in checks.values()) and executed > 0
    exit_code = EXIT_PASS if ok else EXIT_FAIL
    report = {
        "phase": "P1",
        "profile": "fast",
        "exit_code": exit_code,
        "executed_test_count": executed,
        "checks": checks,
    }
    _write_outputs(run_dir, report)
    return exit_code, report


def _run_phase_p1(args: argparse.Namespace, run_dir: Path) -> tuple[int, dict[str, Any]]:
    code, report = _run_p1_fast(run_dir)
    if args.profile == "fast" or code != EXIT_PASS:
        return code, report
    rs_root = Path(args.rs_root)
    if not rs_root.is_dir():
        report["profile"] = "full"
        report["exit_code"] = EXIT_ENV_MISSING
        report["reason"] = "rs_root_missing"
        _write_outputs(run_dir, report)
        return EXIT_ENV_MISSING, report
    p0_code, p0_report = _run_p0_fast(rs_root, run_dir)
    report["profile"] = "full"
    report["p0_regression"] = p0_report
    report["executed_test_count"] = int(report.get("executed_test_count", 0)) + int(p0_report.get("executed_test_count", 0))
    report["exit_code"] = EXIT_PASS if (code == EXIT_PASS and p0_code == EXIT_PASS) else EXIT_FAIL
    _write_outputs(run_dir, report)
    return report["exit_code"], report


def _run_p2_isolation_check() -> dict[str, Any]:
    code = (
        "import sys; "
        "import manga_remake, manga_remake.domain, manga_remake.pipeline, manga_remake.inference; "
        "bad = [m for m in ('PyQt6','PySide6','torch','onnxruntime','cv2') if m in sys.modules]; "
        "assert not bad, f'forbidden: {bad}'"
    )
    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=30)
    return {"passed": proc.returncode == 0, "exit_code": proc.returncode, "stderr": proc.stderr.strip()}


def _run_p2_fast(rs_root: Path, run_dir: Path) -> tuple[int, dict[str, Any]]:
    from tools.reference.p2_khl_diff import run_function_level_replay_diff

    iso = _run_p2_isolation_check()
    pytest_res = _run_pytest_files(
        (
            "tests/test_inference_manifest.py",
            "tests/test_inference_policy.py",
            "tests/test_inference_faults.py",
            "tests/test_migration_guards.py",
        )
    )
    replay_diff = (
        run_function_level_replay_diff(rs_root)
        if rs_root.is_dir()
        else {"passed": False, "reason": "rs_root_missing", "checked_cases": 0}
    )
    checks = {
        "import_isolation": iso,
        "pytest": pytest_res,
        "function_level_compose_diff": replay_diff,
    }
    executed = int(pytest_res.get("executed", 0)) + int(replay_diff.get("checked_cases", 0))
    ok = all(bool(c.get("passed")) for c in checks.values()) and executed > 0
    exit_code = EXIT_PASS if ok else (EXIT_ENV_MISSING if not rs_root.is_dir() else EXIT_FAIL)
    report = {
        "phase": "P2",
        "profile": "fast",
        "exit_code": exit_code,
        "executed_test_count": executed,
        "checks": checks,
    }
    _write_outputs(run_dir, report)
    return exit_code, report


def _run_p2_full_onnx_smoke(models_dir: Path) -> dict[str, Any]:
    src = str(PROJECT_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    import numpy as np
    from manga_remake.inference.onnx_service import ONNX_MODEL_SPECS, OnnxSessionManager

    mgr = OnnxSessionManager(models_dir=models_dir, requested_device="auto", allow_cpu_fallback=True)
    details: dict[str, Any] = {}
    all_ok = True
    try:
        for model_id, spec in sorted(ONNX_MODEL_SPECS.items()):
            dummy = np.zeros(spec.smoke_input_shape, dtype=np.float32)
            out1 = mgr.run_batch(model_id, dummy)
            out2 = mgr.run_batch(model_id, dummy)
            lc = mgr.load_count(model_id)
            ok = lc == 1 and set(out1.keys()) == set(out2.keys())
            all_ok = all_ok and ok
            details[model_id] = {"passed": ok, "load_count": lc, "outputs": sorted(out1.keys())}
    finally:
        diag = mgr.diagnostics()
        mgr.release_all()
    return {"passed": all_ok, "models": details, "diagnostics": diag}


def _load_baseline_pair_fingerprints(baseline_path: Path) -> dict[str, tuple[str, str]]:
    """Map target_id -> (raw_sha256, top_sha256) from baseline.json if present."""
    if not baseline_path.is_file():
        return {}
    try:
        data = json.loads(baseline_path.read_text(encoding="utf-8"))
        real = data.get("real_dual_mode", {})
        files = real.get("target_availability", {}).get("files", [])
        pages = real.get("rust_reference", {}).get("pages", [])
        by_anon = {p.get("anon_id"): p for p in pages if isinstance(p, dict)}
        out: dict[str, tuple[str, str]] = {}
        for f in files:
            tid = f.get("target_id")
            page = by_anon.get(f.get("anon_id"))
            if tid and page and page.get("raw_sha256") and page.get("top_sha256"):
                out[str(tid)] = (str(page["raw_sha256"]), str(page["top_sha256"]))
        return out
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def _locate_required_pair(
    raw_imgs: list[Path],
    top_imgs: list[Path],
    target_id: str,
    expected_fingerprints: dict[str, tuple[str, str]] | None = None,
) -> tuple[Path, Path] | dict[str, Any] | None:
    from tools.reference.khl_capture import _sha256_file_hex

    fp = (expected_fingerprints or {}).get(target_id)
    if fp is not None:
        exp_raw, exp_top = fp
        raw_fp = next((p for p in raw_imgs if _sha256_file_hex(p) == exp_raw), None)
        top_fp = next((p for p in top_imgs if _sha256_file_hex(p) == exp_top), None)
        if raw_fp is not None and top_fp is not None:
            return {"status": "matched", "pair": (raw_fp, top_fp), "fingerprint_verified": True}
        stem_raw = next((p for p in raw_imgs if p.stem == target_id), None)
        stem_top = next((p for p in top_imgs if p.stem == target_id), None)
        if stem_raw is not None or stem_top is not None:
            return {"status": "fingerprint_mismatch", "target_id": target_id, "pair": None, "fingerprint_verified": False}
        return None
    return None


def _run_p2_real_dual_prior_diff(
    rs_root: Path,
    models_dir: Path,
    pairs: dict[str, tuple[Path, Path]],
    opts_text: bytes,
    opts_plain: bytes,
) -> dict[str, Any]:
    from tools.reference.khl_capture import _ctd_predict_prob_rust_exact, _git_head_sha, _read_rgb_in_memory
    from tools.reference.p2_khl_diff import run_khl1_vs_direct_diff
    from manga_remake.inference.layout_service import LayoutInferenceService
    from manga_remake.inference.onnx_service import OnnxSessionManager

    mgr = OnnxSessionManager(models_dir=models_dir, requested_device="auto", allow_cpu_fallback=True)
    svc = LayoutInferenceService(models_dir=models_dir)
    results: dict[str, Any] = {}
    all_ok = True
    ctd_device = "unknown"
    ctd_providers: list[str] = []
    try:
        ctd_cached = mgr.get_session("ctd.onnx")
        ctd_sess = ctd_cached.session
        ctd_device = str(ctd_cached.actual_device)
        ctd_providers = list(ctd_cached.active_providers)
        for tid in ("005", "006"):
            raw_path, top_path = pairs[tid]
            base_rgb = _read_rgb_in_memory(raw_path)
            top_rgb = _read_rgb_in_memory(top_path)
            base_prior = _ctd_predict_prob_rust_exact(
                ctd_sess, base_rgb, tiled_inference=True, tile_size=1024, tile_overlap=192
            )
            top_prior = _ctd_predict_prob_rust_exact(
                ctd_sess, top_rgb, tiled_inference=True, tile_size=1024, tile_overlap=192
            )
            for mode_name, opts in (("TextOnly", opts_text), ("PlainBubble", opts_plain)):
                res = run_khl1_vs_direct_diff(
                    rs_root, models_dir, base_rgb, top_rgb, base_prior, top_prior, opts,
                    use_roma=True, service=svc,
                )
                ok = (
                    res.get("passed") is True
                    and res.get("top_diff_px") == 0
                    and res.get("mask_diff_px") == 0
                    and res.get("text_diff_px") == 0
                    and int(res.get("changed_px", 0)) > 0
                )
                all_ok = all_ok and ok
                results[f"{tid}_{mode_name}"] = res
        det_loads = int(svc.detector_load_count)
        roma_loads = int(svc.roma_load_count)
    finally:
        svc.release_all()
        mgr.release_all()
    cache_ok = det_loads == 1 and roma_loads == 1
    return {
        "available": True,
        "passed": all_ok and cache_ok,
        "ctd_device": ctd_device,
        "ctd_providers": ctd_providers,
        "rs_git_head": _git_head_sha(rs_root),
        "detector_load_count": det_loads,
        "roma_load_count": roma_loads,
        "cases": results,
    }


def _run_p2_full(rs_root: Path, run_dir: Path, raw_dir: Path, top_dir: Path) -> tuple[int, dict[str, Any]]:
    from tools.reference.khl_capture import _scan_dir_images
    from tools.reference.p2_khl_diff import run_khl1_vs_direct_diff
    from tools.reference.synthetic_gen import build_synthetic_scenarios

    raw_imgs = _scan_dir_images(raw_dir)
    top_imgs = _scan_dir_images(top_dir)
    if not raw_imgs or not top_imgs:
        report = {"phase": "P2", "profile": "full", "exit_code": EXIT_ENV_MISSING, "reason": "fixtures_missing"}
        _write_outputs(run_dir, report)
        return EXIT_ENV_MISSING, report
    fast_code, report = _run_p2_fast(rs_root, run_dir)
    if fast_code != EXIT_PASS:
        return fast_code, report
    p1_code, p1_report = _run_p1_fast(run_dir)
    src = str(PROJECT_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from manga_remake.inference.device import probe_device_capabilities
    from manga_remake.inference.manifest import verify_all_models

    models_dir = rs_root / "models"
    manifest_res = verify_all_models(models_dir, strict=False, verify_hash=True)
    device_caps = probe_device_capabilities(models_dir)
    report["profile"] = "full"
    report["p1_regression"] = p1_report
    report["models_verified"] = manifest_res
    report["device_capabilities"] = device_caps
    if not manifest_res.get("all_ok"):
        report["exit_code"] = EXIT_ENV_MISSING
        _write_outputs(run_dir, report)
        return EXIT_ENV_MISSING, report

    expected_fps = _load_baseline_pair_fingerprints(PROJECT_ROOT / "docs" / "migration" / "baseline.json")
    if not {"005", "006"} <= expected_fps.keys():
        report["khl1_diff_real_in_memory"] = {"available": False, "reason": "missing_baseline_fingerprints"}
        report["exit_code"] = EXIT_ENV_MISSING
        _write_outputs(run_dir, report)
        return EXIT_ENV_MISSING, report
    p005 = _locate_required_pair(raw_imgs, top_imgs, "005", expected_fingerprints=expected_fps)
    p006 = _locate_required_pair(raw_imgs, top_imgs, "006", expected_fingerprints=expected_fps)
    mismatches = [
        tid for tid, item in (("005", p005), ("006", p006))
        if isinstance(item, dict) and item.get("status") == "fingerprint_mismatch"
    ]
    if mismatches:
        report["khl1_diff_real_in_memory"] = {"available": True, "passed": False, "reason": "fingerprint_mismatch", "targets": mismatches}
        report["exit_code"] = EXIT_FAIL
        _write_outputs(run_dir, report)
        return EXIT_FAIL, report
    if not raw_imgs or not top_imgs or p005 is None or p006 is None:
        report["khl1_diff_real_in_memory"] = {"available": False, "reason": "missing_required_real_pairs_005_006"}
        report["exit_code"] = EXIT_ENV_MISSING
        _write_outputs(run_dir, report)
        return EXIT_ENV_MISSING, report

    pair_005 = p005["pair"] if isinstance(p005, dict) else p005
    pair_006 = p006["pair"] if isinstance(p006, dict) else p006
    fp_verified = bool(
        isinstance(p005, dict) and p005.get("fingerprint_verified")
        and isinstance(p006, dict) and p006.get("fingerprint_verified")
    )

    onnx_smoke = _run_p2_full_onnx_smoke(models_dir)
    synth = build_synthetic_scenarios()["text_shift"]
    opts_text = bytes([0, 1, 0, 0, 0, 1, 0, 0])
    opts_plain = bytes([0, 1, 0, 0, 0, 1, 1, 0])
    diff_synth_text = run_khl1_vs_direct_diff(
        rs_root, models_dir, synth.base, synth.top, synth.prior, None, opts_text, use_roma=False
    )
    diff_synth_plain = run_khl1_vs_direct_diff(
        rs_root, models_dir, synth.base, synth.top, synth.prior, None, opts_plain, use_roma=False
    )
    real_diff = _run_p2_real_dual_prior_diff(
        rs_root, models_dir, {"005": pair_005, "006": pair_006}, opts_text, opts_plain
    )
    if fp_verified:
        real_diff["fingerprint_verified"] = True

    report["onnx_smoke"] = onnx_smoke
    report["khl1_diff_synthetic"] = {"text_only": diff_synth_text, "plain_bubble": diff_synth_plain}
    report["khl1_diff_real_in_memory"] = real_diff
    report["executed_test_count"] = int(report.get("executed_test_count", 0)) + int(p1_report.get("executed_test_count", 0))
    ok = (
        p1_code == EXIT_PASS
        and bool(onnx_smoke.get("passed"))
        and bool(diff_synth_text.get("passed"))
        and bool(diff_synth_plain.get("passed"))
        and fp_verified and real_diff.get("passed") is True
    )
    report["exit_code"] = EXIT_PASS if ok else EXIT_FAIL
    _write_outputs(run_dir, report)
    return report["exit_code"], report


def _run_phase_p2(args: argparse.Namespace, run_dir: Path) -> tuple[int, dict[str, Any]]:
    rs_root = Path(args.rs_root)
    if args.profile == "full":
        if not rs_root.is_dir():
            report = {"phase": "P2", "profile": "full", "exit_code": EXIT_ENV_MISSING, "reason": "rs_root_missing"}
            _write_outputs(run_dir, report)
            return EXIT_ENV_MISSING, report
        raw_dir, top_dir = _resolve_fixture_dirs(args, rs_root)
        return _run_p2_full(rs_root, run_dir, raw_dir, top_dir)
    return _run_p2_fast(rs_root, run_dir)


def _run_phase_p3(args, run_dir):
    from tools.reference.engine_checks import check_matching, verify_engine
    tests = ("tests/test_match.py", "tests/test_migration_guards.py", "tests/test_pipeline.py")
    return verify_engine(args, run_dir, tests, check_matching)


def _run_phase_p4(args, run_dir):
    from tools.reference.alignment_checks import check_alignment
    from tools.reference.engine_checks import verify_engine
    tests = ("tests/test_align.py", "tests/test_match.py", "tests/test_pipeline.py", "tests/test_inference_policy.py")
    return verify_engine(args, run_dir, tests, check_alignment)


def _source_identity(root):
    """Hash executed source and fixtures independently of the last committed revision."""
    from tools.reference.khl_capture import _git_head_sha

    digest = hashlib.sha256()
    keys = ("src", "tests", "tools", "packaging", "pyproject.toml", "docs/migration/baseline.json",
            "LICENSE", "THIRD_PARTY_NOTICES.md")
    names = subprocess.run(
        ["git", "--no-optional-locks", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *keys],
        cwd=root, capture_output=True, check=True, timeout=15,
    ).stdout
    for name in sorted(set(names.split(b"\x00")) - {b""}):
        path = root / name.decode("utf-8")
        if not path.is_file() or path.is_symlink():
            continue
        digest.update(name + b"\x00")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    status = subprocess.run(
        ["git", "--no-optional-locks", "status", "--porcelain=v1", "-z"],
        cwd=root, capture_output=True, check=True, timeout=15,
    )
    return dict(revision=_git_head_sha(root), source_sha256=digest.hexdigest(), dirty=bool(status.stdout))


def _run_phase_p5(args, run_dir):
    from tools.reference.engine_checks import verify_engine
    from tools.reference.mask_checks import check_masks
    before = _source_identity(PROJECT_ROOT)
    tests = ("tests/test_page_reliability.py", "tests/test_mask.py", "tests/test_blend.py", "tests/test_mask_ctd.py",
             "tests/test_mask_policy.py", "tests/test_align.py",
             "tests/test_match.py", "tests/test_pipeline.py", "tests/test_inference_policy.py")
    if args.profile == "full" and not (args.raw_dir or args.top_dir):
        private = PROJECT_ROOT / ".local" / "p5-samples.json"
        if private.is_file():
            locations = json.loads(private.read_text(encoding="utf8"))
            args.raw_dir, args.top_dir = locations.get("raw_dir"), locations.get("top_dir")
    code, report = verify_engine(args, run_dir, tests, check_masks)
    after = _source_identity(PROJECT_ROOT)
    report.update(before, source_unchanged=before == after)
    if before != after:
        report["source_after"] = after
        code = report["exit_code"] = EXIT_FAIL
    report["skips"] = "skipped" in report["tests"].get("summary_line", "")
    if report["skips"] or not report["executed_test_count"]:
        code = report["exit_code"] = EXIT_ENV_MISSING
    _write_outputs(run_dir, report)
    return code, report


def _run_application_phase(args, run_dir):
    import time
    start = time.monotonic()
    report = dict(phase=args.phase, profile=args.profile, python=sys.version.split()[0],
                  inputs="synthetic", **_source_identity(PROJECT_ROOT))
    try:
        targets = ("tests/test_storage.py", "tests/test_page_reliability.py",
                   "tests/test_match.py", "tests/test_pipeline.py")
        if args.phase in ("P7","P8"):
            targets += ("tests/test_ui.py",)
        if args.phase == "P8":
            targets += ("tests/test_editor.py",)
        tests = _run_pytest_files(targets)
        report.update(tests=tests, executed_test_count=tests["executed"],
                      skips="skipped" in tests.get("summary_line", ""))
        if not tests["passed"] or report["skips"]:
            raise ValueError("Required tests failed or skipped")
        if args.profile == "full":
            models = Path(os.environ.get("MANGA_MODELS_DIR", Path(args.rs_root)/"models"))
            if args.phase in ("P7","P8"):
                from tools.reference.desktop_checks import verify_desktop
                report.update(verify_desktop(run_dir, models, args.phase=="P8"))
            else:
                from tools.reference.cli_checks import verify_storage
                report.update(verify_storage(run_dir, PROJECT_ROOT, models))
        else:
            report["deferred"] = "Hardware and integration checks require full"
        if _source_identity(PROJECT_ROOT)["source_sha256"] != report["source_sha256"]:
            raise ValueError("Source changed during verification")
        code = 0
    except Exception as exc:
        report.update(error=str(exc), failure=type(exc).__name__)
        code = EXIT_ENV_MISSING if isinstance(exc, (FileNotFoundError, ImportError)) else EXIT_FAIL
    report.update(exit_code=code, elapsed_s=round(time.monotonic()-start, 3))
    _write_outputs(run_dir, report)
    return code, report


def _run_phase_p9(args, run_dir):
    import time
    from tools.reference.release_checks import audit_production_sources, evaluate_p9_report, verify_release_full

    start = time.monotonic()
    report = dict(
        phase="P9",
        profile=args.profile,
        python=sys.version.split()[0],
        inputs="synthetic",
        **_source_identity(PROJECT_ROOT),
    )
    try:
        targets = (
            "tests/test_release.py",
            "tests/test_editor.py",
            "tests/test_ui.py",
            "tests/test_storage.py",
            "tests/test_page_reliability.py",
        )
        tests = _run_pytest_files(targets)
        src_audit = audit_production_sources(PROJECT_ROOT / "src")
        report.update(
            tests=tests,
            source_audit=src_audit,
            executed_test_count=tests["executed"],
            skips="skipped" in tests.get("summary_line", ""),
        )
        if args.profile == "full":
            rs_root = Path(args.rs_root)
            if not rs_root.is_dir():
                raise FileNotFoundError(f"rs_root missing: {rs_root}")
            report.update(verify_release_full(PROJECT_ROOT, rs_root, run_dir))
        else:
            report["deferred"] = "Standalone build, clean-room, device matrix, E2E, benchmark, and rollback require full"
        if _source_identity(PROJECT_ROOT)["source_sha256"] != report["source_sha256"]:
            raise ValueError("Source changed during verification")
        code, failures = evaluate_p9_report(report, profile=args.profile)
        report["gate_failures"] = failures
    except Exception as exc:
        report.update(error=str(exc), failure=type(exc).__name__)
        code = EXIT_ENV_MISSING if isinstance(exc, (FileNotFoundError, ImportError)) else EXIT_FAIL
    report.update(exit_code=code, elapsed_s=round(time.monotonic() - start, 3))
    _write_outputs(run_dir, report)
    return code, report


PHASE_HANDLERS: dict[str, Callable[[argparse.Namespace, Path], tuple[int, dict[str, Any]]]] = {
    "P0": _run_phase_p0,
    "P1": _run_phase_p1,
    "P2": _run_phase_p2,
    "P3": _run_phase_p3,
    "P4": _run_phase_p4,
    "P5": _run_phase_p5,
    "P6": _run_application_phase,
    "P7": _run_application_phase,
    "P8": _run_application_phase,
    "P9": _run_phase_p9,
}


def _write_outputs(run_dir: Path, report: dict[str, Any]) -> None:
    (run_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary_lines = [
        f"phase={report.get('phase')}",
        f"profile={report.get('profile')}",
        f"exit_code={report.get('exit_code')}",
        f"executed_test_count={report.get('executed_test_count', 0)}",
    ]
    (run_dir / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manga Remake 2.0 unified verifier")
    parser.add_argument("--phase", required=True, choices=sorted(PHASE_HANDLERS.keys()))
    parser.add_argument("--profile", required=True, choices=("fast", "full"))
    parser.add_argument("--rs-root", default=os.environ.get("MANGA_RS_ROOT", str(PROJECT_ROOT.parent / "manga-remake-rs")))
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--top-dir", default=None)
    parser.add_argument("--freeze-baseline", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    os.environ["MANGA_RS_ROOT"] = str(Path(args.rs_root).resolve())
    run_id, run_dir = _make_run_dir()
    code, report = PHASE_HANDLERS[args.phase](args, run_dir)
    print(f"[verify] run={run_id} phase={args.phase} profile={args.profile} exit={code} tests={report.get('executed_test_count', 0)}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
