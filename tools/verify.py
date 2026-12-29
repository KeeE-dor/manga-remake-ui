"""Unified migration verification entrypoint for Manga Remake 2.0.

Exit codes:
  0 - All required checks passed with non-zero executed test count.
  1 - Assertion, test, or behavior check failed.
  2 - Environment, model, or required evidence is missing/insufficient.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.reference.comparator import run_fault_injection_calibration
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
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = PROJECT_ROOT / ".local" / "runs" / f"verify_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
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


def _run_p0_full(rs_root: Path, run_dir: Path, freeze_baseline: bool) -> tuple[int, dict[str, Any]]:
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
        raw_dir=rs_root / "测试图集" / "底图",
        top_dir=rs_root / "测试图集" / "顶图",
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
    report["exit_code"] = exit_code
    _write_outputs(run_dir, report)
    if freeze_baseline and exit_code == EXIT_PASS:
        baseline_path = PROJECT_ROOT / "docs" / "migration" / "baseline.json"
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
        return _run_p0_full(rs_root, run_dir, freeze_baseline=args.freeze_baseline)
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


PHASE_HANDLERS: dict[str, Callable[[argparse.Namespace, Path], tuple[int, dict[str, Any]]]] = {
    "P0": _run_phase_p0,
    "P1": _run_phase_p1,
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
    parser.add_argument("--rs-root", default=str(PROJECT_ROOT.parent / "manga-remake-rs"))
    parser.add_argument("--freeze-baseline", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_id, run_dir = _make_run_dir()
    code, report = PHASE_HANDLERS[args.phase](args, run_dir)
    print(f"[verify] run={run_id} phase={args.phase} profile={args.profile} exit={code} tests={report.get('executed_test_count', 0)}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
