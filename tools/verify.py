"""Standalone pure-Python verification entrypoint for Manga Remake.

Exit codes:
  0 - All required checks passed with non-zero executed test count.
  1 - Assertion, test, or behavior check failed.
  2 - Environment, model, or fixture directory is missing.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from manga_remake.inference.manifest import compute_sha256_cached, verify_all_models
from manga_remake.layout.apex_mask import APEX_D1_FILENAME, APEX_D1_SHA256, APEX_D1_SIZE

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_ENV_MISSING = 2

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _make_run_dir() -> tuple[str, Path]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = PROJECT_ROOT / ".local" / "runs" / f"verify_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return stamp, run_dir


def _write_outputs(run_dir: Path, report: dict[str, Any]) -> None:
    (run_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary_lines = [
        f"profile={report.get('profile')}",
        f"exit_code={report.get('exit_code')}",
        f"executed_test_count={report.get('executed_test_count', 0)}",
    ]
    (run_dir / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


def _parse_pytest_passed_count(stdout: str) -> tuple[int, str]:
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    for line in reversed(lines):
        match = re.search(r"(\d+)\s+passed\b", line)
        if match:
            return int(match.group(1)), line
    return 0, (lines[-1] if lines else "")


def _run_import_isolation_check() -> dict[str, Any]:
    code = (
        "import sys; "
        "import manga_remake, manga_remake.domain, manga_remake.pipeline, manga_remake.inference; "
        "bad = [m for m in ('PyQt6', 'PySide6', 'torch', 'onnxruntime', 'cv2') if m in sys.modules]; "
        "assert not bad, f'forbidden: {bad}'"
    )
    env = dict(os.environ, PYTHONPATH=str(SRC_DIR))
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    return {
        "passed": proc.returncode == 0,
        "exit_code": proc.returncode,
        "stderr": proc.stderr.strip(),
    }


def _run_pytest_all() -> dict[str, Any]:
    tests_dir = PROJECT_ROOT / "tests"
    if not tests_dir.is_dir():
        return {"passed": False, "exit_code": EXIT_ENV_MISSING, "executed": 0, "reason": "tests_dir_missing"}
    env = dict(os.environ, PYTHONPATH=str(SRC_DIR))
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(tests_dir)],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    executed, summary_line = _parse_pytest_passed_count(proc.stdout)
    return {
        "passed": proc.returncode == 0 and executed > 0,
        "exit_code": proc.returncode,
        "executed": executed,
        "summary_line": summary_line,
    }


def _check_apex_model(models_dir: Path, *, verify_hash: bool) -> dict[str, Any]:
    path = models_dir / APEX_D1_FILENAME
    if not path.is_file():
        return {
            "name": APEX_D1_FILENAME,
            "path": str(path),
            "status": "missing",
            "ok": False,
            "expected_size": APEX_D1_SIZE,
            "actual_size": None,
            "expected_sha256": APEX_D1_SHA256,
            "actual_sha256": None,
        }
    actual_size = int(path.stat().st_size)
    if actual_size != APEX_D1_SIZE:
        return {
            "name": APEX_D1_FILENAME,
            "path": str(path),
            "status": "size_mismatch",
            "ok": False,
            "expected_size": APEX_D1_SIZE,
            "actual_size": actual_size,
            "expected_sha256": APEX_D1_SHA256,
            "actual_sha256": None,
        }
    if not verify_hash:
        return {
            "name": APEX_D1_FILENAME,
            "path": str(path),
            "status": "ok",
            "ok": True,
            "expected_size": APEX_D1_SIZE,
            "actual_size": actual_size,
            "expected_sha256": APEX_D1_SHA256,
            "actual_sha256": None,
        }
    _, actual_sha = compute_sha256_cached(path)
    ok = actual_sha == APEX_D1_SHA256
    return {
        "name": APEX_D1_FILENAME,
        "path": str(path),
        "status": "ok" if ok else "sha256_mismatch",
        "ok": ok,
        "expected_size": APEX_D1_SIZE,
        "actual_size": actual_size,
        "expected_sha256": APEX_D1_SHA256,
        "actual_sha256": actual_sha,
    }


def _check_models(models_dir: Path, *, verify_hash: bool) -> tuple[dict[str, Any], bool]:
    if not models_dir.is_dir():
        return {
            "models_dir": str(models_dir),
            "all_ok": False,
            "missing_dir": True,
            "failed_models": ["models_dir"],
        }, True
    manifest_res = verify_all_models(models_dir, strict=False, verify_hash=verify_hash)
    apex_res = _check_apex_model(models_dir, verify_hash=verify_hash)
    all_ok = bool(manifest_res.get("all_ok")) and bool(apex_res.get("ok"))
    missing = any(m.get("status") == "missing" for m in manifest_res.get("models", [])) or apex_res["status"] == "missing"
    failed = list(manifest_res.get("failed_models", []))
    if not apex_res["ok"]:
        failed.append(APEX_D1_FILENAME)
    return {
        "models_dir": str(models_dir),
        "verify_hash": verify_hash,
        "all_ok": all_ok,
        "failed_models": failed,
        "manifest": manifest_res,
        "apex_d1": apex_res,
    }, missing


def _run_onnx_smoke(models_dir: Path) -> dict[str, Any]:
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


def _check_fixture_dirs(raw_dir: Path, top_dir: Path) -> dict[str, Any]:
    raw_imgs = [p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS] if raw_dir.is_dir() else []
    top_imgs = [p for p in top_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS] if top_dir.is_dir() else []
    available = raw_dir.is_dir() and top_dir.is_dir() and len(raw_imgs) > 0 and len(top_imgs) > 0
    return {
        "available": available,
        "raw_dir_exists": raw_dir.is_dir(),
        "top_dir_exists": top_dir.is_dir(),
        "raw_image_count": len(raw_imgs),
        "top_image_count": len(top_imgs),
    }


def run_verify(profile: str, models_dir: Path, raw_dir: Path, top_dir: Path, run_dir: Path) -> tuple[int, dict[str, Any]]:
    iso = _run_import_isolation_check()
    pytest_res = _run_pytest_all()
    models_res, models_missing = _check_models(models_dir, verify_hash=(profile == "full"))
    checks: dict[str, Any] = {
        "import_isolation": iso,
        "pytest": pytest_res,
        "models": models_res,
    }
    executed = int(pytest_res.get("executed", 0))

    exit_code = EXIT_PASS
    if not iso["passed"] or not pytest_res["passed"]:
        exit_code = EXIT_FAIL
    elif not models_res["all_ok"]:
        exit_code = EXIT_ENV_MISSING if models_missing else EXIT_FAIL

    if profile == "full" and exit_code == EXIT_PASS:
        onnx_smoke = _run_onnx_smoke(models_dir)
        fixtures = _check_fixture_dirs(raw_dir, top_dir)
        checks["onnx_smoke"] = onnx_smoke
        checks["fixtures"] = fixtures
        if not fixtures["available"]:
            exit_code = EXIT_ENV_MISSING
        elif not onnx_smoke["passed"]:
            exit_code = EXIT_FAIL

    report = {
        "profile": profile,
        "exit_code": exit_code,
        "executed_test_count": executed,
        "checks": checks,
    }
    _write_outputs(run_dir, report)
    return exit_code, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manga Remake standalone pure-Python verifier")
    parser.add_argument("--profile", default="fast", choices=("fast", "full"))
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "测试图集" / "底图")
    parser.add_argument("--top-dir", type=Path, default=PROJECT_ROOT / "测试图集" / "顶图")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_id, run_dir = _make_run_dir()
    code, report = run_verify(
        args.profile,
        args.models_dir.resolve(),
        args.raw_dir.resolve(),
        args.top_dir.resolve(),
        run_dir,
    )
    print(
        f"[verify] run={run_id} profile={args.profile} "
        f"exit={code} tests={report.get('executed_test_count', 0)}"
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
