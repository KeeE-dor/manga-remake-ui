"""Read-only environment, repository state, model manifest, and config matrix probe."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

LEGACY_MODEL_FILES = ("bubble_unet.onnx", "mangajanai_x2.onnx")


def _run_cmd(cmd: list[str], cwd: Path | None = None, timeout: int = 15) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            size += len(buf)
            digest.update(buf)
    return size, digest.hexdigest()


def _is_production_code_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    if norm.startswith(("crates/", "scripts/", "Cargo.toml", "Cargo.lock")):
        return not norm.startswith(("crates/manga-core/examples/", "crates/manga-core/tests/"))
    return False


def probe_git_state(rs_root: Path) -> dict[str, Any]:
    if not rs_root.is_dir():
        return {"available": False, "reason": "rs_root_missing"}
    rc_head, head, _ = _run_cmd(["git", "-C", str(rs_root), "rev-parse", "HEAD"])
    rc_branch, branch, _ = _run_cmd(["git", "-C", str(rs_root), "rev-parse", "--abbrev-ref", "HEAD"])
    rc_status, status_sb, _ = _run_cmd(["git", "-C", str(rs_root), "status", "-sb"])
    if rc_head != 0 or rc_branch != 0 or rc_status != 0:
        return {"available": False, "reason": "git_query_failed"}
    lines = [ln for ln in status_sb.splitlines()[1:] if ln.strip()]
    dirty_entries = [{"status": ln[:2].strip(), "path": ln[3:].strip()} for ln in lines]
    dirty_prod = [e for e in dirty_entries if _is_production_code_path(e["path"])]
    return {
        "available": True,
        "commit_ref": head,
        "branch": branch,
        "status_header": status_sb.splitlines()[0] if status_sb else "",
        "worktree_dirty": bool(dirty_entries),
        "dirty_production_code": bool(dirty_prod),
        "dirty_count": len(dirty_entries),
        "dirty_production_paths": [e["path"] for e in dirty_prod],
        "untracked_top_entries": [e["path"] for e in dirty_entries if e["status"] == "??"],
    }


def _verify_single_model(models_dir: Path, name: str, spec: dict[str, Any]) -> dict[str, Any]:
    path = models_dir / name
    if not path.is_file():
        return {"name": name, "status": "missing", "expected_size": spec.get("size")}
    actual_size, actual_sha = _sha256_file(path)
    expected_size = int(spec["size"])
    expected_sha = str(spec["sha256"]).lower()
    ok = actual_size == expected_size and actual_sha == expected_sha
    return {
        "name": name,
        "status": "ok" if ok else "mismatch",
        "size": actual_size,
        "expected_size": expected_size,
        "sha256": actual_sha,
        "expected_sha256": expected_sha,
    }


def probe_models(rs_root: Path, verify_hashes: bool = True) -> dict[str, Any]:
    manifest_path = rs_root / "scripts" / "models_manifest.json"
    models_dir = rs_root / "models"
    if not manifest_path.is_file():
        return {"available": False, "reason": "manifest_missing", "active": [], "unreferenced_legacy": []}
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    models_map: dict[str, Any] = raw.get("models", {})
    active: list[dict[str, Any]] = []
    for name, spec in sorted(models_map.items()):
        if verify_hashes:
            active.append(_verify_single_model(models_dir, name, spec))
        else:
            p = models_dir / name
            active.append({
                "name": name,
                "status": "present" if p.is_file() else "missing",
                "expected_size": int(spec["size"]),
                "size": p.stat().st_size if p.is_file() else None,
            })
    extra = _find_unreferenced_models(models_dir, set(models_map.keys()))
    return {
        "available": models_dir.is_dir(),
        "manifest_count": len(models_map),
        "hashes_verified": verify_hashes,
        "all_ok": all(m["status"] in ("ok", "present") for m in active),
        "active": active,
        "unreferenced_legacy": extra,
    }


def _find_unreferenced_models(models_dir: Path, active_names: set[str]) -> list[dict[str, Any]]:
    if not models_dir.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for entry in sorted(models_dir.iterdir()):
        if not entry.is_file() or entry.name in active_names:
            continue
        found.append({
            "name": entry.name,
            "size": entry.stat().st_size,
            "classification": "unreferenced_legacy" if entry.name in LEGACY_MODEL_FILES else "unreferenced_extra",
        })
    return found


def _module_version(name: str) -> str | None:
    if importlib.util.find_spec(name) is None:
        return None
    mod = importlib.import_module(name)
    return getattr(mod, "__version__", "unknown")


def _probe_torch() -> dict[str, Any]:
    if importlib.util.find_spec("torch") is None:
        return {"available": False}
    torch = importlib.import_module("torch")
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    return {
        "available": True,
        "version": str(torch.__version__),
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "active_device": "cuda" if cuda_ok else "cpu",
    }


def _probe_onnxruntime(check_session_init: bool, rs_root: Path | None) -> dict[str, Any]:
    if importlib.util.find_spec("onnxruntime") is None:
        return {"available": False}
    ort = importlib.import_module("onnxruntime")
    providers = list(ort.get_available_providers())
    info: dict[str, Any] = {
        "available": True,
        "version": str(ort.__version__),
        "available_providers": providers,
        "session_init_checked": False,
        "session_init_ok": None,
        "session_providers": None,
    }
    if check_session_init and rs_root is not None:
        probe_model = rs_root / "models" / "xfeat_backbone.onnx"
        if probe_model.is_file():
            sess = ort.InferenceSession(str(probe_model), providers=providers)
            info["session_init_checked"] = True
            info["session_init_ok"] = True
            info["session_providers"] = list(sess.get_providers())
    return info


def _probe_nvidia_smi() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return {"available": False, "driver_version": None}
    rc, out, _ = _run_cmd(
        [exe, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        timeout=10,
    )
    if rc != 0 or not out:
        return {"available": False, "driver_version": None}
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    return {
        "available": True,
        "gpu_name": parts[0] if len(parts) > 0 else None,
        "driver_version": parts[1] if len(parts) > 1 else None,
        "memory_total": parts[2] if len(parts) > 2 else None,
    }


def build_config_diff_matrix() -> dict[str, Any]:
    """Document the three reference configuration profiles from Rust sources."""
    return {
        "columns": ["remake_config_default", "gui_desktop_common", "real_manga_e2e_default"],
        "rows": {
            "matcher_model": ["ResNet50", "ResNet50", "DINOv2"],
            "similar_threshold": [0.75, 0.75, 0.70],
            "align_mode": ["DirectResize", "DirectResize", "XFeat/DirectResize"],
            "roma_warp_mode": ["Auto(0)", "Auto(0)", "Auto(0)"],
            "roma_nonrigid_strength": ["Balanced(1)", "Balanced(1)", "Balanced(1)"],
            "align_resample_filter": ["Lanczos4(0)", "Lanczos4(0)", "Lanczos4(0)"],
            "top_tone_match": ["Off(0)", "Off(0)", "Off(0)"],
            "top_sharpen": ["Off(0)", "Off(0)", "Off(0)"],
            "mask_expand": ["Standard(1)", "Standard(1)", "Standard(1)"],
            "mask_coverage": ["TextOnly(0)", "TextOnly(0)+PlainBubble(1)", "TextOnly(0)"],
            "tiled_inference": [False, False, True],
            "use_gpu_directml": [True, True, "env:MANGA_E2E_USE_GPU"],
            "roma_refine": [True, True, True],
            "koharu_layout": [True, True, True],
            "output_mode": ["DirectImage", "DirectImage", "DirectImage+NativePsd+MRP"],
            "output_format": ["Png", "Png", "Png"],
            "overwrite_existing_remake": [False, False, False],
            "conflict_policy": ["FailOnConflict", "FailOnConflict/Overwrite", "FailOnConflict(cleans target/e2e_real_manga_test)"],
            "checkpoint_skip": [False, "when !overwrite && !is_retry (.manga_batch_state.json)", False],
        },
        "source_refs": [
            "crates/manga-core/src/config.rs",
            "crates/manga-gui/src/views/settings_view.rs",
            "crates/manga-core/tests/real_manga_e2e.rs",
        ],
    }


def collect_env_probe(
    rs_root: Path,
    verify_model_hashes: bool = False,
    check_ort_session: bool = False,
) -> dict[str, Any]:
    """Collect read-only environment facts without exposing private manga paths."""
    return {
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "python": {
            "version": platform.python_version(),
            "executable_name": Path(sys.executable).name,
            "utf8_mode": bool(os.environ.get("PYTHONUTF8") == "1" or sys.flags.utf8_mode),
        },
        "packages": {
            "numpy": _module_version("numpy"),
            "cv2": _module_version("cv2"),
            "PIL": _module_version("PIL"),
            "scipy": _module_version("scipy"),
            "pytest": _module_version("pytest"),
        },
        "torch": _probe_torch(),
        "onnxruntime": _probe_onnxruntime(check_ort_session, rs_root),
        "nvidia_smi": _probe_nvidia_smi(),
        "legacy_repo": probe_git_state(rs_root),
        "models": probe_models(rs_root, verify_hashes=verify_model_hashes),
        "config_matrix": build_config_diff_matrix(),
    }
