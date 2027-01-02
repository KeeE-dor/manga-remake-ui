"""Static runtime-dependency audit and release-directory hygiene/integrity checker."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from importlib.metadata import distributions
import json
from pathlib import Path
import re
from typing import Any

FORBIDDEN_IMPORTS = frozenset({"tools", "pytest", "rust_ref_probe", "khl_capture", "cargo"})
FORBIDDEN_TEXT_PATTERNS = (
    re.compile(r"manga-remake-rs", re.IGNORECASE),
    re.compile(r"manga-remake-ui\.exe", re.IGNORECASE),
    re.compile(r"DirectML\.dll", re.IGNORECASE),
    re.compile(r"[A-Za-z]:[\\/](?:[^\\/]+[\\/]envs[\\/]|[^\\/]*python\d*[\\/]|(?:[^\\/]+[\\/])*\.venv[\\/])", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
    re.compile(r"rust_ref_probe", re.IGNORECASE),
)
FORBIDDEN_DIR_NAMES = frozenset({".git", ".local", "__pycache__", ".pytest_cache", "测试图集"})
FORBIDDEN_TOP_LEVEL_DIRS = frozenset({"tools", "tests", "crates"})
FORBIDDEN_FILE_NAMES = frozenset({
    "DirectML.dll",
    "manga-remake-ui.exe",
    "start-rust.bat",
    "Cargo.toml",
    "Cargo.lock",
    "settings.json",
    "thumbs-v1.sqlite",
    "direct_url.json",
    "_p67_temp.py",
})
FORBIDDEN_EXTENSIONS = frozenset({".pyc", ".pyo", ".pdb", ".mrp", ".psd", ".log", ".jsonl", ".whl"})
MODEL_WEIGHT_EXTS = frozenset({".onnx", ".data", ".pt", ".safetensors"})
REQUIRED_RELEASE_FILES = (
    "MangaRemake.exe",
    "start.cmd",
    "start-debug.cmd",
    "create-shortcut.cmd",
    "boot.py",
    "README.txt",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "runtime-lock.json",
    "PACKAGE_MANIFEST.json",
    "SHA256SUMS.txt",
    "python/python.exe",
    "python/pythonw.exe",
    "python/python312.dll",
    "src/manga_remake/__main__.py",
    "src/manga_remake/inference/models_manifest.json",
)
REQUIRED_NATIVE_ASSETS = (
    "python/vcruntime140.dll",
    "python/vcruntime140_1.dll",
    "python/Lib/site-packages/PyQt6/Qt6/plugins/platforms/qwindows.dll",
    "python/Lib/site-packages/onnxruntime/capi/onnxruntime_pybind11_state.pyd",
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _imported_roots(tree: ast.AST) -> list[str]:
    roots: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.extend(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.append(node.module.split(".", 1)[0])
    return roots


def _string_literals_excluding_docstrings(tree: ast.AST) -> list[tuple[int, str]]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                doc_ids.add(id(node.body[0].value))
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            out.append((getattr(node, "lineno", 0), node.value))
    return out


def audit_production_sources(src_root: Path) -> dict[str, Any]:
    """Verify `src/manga_remake` has zero Rust/dev/test-harness runtime dependencies."""
    pkg_root = Path(src_root) / "manga_remake"
    issues: list[str] = []
    scanned = 0
    for py_file in sorted(pkg_root.rglob("*.py")):
        rel = py_file.relative_to(pkg_root).as_posix()
        is_vendor = rel.startswith("vendor_vision/")
        scanned += 1
        text = py_file.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            issues.append(f"syntax_error:{rel}:{exc.lineno}")
            continue
        for root in _imported_roots(tree):
            if root in FORBIDDEN_IMPORTS:
                issues.append(f"forbidden_import:{rel}:{root}")
            if not is_vendor and root == "subprocess":
                issues.append(f"forbidden_subprocess_import:{rel}")
        if is_vendor:
            continue
        for lineno, literal in _string_literals_excluding_docstrings(tree):
            for pat in FORBIDDEN_TEXT_PATTERNS:
                if pat.search(literal):
                    issues.append(f"forbidden_literal:{rel}:{lineno}:{pat.pattern}")
    return {"passed": not issues and scanned > 0, "scanned_files": scanned, "issues": issues}


def _audit_packages(dest: Path, runtime_lock_path: Path | None) -> tuple[list[str], list[str], int]:
    issues: list[str] = []
    site = dest / "python" / "Lib" / "site-packages"
    if not site.is_dir():
        return [f"missing_site_packages:{site}"], [], 0
    installed = {d.metadata["Name"]: d.version for d in distributions(path=[str(site)]) if d.metadata["Name"]}
    cv_pkgs = sorted(f"{k}=={v}" for k, v in installed.items() if k.lower().startswith("opencv"))
    if len(cv_pkgs) != 1 or not cv_pkgs[0].split("==", 1)[1].startswith("4."):
        issues.append(f"opencv_policy_violation:{cv_pkgs}")
    lock_file = dest / "runtime-lock.json"
    if lock_file.is_file():
        shipped_lock = json.loads(lock_file.read_text(encoding="utf-8"))
        if shipped_lock != installed:
            issues.append("shipped_runtime_lock_mismatch")
        if runtime_lock_path is not None and runtime_lock_path.is_file():
            expected_lock = json.loads(runtime_lock_path.read_text(encoding="utf-8"))
            if expected_lock != shipped_lock:
                issues.append("repo_runtime_lock_mismatch")
    return issues, cv_pkgs, len(installed)


def _audit_models(dest: Path, expect_models: bool) -> tuple[list[str], int]:
    issues: list[str] = []
    models_dir = dest / "models"
    manifest_path = dest / "src" / "manga_remake" / "inference" / "models_manifest.json"
    if not models_dir.is_dir() or not manifest_path.is_file():
        return ["missing_models_dir_or_manifest"], 0
    entries = json.loads(manifest_path.read_text(encoding="utf-8")).get("models", {})
    if not expect_models:
        leaked = [p.name for p in sorted(models_dir.iterdir()) if p.is_file() and p.suffix.lower() in MODEL_WEIGHT_EXTS]
        if leaked:
            issues.append(f"unexpected_models_in_skeleton:{leaked}")
        return issues, 0
    checked = 0
    for name, spec in sorted(entries.items()):
        target = models_dir / name
        if not target.is_file():
            issues.append(f"missing_model:{name}")
            continue
        if target.stat().st_size != int(spec["size"]):
            issues.append(f"model_size_mismatch:{name}")
            continue
        if sha256_file(target) != str(spec["sha256"]).lower():
            issues.append(f"model_sha256_mismatch:{name}")
            continue
        checked += 1
    return issues, checked


def _audit_hygiene(dest: Path) -> tuple[list[str], int, int]:
    issues: list[str] = []
    file_count = 0
    total_bytes = 0
    for top_dir in sorted(FORBIDDEN_TOP_LEVEL_DIRS):
        if (dest / top_dir).exists():
            issues.append(f"forbidden_top_level_dir:{top_dir}")
    for item in dest.rglob("*"):
        rel_path = item.relative_to(dest)
        rel = rel_path.as_posix()
        parts = set(rel_path.parts)
        if parts & FORBIDDEN_DIR_NAMES:
            issues.append(f"forbidden_dir:{rel}")
            continue
        if not item.is_file():
            continue
        file_count += 1
        total_bytes += item.stat().st_size
        if item.name in FORBIDDEN_FILE_NAMES or item.suffix.lower() in FORBIDDEN_EXTENSIONS:
            issues.append(f"forbidden_file:{rel}")
        if rel.startswith(("config/", "logs/")):
            issues.append(f"non_empty_runtime_state_dir:{rel}")
    return issues, file_count, total_bytes


def _audit_checksums(dest: Path) -> list[str]:
    sums_path = dest / "SHA256SUMS.txt"
    if not sums_path.is_file():
        return ["missing_sha256sums"]
    expected: dict[str, str] = {}
    issues: list[str] = []
    for lineno, line in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            issues.append(f"malformed_checksum_line:{lineno}")
            continue
        expected[parts[1]] = parts[0].lower()
    actual_files = {
        p.relative_to(dest).as_posix()
        for p in dest.rglob("*")
        if p.is_file() and p != sums_path
    }
    missing = sorted(set(expected) - actual_files)
    extra = sorted(actual_files - set(expected))
    if missing:
        issues.append(f"checksum_missing_files:{missing[:5]}")
    if extra:
        issues.append(f"checksum_unindexed_files:{extra[:5]}")
    pairs = [(rel, want) for rel, want in expected.items() if (dest / rel).is_file()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        actual_hashes = list(pool.map(lambda pair: sha256_file(dest / pair[0]), pairs))
    for (rel, want), got in zip(pairs, actual_hashes):
        if got != want:
            issues.append(f"checksum_mismatch:{rel}")
            if len(issues) >= 16:
                break
    return issues


def audit_release_dir(
    dest: Path,
    *,
    expect_models: bool,
    runtime_lock_path: Path | None = None,
    verify_sums: bool = True,
) -> dict[str, Any]:
    """Validate structure, CRLF launcher, native assets, OpenCV policy, hygiene, models, and sums."""
    dest = Path(dest)
    issues: list[str] = []
    for rel in REQUIRED_RELEASE_FILES:
        if not (dest / rel).is_file():
            issues.append(f"missing_required_file:{rel}")
    for rel in ("config", "logs", "models"):
        if not (dest / rel).is_dir():
            issues.append(f"missing_required_dir:{rel}")
    for rel in REQUIRED_NATIVE_ASSETS:
        if not (dest / rel).is_file():
            issues.append(f"missing_native_asset:{rel}")
    for cmd_name in ("start.cmd", "start-debug.cmd", "create-shortcut.cmd"):
        launcher = dest / cmd_name
        if launcher.is_file():
            raw = launcher.read_bytes()
            if b"\n" in raw.replace(b"\r\n", b""):
                issues.append(f"launcher_requires_crlf:{cmd_name}")
    manifest_file = dest / "PACKAGE_MANIFEST.json"
    if manifest_file.is_file():
        try:
            manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
        except ValueError:
            issues.append("invalid_package_manifest_json")
        else:
            version = manifest_data.get("version") if isinstance(manifest_data, dict) else None
            if not isinstance(version, str) or not version.strip():
                issues.append("missing_package_manifest_version")
    pkg_issues, cv_pkgs, pkg_count = _audit_packages(dest, runtime_lock_path)
    model_issues, models_checked = _audit_models(dest, expect_models)
    hygiene_issues, file_count, total_bytes = _audit_hygiene(dest)
    issues.extend(pkg_issues)
    issues.extend(model_issues)
    issues.extend(hygiene_issues)
    if verify_sums:
        issues.extend(_audit_checksums(dest))
    return {
        "passed": not issues,
        "issues": issues,
        "expect_models": expect_models,
        "models_checked": models_checked,
        "package_count": pkg_count,
        "opencv_distributions": cv_pkgs,
        "file_count": file_count,
        "total_bytes": total_bytes,
    }
