"""Offline readiness checks, download safety validation, mirror order, and atomic file install."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
from typing import Any, Sequence
from urllib.parse import urlsplit

from ..domain.errors import EngineError, ErrorCode, PipelineStage
from .manifest import (
    ModelSpec,
    compute_sha256_cached,
    load_models_manifest,
    verify_all_models,
    verify_model_file,
)

# All 6 URLs are SHA-256 verified against models_manifest.json
# (apexD1/roma.pt from upstream releases; 4 ONNX assets from KeeE-dor/manga-remake-ui models-v1 release).
UPSTREAM = {
    "apexD1.safetensors": "https://huggingface.co/mayocream/koharu-layout-3-rc/resolve/main/apexD1.safetensors",
    "roma.pt": "https://github.com/Parskatt/RoMaV2/releases/download/v2.0.1/romav2.0.1.pt",
    "matcher_resnet50.onnx": "https://github.com/KeeE-dor/manga-remake-ui/releases/download/models-v1/matcher_resnet50.onnx",
    "dinov2_vits14.onnx": "https://github.com/KeeE-dor/manga-remake-ui/releases/download/models-v1/dinov2_vits14.onnx",
    "xfeat_backbone.onnx": "https://github.com/KeeE-dor/manga-remake-ui/releases/download/models-v1/xfeat_backbone.onnx",
    "xfeat_backbone.onnx.data": "https://github.com/KeeE-dor/manga-remake-ui/releases/download/models-v1/xfeat_backbone.onnx.data",
}


def validate_model_filename(filename: str) -> str:
    """Reject empty names, path traversal (`..`), separators (`/`, `\\`), or NUL bytes."""
    if not filename or "\0" in filename:
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"invalid model filename: {filename!r}",
        )
    if "/" in filename or "\\" in filename or ".." in filename:
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"unsafe path characters in model filename: {filename!r}",
        )
    if filename.startswith("."):
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"hidden/dot model filename rejected: {filename!r}",
        )
    return filename


def validate_download_url(url: str) -> str:
    """Allow only whitespace-free https URLs that do not start with '-'."""
    if not url or url.startswith("-") or any(ch.isspace() for ch in url):
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"unsafe download URL rejected: {url!r}",
        )
    parsed = urlsplit(url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"download URL must be absolute https: {url!r}",
        )
    return url


def build_mirror_candidates(
    filename: str,
    *,
    mirror_bases: Sequence[str] | None = None,
    official_base: str | None = None,
) -> list[str]:
    """Order: `MANGA_MODEL_BASE_URL` -> configured mirrors -> official base."""
    safe_name = validate_model_filename(filename)
    ordered_bases: list[str] = []
    env_base = os.environ.get("MANGA_MODEL_BASE_URL", "").strip()
    if env_base:
        ordered_bases.append(env_base)
    if mirror_bases:
        ordered_bases.extend(b.strip() for b in mirror_bases if b and b.strip())
    if official_base and official_base.strip():
        ordered_bases.append(official_base.strip())
    urls: list[str] = []
    seen: set[str] = set()
    for base in ordered_bases:
        if "?" in base or "#" in base:
            raise EngineError(
                PipelineStage.CONFIG,
                ErrorCode.INVALID_CONFIG,
                f"download base URL must not contain query or fragment: {base!r}",
            )
        candidate = validate_download_url(f"{base.rstrip('/')}/{safe_name}")
        if candidate not in seen:
            seen.add(candidate)
            urls.append(candidate)
    if not official_base and safe_name in UPSTREAM and UPSTREAM[safe_name] not in seen:
        urls.append(UPSTREAM[safe_name])
    return urls


def part_file_path(dest: Path | str) -> Path:
    """Return isolated `.part` path alongside destination for resumable staging."""
    target = Path(dest)
    return target.with_name(f"{target.name}.part")


def atomic_install_file(
    src_part: Path | str,
    dest: Path | str,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
) -> Path:
    """Atomically install `src_part` onto `dest` using `.bak` backup with rollback on error."""
    src = Path(src_part)
    dst = Path(dest)
    if not src.is_file():
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.IO,
            f"staging part file does not exist: {src}",
        )
    if expected_size is not None or expected_sha256 is not None:
        actual_size, actual_sha = compute_sha256_cached(src)
        if expected_size is not None and actual_size != int(expected_size):
            raise EngineError(
                PipelineStage.CONFIG,
                ErrorCode.MISSING_MODEL,
                f"staging file size mismatch for {dst.name}: got {actual_size}, expected {expected_size}",
            )
        if expected_sha256 is not None and actual_sha.lower() != expected_sha256.strip().lower():
            raise EngineError(
                PipelineStage.CONFIG,
                ErrorCode.MISSING_MODEL,
                f"staging file sha256 mismatch for {dst.name}",
            )
    dst.parent.mkdir(parents=True, exist_ok=True)
    bak = dst.with_name(f"{dst.name}.bak")
    had_existing = dst.exists()
    if bak.exists():
        bak.unlink()
    if had_existing:
        os.replace(dst, bak)
    try:
        os.replace(src, dst)
    except OSError as exc:
        rollback_error: OSError | None = None
        if had_existing and bak.exists():
            try:
                os.replace(bak, dst)
            except OSError as rb_exc:
                rollback_error = rb_exc
        detail = f"atomic install failed for {dst.name}: {exc}"
        if rollback_error is not None:
            detail += f" (rollback failed: {rollback_error})"
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.IO,
            detail,
        ) from exc
    if bak.exists():
        bak.unlink()
    return dst


def check_offline_readiness(
    models_dir: Path | str,
    names: Sequence[str] | None = None,
    manifest: dict[str, ModelSpec] | None = None,
    *,
    verify_hash: bool = True,
) -> dict[str, Any]:
    """Check whether required models are locally present and intact without network I/O."""
    if names is None:
        return verify_all_models(models_dir, manifest, strict=False, verify_hash=verify_hash)
    failed: list[str] = []
    results: list[dict[str, Any]] = []
    for name in names:
        safe_name = validate_model_filename(name)
        res = verify_model_file(
            models_dir, safe_name, manifest, strict=False, verify_hash=verify_hash
        )
        if not res.ok:
            failed.append(safe_name)
        results.append(
            {
                "name": res.name,
                "status": res.status,
                "ok": res.ok,
                "reason": res.reason,
            }
        )
    return {
        "models_dir": str(models_dir),
        "manifest_count": len(results),
        "all_ok": len(failed) == 0,
        "failed_models": failed,
        "models": results,
    }


def _find_source_model(candidate_dirs: Sequence[Path], name: str) -> Path | None:
    for directory in candidate_dirs:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def _stage_and_install(src_file: Path, dest: Path, spec: ModelSpec) -> tuple[bool, str | None]:
    part = part_file_path(dest)
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_file, part)
        atomic_install_file(
            part,
            dest,
            expected_size=spec.size,
            expected_sha256=spec.sha256,
        )
    except (EngineError, OSError) as exc:
        part.unlink(missing_ok=True)
        return False, str(exc)
    return True, None


def install_models_from_dir(
    source_dir: Path | str,
    models_dir: Path | str,
    *,
    manifest: dict[str, ModelSpec] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Verify and atomically install required models from a local directory."""
    src_root = Path(source_dir)
    dst_root = Path(models_dir)
    if not src_root.is_dir():
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.IO,
            f"model source directory does not exist: {src_root}",
        )
    specs = load_models_manifest() if manifest is None else manifest
    candidate_dirs = [d for d in (src_root, src_root / "models") if d.is_dir()]
    installed: list[str] = []
    skipped: list[str] = []
    failed: list[dict[str, Any]] = []
    for name, spec in sorted(specs.items()):
        safe_name = validate_model_filename(name)
        dest = dst_root / safe_name
        if not force and dest.is_file() and verify_model_file(
            dst_root, safe_name, specs, strict=False, verify_hash=True
        ).ok:
            skipped.append(safe_name)
            continue
        src_file = _find_source_model(candidate_dirs, safe_name)
        if src_file is None:
            failed.append({"name": safe_name, "status": "missing_in_source", "reason": f"missing in {src_root}"})
            continue
        if src_file.resolve() == dest.resolve():
            res = verify_model_file(dst_root, safe_name, specs, strict=False, verify_hash=True)
            if res.ok:
                skipped.append(safe_name)
            else:
                failed.append({"name": safe_name, "status": res.status, "reason": res.reason})
            continue
        ok, err = _stage_and_install(src_file, dest, spec)
        if ok:
            installed.append(safe_name)
        else:
            failed.append({"name": safe_name, "status": "install_failed", "reason": err})
    checks = verify_all_models(dst_root, specs, strict=False, verify_hash=True)
    return {
        "ok": bool(checks["all_ok"]) and not failed,
        "models_dir": str(dst_root),
        "source_dir": str(src_root),
        "installed": installed,
        "skipped": skipped,
        "failed": failed,
        "models": checks,
    }


def install_models_from_url(
    models_dir: Path | str,
    *,
    mirror_bases: Sequence[str] | None = None,
    official_base: str | None = None,
    manifest: dict[str, ModelSpec] | None = None,
    force: bool = False,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Download, verify, and atomically install required models from HTTPS mirrors."""
    from . import model_transfer

    dst_root = Path(models_dir)
    specs = load_models_manifest() if manifest is None else manifest
    installed: list[str] = []
    skipped: list[str] = []
    failed: list[dict[str, Any]] = []
    for name, spec in sorted(specs.items()):
        safe_name = validate_model_filename(name)
        dest = dst_root / safe_name
        if not force and dest.is_file() and verify_model_file(
            dst_root, safe_name, specs, strict=False, verify_hash=True
        ).ok:
            skipped.append(safe_name)
            continue
        urls = build_mirror_candidates(safe_name, mirror_bases=mirror_bases, official_base=official_base)
        try:
            model_transfer.transfer(dest, spec, urls, timeout=timeout)
            installed.append(safe_name)
        except (EngineError, OSError) as exc:
            failed.append({"name": safe_name, "status": "download_failed", "reason": str(exc)})
    checks = verify_all_models(dst_root, specs, strict=False, verify_hash=True)
    return {
        "ok": bool(checks["all_ok"]) and not failed,
        "models_dir": str(dst_root),
        "installed": installed,
        "skipped": skipped,
        "failed": failed,
        "models": checks,
    }
