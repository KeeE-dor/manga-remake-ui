"""Offline readiness checks, download safety validation, mirror order, and atomic file install."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlsplit

from ..domain.errors import EngineError, ErrorCode, PipelineStage
from .manifest import ModelSpec, compute_sha256_cached, verify_all_models, verify_model_file

DEFAULT_MIRROR_BASES: tuple[str, ...] = (
    "https://huggingface.co/datasets/manga-remake/models/resolve/main",
)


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
    else:
        ordered_bases.extend(DEFAULT_MIRROR_BASES)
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
