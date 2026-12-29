"""Offline readiness checks, download safety validation, mirror order, and atomic file install."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlsplit

from ..domain.errors import EngineError, ErrorCode, PipelineStage
from .manifest import ModelSpec, verify_all_models, verify_model_file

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
    """Allow only whitespace-free http(s) URLs that do not start with '-'."""
    if not url or url.startswith("-") or any(ch.isspace() for ch in url):
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"unsafe download URL rejected: {url!r}",
        )
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"download URL must be absolute http(s): {url!r}",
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
        candidate = validate_download_url(f"{base.rstrip('/')}/{safe_name}")
        if candidate not in seen:
            seen.add(candidate)
            urls.append(candidate)
    return urls


def part_file_path(dest: Path | str) -> Path:
    """Return isolated `.part` path alongside destination for resumable staging."""
    target = Path(dest)
    return target.with_name(f"{target.name}.part")


def atomic_install_file(src_part: Path | str, dest: Path | str) -> Path:
    """Atomically install `src_part` onto `dest` using `.bak` backup with rollback on error."""
    src = Path(src_part)
    dst = Path(dest)
    if not src.is_file():
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.IO,
            f"staging part file does not exist: {src}",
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
        if had_existing and bak.exists():
            os.replace(bak, dst)
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.IO,
            f"atomic install failed for {dst.name}: {exc}",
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
