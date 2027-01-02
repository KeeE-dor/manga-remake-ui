"""Model manifest loading, path resolution, cached SHA-256 verification, and companion checks."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Any

from ..domain.errors import EngineError, ErrorCode, PipelineStage
from ..paths import portable_models_dir

DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parent / "models_manifest.json"
CACHE_SIZE_THRESHOLD_BYTES = 64 * 1024  # 64 KiB (covers xfeat_backbone.onnx ~187 KB)
COMPANION_FILES: dict[str, tuple[str, ...]] = {
    "xfeat_backbone.onnx": ("xfeat_backbone.onnx.data",),
}

_SHA_CACHE: dict[tuple[str, int, int], str] = {}
_SHA_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class ModelSpec:
    name: str
    size: int
    sha256: str
    companions: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelVerifyResult:
    name: str
    path: Path
    status: str  # "ok" | "missing" | "size_mismatch" | "sha256_mismatch" | "companion_error"
    expected_size: int
    expected_sha256: str
    actual_size: int | None = None
    actual_sha256: str | None = None
    reason: str | None = None
    companions: tuple[ModelVerifyResult, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == "ok" and all(c.ok for c in self.companions)


def load_models_manifest(manifest_path: Path | str | None = None) -> dict[str, ModelSpec]:
    """Load model manifest JSON from package default or explicit override."""
    if manifest_path is not None:
        path = Path(manifest_path)
    else:
        env_override = os.environ.get("MANGA_MODELS_MANIFEST", "").strip()
        path = Path(env_override) if env_override else DEFAULT_MANIFEST_PATH
    if not path.is_file():
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.MISSING_MODEL,
            f"models manifest not found: {path}",
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_models = data.get("models")
    if not isinstance(raw_models, dict) or not raw_models:
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"models manifest missing non-empty 'models' mapping: {path}",
        )
    specs: dict[str, ModelSpec] = {}
    for name, entry in sorted(raw_models.items()):
        specs[name] = ModelSpec(
            name=name,
            size=int(entry["size"]),
            sha256=str(entry["sha256"]).strip().lower(),
            companions=COMPANION_FILES.get(name, ()),
        )
    return specs


APEX_D1_FILENAME = "apexD1.safetensors"


def model_path(models_dir: Path | str, name: str) -> Path:
    """Resolve the same apexD1 override for inference, diagnostics and render receipts."""
    if name == APEX_D1_FILENAME:
        override = os.environ.get("MANGA_APEX_D1_WEIGHTS", "").strip()
        if override:
            return Path(override).expanduser()
    return Path(models_dir) / name


def resolve_models_dir(explicit: Path | str | None = None) -> Path:
    """Resolve models directory: explicit -> MANGA_MODELS_DIR -> portable_models_dir()."""
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser()
    env_dir = os.environ.get("MANGA_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return portable_models_dir()


def compute_sha256_cached(path: Path, chunk_size: int = 1024 * 1024) -> tuple[int, str]:
    """Compute `(size, sha256_hex)`, caching files >= 64 KiB by `(canonical_path, mtime_ns, size)`."""
    stat = path.stat()
    size = int(stat.st_size)
    canonical = str(path.resolve())
    cache_key = (canonical, int(stat.st_mtime_ns), size)
    if size >= CACHE_SIZE_THRESHOLD_BYTES:
        with _SHA_CACHE_LOCK:
            cached = _SHA_CACHE.get(cache_key)
        if cached is not None:
            return size, cached
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            digest.update(buf)
    hex_digest = digest.hexdigest().lower()
    if size >= CACHE_SIZE_THRESHOLD_BYTES:
        with _SHA_CACHE_LOCK:
            _SHA_CACHE[cache_key] = hex_digest
    return size, hex_digest


def clear_sha256_cache() -> None:
    """Clear the in-process SHA-256 cache."""
    with _SHA_CACHE_LOCK:
        _SHA_CACHE.clear()


def _check_single_file(
    path: Path,
    spec: ModelSpec,
    *,
    verify_hash: bool,
) -> tuple[str, int | None, str | None, str | None]:
    if not path.is_file():
        return "missing", None, None, f"model file missing: {path.name}"
    actual_size = int(path.stat().st_size)
    if actual_size != spec.size:
        return (
            "size_mismatch",
            actual_size,
            None,
            f"{path.name} size mismatch: actual={actual_size} expected={spec.size}",
        )
    if not verify_hash:
        return "ok", actual_size, None, None
    _, actual_sha = compute_sha256_cached(path)
    if actual_sha != spec.sha256:
        return (
            "sha256_mismatch",
            actual_size,
            actual_sha,
            f"{path.name} SHA-256 mismatch: actual={actual_sha[:12]} expected={spec.sha256[:12]}",
        )
    return "ok", actual_size, actual_sha, None


def verify_model_file(
    models_dir: Path | str,
    name: str,
    manifest: dict[str, ModelSpec] | None = None,
    *,
    stage: PipelineStage = PipelineStage.CONFIG,
    strict: bool = True,
    verify_hash: bool = True,
    _visited: set[str] | None = None,
) -> ModelVerifyResult:
    """Verify a model file (plus companion files such as `xfeat_backbone.onnx.data`)."""
    specs = load_models_manifest() if manifest is None else manifest
    if name not in specs:
        msg = f"unknown model not present in manifest: {name}"
        if strict:
            raise EngineError(stage, ErrorCode.MISSING_MODEL, msg)
        return ModelVerifyResult(
            name=name,
            path=Path(models_dir) / name,
            status="missing",
            expected_size=0,
            expected_sha256="",
            reason=msg,
        )
    visited = set() if _visited is None else _visited
    visited.add(name)
    spec = specs[name]
    path = model_path(models_dir, name)
    status, actual_size, actual_sha, reason = _check_single_file(path, spec, verify_hash=verify_hash)
    comp_results: list[ModelVerifyResult] = []
    for comp_name in spec.companions:
        if comp_name in visited:
            continue
        comp_res = verify_model_file(
            models_dir,
            comp_name,
            specs,
            stage=stage,
            strict=False,
            verify_hash=verify_hash,
            _visited=visited,
        )
        comp_results.append(comp_res)
        if status == "ok" and not comp_res.ok:
            status = "companion_error"
            reason = f"companion check failed for {comp_name}: {comp_res.reason}"
    result = ModelVerifyResult(
        name=name,
        path=path,
        status=status,
        expected_size=spec.size,
        expected_sha256=spec.sha256,
        actual_size=actual_size,
        actual_sha256=actual_sha,
        reason=reason,
        companions=tuple(comp_results),
    )
    if strict and not result.ok:
        raise EngineError(stage, ErrorCode.MISSING_MODEL, reason or f"model verification failed: {name}")
    return result


def verify_all_models(
    models_dir: Path | str | None = None,
    manifest: dict[str, ModelSpec] | None = None,
    *,
    stage: PipelineStage = PipelineStage.CONFIG,
    strict: bool = False,
    verify_hash: bool = True,
) -> dict[str, Any]:
    """Verify every model listed in the manifest and return a structured summary."""
    target_dir = resolve_models_dir(models_dir)
    specs = load_models_manifest() if manifest is None else manifest
    items: list[dict[str, Any]] = []
    missing_or_bad: list[str] = []
    for name in sorted(specs.keys()):
        res = verify_model_file(
            target_dir,
            name,
            specs,
            stage=stage,
            strict=strict,
            verify_hash=verify_hash,
        )
        if not res.ok:
            missing_or_bad.append(name)
        items.append(
            {
                "name": res.name,
                "status": res.status,
                "ok": res.ok,
                "expected_size": res.expected_size,
                "actual_size": res.actual_size,
                "expected_sha256": res.expected_sha256,
                "actual_sha256": res.actual_sha256,
                "reason": res.reason,
                "companions": [c.name for c in res.companions],
            }
        )
    return {
        "models_dir": str(target_dir),
        "manifest_count": len(specs),
        "all_ok": len(missing_or_bad) == 0,
        "failed_models": missing_or_bad,
        "models": items,
    }
