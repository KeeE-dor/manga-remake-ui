"""A0 replayable performance benchmark and strict pixel/semantic comparator.

Real manga pages are loaded and processed strictly in memory and are never
persisted, printed, or leaked into output JSON reports.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import tracemalloc
from typing import Any, Callable
from unittest.mock import patch as mock_patch

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _benchmark_source() -> Path:
    """Respect a baseline supplied on PYTHONPATH before falling back to this checkout."""
    requested = os.environ.get("MANGA_BENCH_SRC")
    if requested:
        src = Path(requested).resolve()
    else:
        src = next((Path(p).resolve() for p in sys.path if Path(p).name == "src"
                    and (Path(p) / "manga_remake/__init__.py").is_file()), PROJECT_ROOT / "src")
    if not (src / "manga_remake/__init__.py").is_file():
        raise ImportError("Invalid benchmark source")
    if sys.path[:1] != [str(src)]:
        sys.path.insert(0, str(src))
    return src


_SRC_DIR = _benchmark_source()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from manga_remake.application import workflow as _workflow_mod
from manga_remake.application.workflow import Pair, Workspace
from manga_remake.domain.config import (
    AlgorithmId,
    ConfigV2,
    MaskCoverageMode,
    MaskExpandLevel,
    TopSharpenLevel,
)
from manga_remake.domain.errors import EngineError, PipelineStage
from manga_remake.domain.types import (
    AlignResult,
    CropRegion,
    MaskResult,
    PageBusinessStatus,
    PageOutcome,
    PageRef,
    PairDecision,
    StageReport,
)
from manga_remake.engines import blend as _blend_mod
from manga_remake.engines import match as _match_mod
from manga_remake.engines.align import coarse, engine as _align_engine_mod, geometry, patch, sampling
from manga_remake.engines.blend import blend_soft_alpha
from manga_remake.engines.mask import build_page_graph, engine as _mask_engine_mod
from manga_remake.engines.match import load_rgb, scan_pages
from manga_remake.inference import layout_service as _layout_service_mod
from manga_remake.inference.layout_service import LayoutInferenceService
from manga_remake.inference.manifest import load_models_manifest
from manga_remake.layout import mask as layout_mask
from manga_remake.pipeline import runner as _runner_mod
from manga_remake.pipeline.cache import BoundedMemoryCache
from manga_remake.pipeline.runner import _page_input_fingerprints
from manga_remake.pipeline.stage import CancelToken, StageContext
from tools.reference.synthetic_gen import build_synthetic_scenarios

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _natural_sort_key(path: Path) -> list[tuple[int, int | str]]:
    parts = re.split(r"(\d+)", path.name.lower())
    return [(0, int(p)) if p.isdigit() else (1, p) for p in parts if p]


def _scan_dir_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS),
        key=_natural_sort_key,
    )


def _sha256_file_hex(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()

_WIN_ABS_PATH_RE = re.compile(r"(?i)(?:^|[\s\"'(=,;])[a-z]:[\\/]")
_UNC_PATH_RE = re.compile(r"\\\\[^\\\s]+\\[^\\\s]+")
_POSIX_ABS_PATH_RE = re.compile(
    r"(?:^|[\s\"'(=,;])/(?:Users|home|var|tmp|opt|etc|mnt|Volumes|root|srv)/"
)
_IMG_EXT_RE = re.compile(r"(?i)\.(?:png|jpe?g|webp|bmp|tiff?|psd|mrp)\b")
_FORBIDDEN_TOKENS = ("测试图集", "底图", "顶图", "image_0025")

_TUNING_TARGETS = frozenset({"005", "006", "045"})
_HOLDOUT_TARGETS = frozenset({"120"})
_HOLDOUT_ANONS = frozenset({"real_08", "real_09"})
_SUPPLEMENTAL_TARGETS = ("017", "023", "025")
_CANONICAL_STAGE_IDS = (
    "align.geometry",
    "mask.detect_top",
    "mask.coverage",
    "enhance.top",
    "blend.soft_alpha",
)
_SPLIT_STAGES = (*_CANONICAL_STAGE_IDS[:4], "enhance.sharpen", "enhance.clean_oob", "blend.soft_alpha")
_SUBSTAGE_KEYS = (
    "decode",
    "fingerprint",
    "resize",
    "patch_search",
    "ransac",
    "warp",
    "coarse_align",
    "ctd",
    "detector",
    "roma",
    "mask_compose",
    "enhance",
    "blend",
    "overhead",
)
_TOP_LEVEL_SUBSTAGES = (
    "decode",
    "fingerprint",
    "coarse_align",
    "ctd",
    "detector",
    "roma",
    "mask_compose",
    "enhance",
    "blend",
)


class SanitizationError(ValueError):
    """Raised when a report contains forbidden paths or raw filenames."""


@dataclass(frozen=True)
class BenchmarkSample:
    page_id: str
    split: str
    source_kind: str
    base_rgb: np.ndarray
    top_rgb: np.ndarray
    raw_ref: PageRef | None = None
    top_ref: PageRef | None = None
    decision: PairDecision | None = None
    raw_objs: list[list[np.ndarray]] | None = None
    top_objs: list[list[np.ndarray]] | None = None
    prior: np.ndarray | None = None
    valid_bounds: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SampleSuite:
    samples: list[BenchmarkSample]
    unverified: list[dict[str, str]]
    summary: dict[str, Any]


def _check_string_sanitized(value: str, location: str) -> None:
    for token in _FORBIDDEN_TOKENS:
        if token in value:
            raise SanitizationError(f"forbidden token at {location}")
    if _WIN_ABS_PATH_RE.search(value) or _UNC_PATH_RE.search(value):
        raise SanitizationError(f"windows absolute path at {location}")
    if _POSIX_ABS_PATH_RE.search(value):
        raise SanitizationError(f"posix absolute path at {location}")
    if _IMG_EXT_RE.search(value):
        raise SanitizationError(f"raw image filename at {location}")


def sanitize_report(obj: Any, *, _loc: str = "$") -> Any:
    """Recursively validate that a report contains no absolute paths or raw filenames."""
    if isinstance(obj, str):
        _check_string_sanitized(obj, _loc)
        return obj
    if isinstance(obj, (int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            key = str(k)
            _check_string_sanitized(key, f"{_loc}.<key>")
            cleaned[key] = sanitize_report(v, _loc=f"{_loc}.{key}")
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [sanitize_report(v, _loc=f"{_loc}[{i}]") for i, v in enumerate(obj)]
    raise SanitizationError(f"unsupported report value type {type(obj).__name__} at {_loc}")


def _sha256_bytes(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr)).hexdigest()


def _array_digest(arr: np.ndarray | None) -> dict[str, Any] | None:
    if arr is None:
        return None
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "sha256": _sha256_bytes(arr),
        "nonzero_count": int(np.count_nonzero(arr)),
    }


def _module_version(name: str) -> str | None:
    if importlib.util.find_spec(name) is None:
        return None
    mod = importlib.import_module(name)
    return str(getattr(mod, "__version__", "unknown"))


def verified_source_digest(src: Path) -> str:
    """Fail on mixed imports. Identify exported source trees even without .git."""
    package = src.resolve() / "manga_remake"
    for name, mod in tuple(sys.modules.items()):
        if name == "manga_remake" or name.startswith("manga_remake."):
            file = getattr(mod, "__file__", None)
            if not file or not Path(file).resolve().is_relative_to(package):
                raise RuntimeError("Unexpected benchmark source for " + name)
    digest = hashlib.sha256()
    for file in sorted(package.rglob("*.py")):
        digest.update(file.relative_to(package).as_posix().encode("utf8") + b"\0")
        digest.update(hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()


def _probe_git_summary(repo_dir: Path) -> dict[str, Any]:
    if not (repo_dir / ".git").exists():
        return {"available": False, "sha": None, "dirty": None, "dirty_count": None}
    try:
        head = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        status = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return {"available": False, "sha": None, "dirty": None, "dirty_count": None}
    if head.returncode != 0 or status.returncode != 0:
        return {"available": False, "sha": None, "dirty": None, "dirty_count": None}
    lines = [ln for ln in status.stdout.splitlines() if ln.strip()]
    return {
        "available": True,
        "sha": head.stdout.strip(),
        "dirty": bool(lines),
        "dirty_count": len(lines),
    }


def _probe_windows_power_scheme() -> dict[str, Any]:
    if platform.system() != "Windows":
        return {"available": False, "scheme": None}
    try:
        proc = subprocess.run(
            ["powercfg", "/getactivescheme"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return {"available": False, "scheme": None}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"available": False, "scheme": None}
    guid = re.search(r"[0-9a-fA-F-]{36}", proc.stdout)
    paren = re.search(r"\(([^()]+)\)", proc.stdout)
    return {
        "available": True,
        "guid": guid.group(0).lower() if guid else None,
        "scheme": paren.group(1).strip() if paren else None,
    }


def _probe_device_and_threads() -> dict[str, Any]:
    torch_info: dict[str, Any] = {"available": False, "cuda": False, "gpu_name": None, "threads": None}
    if importlib.util.find_spec("torch") is not None:
        torch = importlib.import_module("torch")
        cuda_ok = bool(torch.cuda.is_available())
        torch_info = {
            "available": True,
            "cuda": cuda_ok,
            "gpu_name": str(torch.cuda.get_device_name(0)) if cuda_ok else None,
            "threads": int(torch.get_num_threads()),
        }
    ort_providers: list[str] = []
    if importlib.util.find_spec("onnxruntime") is not None:
        ort = importlib.import_module("onnxruntime")
        ort_providers = list(ort.get_available_providers())
    return {
        "torch": torch_info,
        "ort_providers": ort_providers,
        "cpu_fallback_possible": "CPUExecutionProvider" in ort_providers or not torch_info["cuda"],
        "cpu_count": os.cpu_count(),
        "cv2_threads": int(cv2.getNumThreads()),
    }


def _probe_core_signatures() -> dict[str, Any]:
    targets: dict[str, Any] = {
        "sampling.sample": getattr(sampling, "sample", None),
        "sampling.warp": getattr(sampling, "warp", None),
        "sampling._cubic_axis": getattr(sampling, "_cubic_axis", None),
        "geometry.project": getattr(geometry, "project", None),
        "patch._matches": getattr(patch, "_matches", None),
        "patch.register": getattr(patch, "register", None),
        "coarse.coarse_align": getattr(coarse, "coarse_align", None),
        "Workspace.render": getattr(Workspace, "render", None),
        "Workspace.render_inputs": getattr(Workspace, "render_inputs", None),
    }
    out: dict[str, Any] = {}
    for name, fn in targets.items():
        if callable(fn):
            out[name] = {"exists": True, "signature": str(inspect.signature(fn))}
        else:
            out[name] = {"exists": False, "signature": None}
    return out


def _model_manifest_summary() -> dict[str, dict[str, Any]]:
    specs = load_models_manifest()
    return {
        name: {"size": spec.size, "sha256": spec.sha256}
        for name, spec in sorted(specs.items())
    }


def _config_summary(cfg: ConfigV2) -> dict[str, Any]:
    return {
        "align_algorithm": cfg.align.algorithm_id,
        "roma_refine": cfg.mask.roma_refine,
        "koharu_layout": cfg.mask.koharu_layout,
        "mask_model": cfg.mask.model_id,
        "mask_coverage": cfg.mask.mask_coverage.name,
        "mask_expand": cfg.mask.mask_expand.name,
        "top_sharpen": cfg.align.top_sharpen.name,
        "use_gpu": cfg.resource.use_gpu_directml,
        "allow_cpu_fallback": cfg.resource.allow_cpu_fallback,
    }


def collect_metadata(
    samples: list[BenchmarkSample] | None = None,
    config: ConfigV2 | None = None,
) -> dict[str, Any]:
    """Collect sanitized environment, version, model, thread, and signature metadata."""
    cfg = config or ConfigV2()
    libs = {
        pkg: _module_version(pkg)
        for pkg in ("numpy", "cv2", "PIL", "torch", "onnxruntime", "scipy", "psutil")
    }
    sample_table = [
        {
            "page_id": s.page_id,
            "split": s.split,
            "source_kind": s.source_kind,
            "base_shape": list(s.base_rgb.shape),
            "top_shape": list(s.top_rgb.shape),
        }
        for s in (samples or [])
    ]
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "python": platform.python_version(),
        "git": _probe_git_summary(_SRC_DIR.parent),
        "source_sha256": verified_source_digest(_SRC_DIR),
        "libraries": libs,
        "models_manifest": _model_manifest_summary(),
        "runtime": _probe_device_and_threads(),
        "power_scheme": _probe_windows_power_scheme(),
        "config_summary": _config_summary(cfg),
        "core_signatures": _probe_core_signatures(),
        "samples": sample_table,
    }
    return sanitize_report(report)


def _peak_rss_bytes() -> int:
    if importlib.util.find_spec("psutil") is not None:
        psutil = importlib.import_module("psutil")
        info = psutil.Process(os.getpid()).memory_info()
        return int(getattr(info, "peak_wset", info.rss))
    if platform.system() == "Windows":
        import ctypes
        stats = (ctypes.c_size_t * 16)()
        stats[0] = 72
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(stats), 72):
            return int(stats[1])
    return 0


def _gpu_vram_stats() -> dict[str, int]:
    if importlib.util.find_spec("torch") is None:
        return {"allocated_bytes": 0, "peak_allocated_bytes": 0, "peak_reserved_bytes": 0}
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        return {"allocated_bytes": 0, "peak_allocated_bytes": 0, "peak_reserved_bytes": 0}
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def _maybe_gpu_sync(gpu_sync_diag: bool) -> None:
    if not gpu_sync_diag or importlib.util.find_spec("torch") is None:
        return
    torch = importlib.import_module("torch")
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _make_synth_ref(page_id: str, side: str, rgb: np.ndarray) -> PageRef:
    return PageRef(
        source_root_id=side,
        relative_path=f"synthetic/{page_id}",
        display_name=page_id,
        content_fingerprint=_sha256_bytes(rgb)[:32],
        region=CropRegion.FULL,
    )


def _wrap_synth(
    page_id: str,
    base: np.ndarray,
    top: np.ndarray,
    *,
    raw_objs: list[list[np.ndarray]] | None = None,
    top_objs: list[list[np.ndarray]] | None = None,
    prior: np.ndarray | None = None,
    valid_bounds: np.ndarray | None = None,
    meta: dict[str, Any] | None = None,
) -> BenchmarkSample:
    raw_ref = _make_synth_ref(page_id, "raw", base)
    top_ref = _make_synth_ref(page_id, "top", top)
    decision = PairDecision.manual(raw_ref.page_id, top_ref.page_id)
    return BenchmarkSample(
        page_id=page_id,
        split="synthetic",
        source_kind="synthetic",
        base_rgb=base,
        top_rgb=top,
        raw_ref=raw_ref,
        top_ref=top_ref,
        decision=decision,
        raw_objs=raw_objs,
        top_objs=top_objs,
        prior=prior,
        valid_bounds=valid_bounds,
        meta=dict(meta or {}),
    )


def _build_screentone_sample() -> BenchmarkSample:
    h, w = 256, 256
    y, x = np.indices((h, w))
    dots = np.where(((y % 4) < 2) & ((x % 4) < 2), 90, 235).astype(np.uint8)
    base = np.repeat(dots[..., None], 3, axis=2)
    top = base.copy()
    bubble = np.zeros((h, w), dtype=bool)
    bubble[48:208, 48:208] = True
    base[bubble] = 248
    top[bubble] = 248
    base[84:172, 92:118] = 18
    top[108:136, 76:182] = 18
    g = np.zeros((h, w), dtype=bool)
    g[84:172, 92:118] = True
    return _wrap_synth(
        "synth_screentone", base, top,
        raw_objs=[[g], [], [bubble], []],
        top_objs=[[], [], [bubble], []],
        prior=np.zeros((h, w), dtype=np.uint8),
        valid_bounds=np.ones((h, w), dtype=bool),
    )


def _build_fine_lines_sample() -> BenchmarkSample:
    h, w = 256, 256
    base = np.full((h, w, 3), 248, dtype=np.uint8)
    base[::8, :] = 20
    base[:, ::12] = 20
    top = base.copy()
    bubble = np.zeros((h, w), dtype=bool)
    bubble[40:200, 40:200] = True
    base[bubble] = 250
    top[bubble] = 250
    base[80:160, 88:104] = 14
    top[104:124, 72:176] = 14
    g = np.zeros((h, w), dtype=bool)
    g[80:160, 88:104] = True
    return _wrap_synth(
        "synth_fine_lines", base, top,
        raw_objs=[[g], [], [bubble], []],
        top_objs=[[], [], [bubble], []],
        prior=np.zeros((h, w), dtype=np.uint8),
        valid_bounds=np.ones((h, w), dtype=bool),
    )


def _build_perspective_curve_sample() -> BenchmarkSample:
    h, w = 256, 320
    rng = np.random.default_rng(42)
    base = np.full((h, w, 3), 245, dtype=np.uint8)
    cv2.rectangle(base, (24, 24), (296, 232), (24, 24, 24), 2)
    cv2.rectangle(base, (72, 68), (112, 184), (16, 16, 16), -1)
    noise = rng.integers(0, 12, size=(h, w, 3), dtype=np.uint8)
    base = np.clip(base.astype(np.int16) - noise, 0, 255).astype(np.uint8)
    y, x = np.indices((h, w), dtype=np.float32)
    map_x = (x + 3.5 * np.sin(y / 36.0) + 0.015 * (x - w / 2.0)).astype(np.float32)
    map_y = (y + 2.0 * np.cos(x / 48.0)).astype(np.float32)
    top = cv2.remap(base, map_x, map_y, cv2.INTER_CUBIC, borderValue=(245, 245, 245))
    return _wrap_synth(
        "synth_perspective_curve", base, top,
        prior=np.zeros((h, w), dtype=np.uint8),
        valid_bounds=np.ones((h, w), dtype=bool),
    )


def _build_gray_boundary_sample() -> BenchmarkSample:
    h, w = 160, 19 * 12
    base = np.full((h, w, 3), 248, dtype=np.uint8)
    for idx, gray_val in enumerate(range(201, 220)):
        base[20:140, idx * 12:(idx + 1) * 12] = gray_val
    top = base.copy()
    base[50:110, 40:56] = 15
    top[68:88, 96:168] = 15
    bubble = np.zeros((h, w), dtype=bool)
    bubble[20:140, 12:w - 12] = True
    g = np.zeros((h, w), dtype=bool)
    g[50:110, 40:56] = True
    return _wrap_synth(
        "synth_gray_201_219", base, top,
        raw_objs=[[g], [], [bubble], []],
        top_objs=[[], [], [bubble], []],
        prior=np.zeros((h, w), dtype=np.uint8),
        valid_bounds=np.ones((h, w), dtype=bool),
    )


def _build_large_sample(shape: tuple[int, int] = (2880, 2030)) -> BenchmarkSample:
    h, w = shape
    base = np.full((h, w, 3), 246, dtype=np.uint8)
    base[h // 10:h - h // 10:64, :] = 32
    base[:, w // 10:w - w // 10:64] = 32
    top = base.copy()
    top[h // 4:h // 2, w // 4:w // 2] = 250
    top[h // 3:h // 3 + 120, w // 3:w // 3 + 240] = 18
    return _wrap_synth(
        f"synth_large_{w}x{h}", base, top,
        prior=np.zeros((h, w), dtype=np.uint8),
        valid_bounds=np.ones((h, w), dtype=bool),
    )


def build_synthetic_benchmark_samples(*, include_large: bool = False) -> list[BenchmarkSample]:
    """Construct deterministic in-memory synthetic samples covering key edge cases."""
    base_map = build_synthetic_scenarios()
    samples: list[BenchmarkSample] = []
    for name in ("text_shift", "cropped_border", "angled_rotation", "multi_panel", "light_gray_paper"):
        s = base_map[name]
        samples.append(
            _wrap_synth(
                f"synth_{name}", s.base, s.top,
                raw_objs=s.raw_objs, top_objs=s.top_objs,
                prior=s.prior, valid_bounds=s.valid_bounds, meta=s.metadata,
            )
        )
    white = np.full((160, 160, 3), 255, dtype=np.uint8)
    samples.append(
        _wrap_synth(
            "synth_pure_white", white, white.copy(),
            raw_objs=[[], [], [], []], top_objs=[[], [], [], []],
            prior=np.zeros((160, 160), dtype=np.uint8),
            valid_bounds=np.ones((160, 160), dtype=bool),
        )
    )
    samples.append(_build_screentone_sample())
    samples.append(_build_fine_lines_sample())
    samples.append(_build_perspective_curve_sample())
    samples.append(_build_gray_boundary_sample())
    if include_large:
        samples.append(_build_large_sample())
    return samples


def _load_baseline_real_samples(
    raw_dir: Path,
    top_dir: Path,
    baseline_path: Path,
) -> tuple[list[BenchmarkSample], list[dict[str, str]]]:
    if not baseline_path.is_file() or not raw_dir.is_dir() or not top_dir.is_dir():
        return [], [{"key": "baseline_real", "reason": "missing_dirs_or_baseline"}]
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    real = data.get("real_dual_mode", {})
    pages = real.get("rust_reference", {}).get("pages", [])
    target_by_anon = {
        f["anon_id"]: f.get("target_id")
        for f in real.get("target_availability", {}).get("files", [])
        if isinstance(f, dict) and f.get("anon_id")
    }
    raw_idx = {p.content_fingerprint: p for p in scan_pages(raw_dir, "raw")}
    top_idx = {p.content_fingerprint: p for p in scan_pages(top_dir, "top")}
    loaded: list[BenchmarkSample] = []
    unverified: list[dict[str, str]] = []
    for entry in pages:
        anon_id = str(entry["anon_id"])
        tid = target_by_anon.get(anon_id)
        r_ref = raw_idx.get(entry["raw_sha256"])
        t_ref = top_idx.get(entry["top_sha256"])
        if r_ref is None or t_ref is None:
            unverified.append({"key": tid or anon_id, "reason": "sha256_not_found"})
            continue
        is_holdout = (tid in _HOLDOUT_TARGETS) or (anon_id in _HOLDOUT_ANONS)
        split = "holdout" if is_holdout else "tuning"
        page_id = f"holdout_{tid or anon_id}" if is_holdout else (f"target_{tid}" if tid else anon_id)
        anon_raw = replace(r_ref, relative_path=page_id, display_name=page_id)
        anon_top = replace(t_ref, relative_path=page_id, display_name=page_id)
        loaded.append(
            BenchmarkSample(
                page_id=page_id,
                split=split,
                source_kind="real",
                base_rgb=load_rgb(r_ref),
                top_rgb=load_rgb(t_ref),
                raw_ref=anon_raw,
                top_ref=anon_top,
                decision=PairDecision.manual(anon_raw.page_id, anon_top.page_id),
                meta={"anon_id": anon_id, "target_id": tid},
            )
        )
    return loaded, unverified


def _load_supplemental_samples(
    raw_dir: Path,
    top_dir: Path,
    manifest_path: Path,
) -> tuple[list[BenchmarkSample], list[dict[str, str]]]:
    if not manifest_path.is_file() or not raw_dir.is_dir() or not top_dir.is_dir():
        return [], [{"key": k, "reason": "supplemental_manifest_or_dir_missing"} for k in _SUPPLEMENTAL_TARGETS]
    extra = json.loads(manifest_path.read_text(encoding="utf-8"))
    # The confirmed supplement may live outside the P0 fixture tree.
    raw_dir = Path(extra.get("raw_dir") or raw_dir)
    top_dir = Path(extra.get("top_dir") or top_dir)
    if not raw_dir.is_dir() or not top_dir.is_dir():
        return [], [{"key": k, "reason": "supplemental_dir_missing"} for k in _SUPPLEMENTAL_TARGETS]
    raw_files = _scan_dir_images(raw_dir)
    top_files = _scan_dir_images(top_dir)
    loaded: list[BenchmarkSample] = []
    unverified: list[dict[str, str]] = []
    for key in _SUPPLEMENTAL_TARGETS:
        hashes = extra.get(key)
        if not isinstance(hashes, list) or len(hashes) != 2:
            unverified.append({"key": key, "reason": "missing_manifest_hashes"})
            continue
        r_matches = [p for p in raw_files if p.stem == key]
        t_matches = [p for p in top_files if p.stem == key]
        if len(r_matches) != 1 or len(t_matches) != 1:
            unverified.append({"key": key, "reason": "stem_missing_or_ambiguous"})
            continue
        if _sha256_file_hex(r_matches[0]) != hashes[0] or _sha256_file_hex(t_matches[0]) != hashes[1]:
            unverified.append({"key": key, "reason": "sha256_mismatch"})
            continue
        page_id = f"supp_{key}"
        r_ref = PageRef("raw", page_id, page_id, hashes[0], path=r_matches[0])
        t_ref = PageRef("top", page_id, page_id, hashes[1], path=t_matches[0])
        loaded.append(
            BenchmarkSample(
                page_id=page_id,
                split="supplemental",
                source_kind="real",
                base_rgb=load_rgb(r_ref),
                top_rgb=load_rgb(t_ref),
                raw_ref=r_ref,
                top_ref=t_ref,
                decision=PairDecision.manual(r_ref.page_id, t_ref.page_id),
                meta={"target_id": key},
            )
        )
    return loaded, unverified


def load_sample_suite(
    *,
    raw_dir: Path | None = None,
    top_dir: Path | None = None,
    baseline_path: Path | None = None,
    supplemental_path: Path | None = None,
    include_real: bool = True,
    include_synthetic: bool = True,
    include_large_synthetic: bool = False,
) -> SampleSuite:
    """Load real (tuning/holdout/supplemental) and synthetic benchmark samples in memory."""
    samples: list[BenchmarkSample] = []
    unverified: list[dict[str, str]] = []
    if include_real and raw_dir is not None and top_dir is not None:
        b_path = baseline_path or (PROJECT_ROOT / "docs" / "migration" / "baseline.json")
        s_path = supplemental_path or (PROJECT_ROOT / ".local" / "p5-samples.json")
        real_items, real_unv = _load_baseline_real_samples(raw_dir, top_dir, b_path)
        supp_items, supp_unv = _load_supplemental_samples(raw_dir, top_dir, s_path)
        samples.extend(real_items)
        samples.extend(supp_items)
        unverified.extend(real_unv)
        unverified.extend(supp_unv)
    if include_synthetic:
        samples.extend(build_synthetic_benchmark_samples(include_large=include_large_synthetic))
    split_counts: dict[str, int] = {}
    for s in samples:
        split_counts[s.split] = split_counts.get(s.split, 0) + 1
    summary = {"total": len(samples), "splits": split_counts, "unverified_count": len(unverified)}
    return SampleSuite(samples=samples, unverified=unverified, summary=summary)


def filter_samples(
    samples: list[BenchmarkSample],
    *,
    splits: str = "",
    pages: str = "",
    real_only: bool = False,
) -> list[BenchmarkSample]:
    """Filter loaded benchmark samples by source_kind, split names, and/or page_id."""
    selected = list(samples)
    if real_only:
        selected = [s for s in selected if s.source_kind == "real"]
    if splits.strip():
        wanted_splits = {item.strip() for item in splits.split(",") if item.strip()}
        selected = [s for s in selected if s.split in wanted_splits]
    if pages.strip():
        wanted_pages = {item.strip() for item in pages.split(",") if item.strip()}
        selected = [s for s in selected if s.page_id in wanted_pages]
    return selected


def compare_arrays(
    expected: np.ndarray | None,
    actual: np.ndarray | None,
    *,
    name: str,
    is_rgb: bool = False,
) -> dict[str, Any]:
    """Strictly compare two arrays (or None), including position-sensitive diff fingerprint."""
    if expected is None and actual is None:
        return {
            "name": name, "passed": True, "mismatch_kind": None,
            "diff_px": 0, "max_abs_diff": 0, "diff_pos_sha16": None,
        }
    if (expected is None) != (actual is None):
        return {
            "name": name, "passed": False, "mismatch_kind": "none_vs_array",
            "diff_px": -1, "max_abs_diff": -1, "diff_pos_sha16": None,
        }
    assert expected is not None and actual is not None
    if expected.dtype != actual.dtype:
        return {
            "name": name, "passed": False, "mismatch_kind": "dtype_mismatch",
            "expected_dtype": str(expected.dtype), "actual_dtype": str(actual.dtype),
            "diff_px": -1, "max_abs_diff": -1, "diff_pos_sha16": None,
        }
    if expected.shape != actual.shape:
        return {
            "name": name, "passed": False, "mismatch_kind": "shape_mismatch",
            "expected_shape": list(expected.shape), "actual_shape": list(actual.shape),
            "diff_px": -1, "max_abs_diff": -1, "diff_pos_sha16": None,
        }
    exp_sha = _sha256_bytes(expected)
    act_sha = _sha256_bytes(actual)
    if expected.size == 0:
        return {
            "name": name, "passed": True, "mismatch_kind": None,
            "diff_px": 0, "max_abs_diff": 0, "diff_pos_sha16": None,
            "expected_sha256": exp_sha, "actual_sha256": act_sha,
        }
    diff_mask = np.any(expected != actual, axis=-1) if (is_rgb or expected.ndim == 3) else (expected != actual)
    diff_px = int(np.count_nonzero(diff_mask))
    if diff_px == 0:
        return {
            "name": name, "passed": exp_sha == act_sha, "mismatch_kind": None,
            "diff_px": 0, "max_abs_diff": 0, "diff_pos_sha16": None,
            "expected_sha256": exp_sha, "actual_sha256": act_sha,
        }
    if expected.dtype == np.bool_:
        max_abs = 1
    else:
        max_abs = int(np.max(np.abs(expected.astype(np.int64) - actual.astype(np.int64))))
    pos_sha = hashlib.sha256(np.packbits(diff_mask.ravel()).tobytes()).hexdigest()[:16]
    first_idx = tuple(int(c[0]) for c in np.nonzero(diff_mask))
    return {
        "name": name, "passed": False, "mismatch_kind": "pixel_diff",
        "diff_px": diff_px, "max_abs_diff": max_abs,
        "diff_pos_sha16": pos_sha, "first_diff_coord": list(first_idx),
        "expected_sha256": exp_sha, "actual_sha256": act_sha,
    }


def _stage_ids_for_reports(reports: list[Any] | tuple[Any, ...], graph: Any = None) -> list[str]:
    """Disabled nodes also emit a passthrough report. Keep their position."""
    if graph is not None:
        return [spec.stage_id for spec in graph.ordered_specs]
    if all(isinstance(r, dict) and "stage_id" in r for r in reports):
        return [r["stage_id"] for r in reports]
    resolved: list[str] = []
    seg_seen = 0
    for idx, rep in enumerate(reports):
        if isinstance(rep, dict):
            if rep.get("stage_id"):
                resolved.append(str(rep["stage_id"]))
                continue
            if rep.get("stage") in _CANONICAL_STAGE_IDS:
                resolved.append(str(rep["stage"]))
                continue
            st_val = str(rep.get("stage", idx))
        else:
            st = getattr(rep, "stage", None)
            st_val = st.value if hasattr(st, "value") else str(idx)
        if st_val == PipelineStage.ALIGN.value:
            resolved.append("align.geometry")
        elif st_val == PipelineStage.SEGMENT.value:
            resolved.append("mask.detect_top" if seg_seen == 0 else "mask.coverage")
            seg_seen += 1
        elif st_val == PipelineStage.ENHANCE.value:
            resolved.append("enhance.top")
        elif st_val == PipelineStage.BLEND.value:
            resolved.append("blend.soft_alpha")
        else:
            resolved.append(st_val)
    return resolved


def _extract_coarse_metrics(rep: Any) -> dict[str, Any] | None:
    details = rep.get("details") if isinstance(rep, dict) else getattr(rep, "details", None)
    actual_alg = rep.get("actual_algorithm") if isinstance(rep, dict) else getattr(rep, "actual_algorithm", None)
    if not isinstance(details, dict):
        return None
    coarse_dict = details.get("coarse")
    coarse_ms = details.get("coarse_ms")
    if not isinstance(coarse_dict, dict) and coarse_ms is None:
        return None
    out: dict[str, Any] = {}
    if isinstance(coarse_dict, dict) and "mae_after" in coarse_dict and coarse_dict["mae_after"] is not None:
        out["mae_after"] = round(float(coarse_dict["mae_after"]), 6)
    if isinstance(coarse_dict, dict):
        for key in ("inliers", "patch_inliers"):
            if key in coarse_dict:
                out[key] = int(coarse_dict[key])
    if actual_alg is not None:
        out["route"] = str(actual_alg)
    if coarse_ms is not None:
        out["coarse_ms"] = round(float(coarse_ms), 4)
    return out or None


@contextmanager
def capture_render(runner):
    """Observe one serial benchmark render, including stages deliberately not cached."""
    raw = {}
    traces = {}
    run_stage = runner._run_stage

    def capture_stage(*args, **kwargs):
        result = run_stage(*args, **kwargs)
        if len(args) >= 2 and hasattr(args[0], "ordered_specs"):
            raw.setdefault("plan", tuple(args[0].ordered_specs))
            raw.setdefault("observed", []).append((args[1].stage_id, result[1]))
        for key in ("align_result", "mask_result"):
            if key in result[0]:
                raw[key] = result[0][key]
        return result

    def trace(fn, key):
        def record(src, dst, *args, **kwargs):
            matrix, ids = fn(src, dst, *args, **kwargs)
            # Hash indices and corresponding ordered points. Never persist coordinates.
            traces[key] = (len(ids), _sha256_bytes(ids.astype("<i8")),
                           _sha256_bytes(src[ids]), _sha256_bytes(dst[ids]))
            return matrix, ids
        return record

    with mock_patch.object(runner, "_run_stage", capture_stage), \
         mock_patch.object(patch, "ransac", trace(patch.ransac, "patch_inliers")), \
         mock_patch.object(geometry, "ransac", trace(geometry.ransac, "inliers")):
        yield raw, traces


def captured_bundle(out, evidence, *, locked, stage_ids=None):
    raw, traces = evidence
    bundle = _build_enriched_bundle(out, align_result=raw.get("align_result"),
                                    mask_result=raw.get("mask_result"), locked=locked, stage_ids=stage_ids)
    errors = []
    if "plan" in raw:
        specs = raw["plan"]
        bundle["planned_ids"] = [s.stage_id for s in specs]
        bundle["stage_ids"] = [key for key, _ in raw["observed"]]
        if len(out.reports) != len(specs) or len(raw["observed"]) != len(specs):
            errors.append("incomplete_execution")
        else:
            for spec, (_, observed), report in zip(specs, raw["observed"], out.reports, strict=True):
                if observed is not report or report.stage != spec.pipeline_stage:
                    errors.append("report_order:" + spec.stage_id)
                if not spec.enabled and (report.cache_hit or report.actual_algorithm != "passthrough"):
                    errors.append("invalid_bypass:" + spec.stage_id)
    if raw.get("align_result") is None or raw.get("mask_result") is None:
        errors.append("missing_stage_result")
    coarse_info = out.reports[0].details.get("coarse", {}) if out.reports else {}
    counts = {key: coarse_info[key] for key in ("inliers", "patch_inliers") if key in coarse_info}
    if counts != {key: value[0] for key, value in traces.items()}:
        errors.append("inlier_trace_mismatch")
    bundle["inliers"] = traces or None
    bundle["evidence_errors"] = errors
    return bundle


def _build_enriched_bundle(
    result: Any,
    *,
    align_result: AlignResult | None = None,
    mask_result: MaskResult | None = None,
    locked: bool | None = None,
    stage_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Combine PageOutcome and stage outputs to cover all seven arrays."""
    bundle = dict(_extract_bundle(result))
    if align_result is not None:
        bundle["aligned_top"] = align_result.aligned_top
        bundle["refine_route"] = align_result.route
        bundle["valid_mask"] = align_result.valid_mask
        bundle["warped_prior"] = align_result.warped_prior
        if align_result.valid_mask is not None:
            bundle["valid_stats"] = {
                "valid_px": int(np.count_nonzero(align_result.valid_mask)),
                "in_bounds_pct": round(float(np.mean(align_result.valid_mask)) * 100.0, 2),
            }
    if mask_result is not None:
        if bundle.get("coverage_mask") is None and mask_result.coverage_mask is not None:
            bundle["coverage_mask"] = mask_result.coverage_mask
        if bundle.get("text_mask") is None and mask_result.text_mask is not None:
            bundle["text_mask"] = mask_result.text_mask
        bundle["oob_mask"] = mask_result.oob_mask
    if locked is not None:
        bundle["locked"] = bool(locked)
    if stage_ids is not None:
        bundle["stage_ids"] = list(stage_ids)
    return bundle


def _extract_bundle(result: Any) -> dict[str, Any]:
    """Normalize a PageOutcome or dict bundle into canonical array and semantic fields."""
    if isinstance(result, dict):
        return result
    if isinstance(result, PageOutcome):
        layers = result.layers
        align_rep = result.reports[0] if result.reports else None
        return {
            "aligned_top": layers.top if layers else None,
            "valid_mask": None,
            "warped_prior": None,
            "coverage_mask": layers.mask if layers else None,
            "text_mask": layers.review_text if layers else None,
            "oob_mask": None,
            "flattened": layers.flattened if layers else None,
            "pair_status": result.status.value,
            "locked": None,
            "actual_algorithm": align_rep.actual_algorithm if align_rep else None,
            "coarse_route": align_rep.actual_algorithm if align_rep else None,
            "valid_stats": None,
            "inliers": None,  # A count is not evidence of the ordered inliers.
            "needs_review": result.status == PageBusinessStatus.NEEDS_REVIEW,
            "warning_codes": sorted(set(result.warnings)),
            "error_kind": result.error.code.value if result.error else None,
            "reports": list(result.reports),
        }
    raise TypeError(f"Unsupported render result type: {type(result).__name__}")


def _canonical_inliers_digest(inliers: Any) -> str | None:
    if inliers is None:
        return None
    if isinstance(inliers, np.ndarray):
        return hashlib.sha256(np.ascontiguousarray(inliers).tobytes()).hexdigest()[:16]
    payload = json.dumps(inliers, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


_ARRAY_SPECS = (
    ("aligned_top", "align.geometry", True),
    ("valid_mask", "align.geometry", False),
    ("warped_prior", "align.geometry", False),
    ("coverage_mask", "mask.coverage", False),
    ("text_mask", "mask.coverage", False),
    ("oob_mask", "mask.coverage", False),
    ("flattened", "blend.soft_alpha", True),
)

_SEMANTIC_FIELDS = (
    ("pair_status", "match"),
    ("locked", "match"),
    ("actual_algorithm", "align.geometry"),
    ("coarse_route", "align.geometry"),
    ("valid_stats", "align.geometry"),
    ("needs_review", "pipeline"),
    ("error_kind", "pipeline"),
)


def compare_render_results(expected: Any, actual: Any, *, page_id: str) -> dict[str, Any]:
    """Compare all 7 output arrays and semantic business metadata strictly."""
    exp = _extract_bundle(expected)
    act = _extract_bundle(actual)
    array_diffs: dict[str, Any] = {}
    first_failure: dict[str, Any] | None = None
    branch = act.get("coarse_route") or act.get("actual_algorithm")
    warns = sorted(set(act.get("warning_codes") or ()))

    for field_name, stage, is_rgb in _ARRAY_SPECS:
        res = compare_arrays(exp.get(field_name), act.get(field_name), name=field_name, is_rgb=is_rgb)
        array_diffs[field_name] = res
        if not res["passed"] and first_failure is None:
            first_failure = {
                "page_id": page_id, "stage": stage, "field": field_name,
                "diff_px": res["diff_px"], "max_abs_diff": res["max_abs_diff"],
                "branch_path": branch, "warning_codes": warns,
                "mismatch_kind": res["mismatch_kind"],
                "diff_pos_sha16": res.get("diff_pos_sha16"),
            }

    semantic_diffs: list[dict[str, Any]] = []
    for key, stage in _SEMANTIC_FIELDS:
        if exp.get(key) != act.get(key):
            item = {"field": key, "stage": stage, "expected": exp.get(key), "actual": act.get(key)}
            semantic_diffs.append(item)
            if first_failure is None:
                first_failure = {
                    "page_id": page_id, "stage": stage, "field": key,
                    "diff_px": 0, "max_abs_diff": 0, "branch_path": branch,
                    "warning_codes": warns, "mismatch_kind": f"semantic_{key}_mismatch",
                }

    exp_warn = sorted(set(exp.get("warning_codes") or ()))
    if exp_warn != warns:
        semantic_diffs.append({"field": "warning_codes", "stage": "pipeline", "expected": exp_warn, "actual": warns})
        if first_failure is None:
            first_failure = {
                "page_id": page_id, "stage": "pipeline", "field": "warning_codes",
                "diff_px": 0, "max_abs_diff": 0, "branch_path": branch,
                "warning_codes": warns, "mismatch_kind": "semantic_warning_codes_mismatch",
            }

    exp_inl = _canonical_inliers_digest(exp.get("inliers"))
    act_inl = _canonical_inliers_digest(act.get("inliers"))
    if exp_inl != act_inl:
        semantic_diffs.append({"field": "inliers", "stage": "align.geometry", "expected": exp_inl, "actual": act_inl})
        if first_failure is None:
            first_failure = {
                "page_id": page_id, "stage": "align.geometry", "field": "inliers",
                "diff_px": 0, "max_abs_diff": 0, "branch_path": branch,
                "warning_codes": warns, "mismatch_kind": "semantic_inliers_mismatch",
            }

    return {
        "page_id": page_id,
        "passed": first_failure is None,
        "first_failure": first_failure,
        "arrays": array_diffs,
        "semantic_diffs": semantic_diffs,
    }


def _matches_plan(ids, planned):
    if not isinstance(planned, (tuple, list)) or not all(isinstance(k, str) for k in ids):
        return False
    if list(ids) != list(planned) or len(ids) != len(set(ids)):
        return False
    if tuple(ids) == _CANONICAL_STAGE_IDS:
        return True
    return (tuple(ids[:4]) == _SPLIT_STAGES[:4] and tuple(ids[-2:]) == _SPLIT_STAGES[-2:]
            and "enhance.sharpen" in ids[4:-2] and all(k.startswith("enhance.") for k in ids[4:-2]))


def _repeat_hits(graph, reports):
    specs = graph.ordered_specs
    if not specs or len(specs) != len(reports):
        return False
    split = any(s.stage_id == "enhance.clean_oob" for s in specs)
    for spec, report in zip(specs, reports, strict=True):
        view = split and spec.stage_id == "enhance.top"
        inactive = spec.stage_id == "enhance.sharpen" and report.actual_algorithm == spec.stage_id
        if report.cache_hit != (spec.enabled and not view and not inactive):
            return False
    return True


def validate_effective_render(
    result: Any,
    *,
    expected_mode: MaskCoverageMode | str,
    expect_all_miss: bool = False,
    allow_full_top: bool = False,
    require_non_empty: bool = True,
) -> dict[str, Any]:
    """Assert non-degenerate output, no silent full-top fallback, and optional all-miss check."""
    bundle = _extract_bundle(result)
    reasons = list(bundle.get("evidence_errors", ()))
    status = bundle.get("pair_status")
    if status not in ("completed", "needs_review"):
        reasons.append(f"invalid_status:{status}")
    flat = bundle.get("flattened")
    if flat is None or (isinstance(flat, np.ndarray) and flat.size == 0):
        reasons.append("missing_flattened")
    cov = bundle.get("coverage_mask")
    if not allow_full_top:
        if cov is None:
            reasons.append("silent_full_top_none_mask")
        elif isinstance(cov, np.ndarray) and cov.size > 0 and bool(np.all(cov == 255)):
            reasons.append("silent_full_top_all_255")
        elif require_non_empty and isinstance(cov, np.ndarray) and int(np.count_nonzero(cov)) == 0:
            reasons.append("empty_coverage_mask")
    reports = bundle.get("reports") or []
    stage_ids = bundle.get("stage_ids") or _stage_ids_for_reports(reports)
    planned = bundle.get("planned_ids", _CANONICAL_STAGE_IDS)
    if len(reports) != len(planned):
        reasons.append(f"unexpected_stage_count:{len(reports)}")
    if not _matches_plan(stage_ids, planned) or any(
            isinstance(r, dict) and r.get("stage_id", key) != key for key, r in zip(stage_ids, reports)):
        reasons.append("unexpected_stage_order")
    if expect_all_miss:
        hit_stages = [
            stage_ids[i] if i < len(stage_ids) else str(i)
            for i, r in enumerate(reports)
            if bool(r.get("cache_hit") if isinstance(r, dict) else getattr(r, "cache_hit", False))
        ]
        if hit_stages:
            reasons.append(f"unexpected_cache_hit:{','.join(hit_stages)}")
    mode_name = expected_mode.name if isinstance(expected_mode, MaskCoverageMode) else str(expected_mode)
    for rep in reports:
        details = rep.get("details", {}) if isinstance(rep, dict) else rep.details
        actual = (details or {}).get("coverage")
        if actual is not None and MaskCoverageMode(actual).name != mode_name:
            reasons.append("unexpected_coverage_mode")
    return {"passed": not reasons, "expected_mode": mode_name, "reasons": reasons}


def digest_render_result(result: Any, *, graph: Any = None) -> dict[str, Any]:
    """Extract a zero-pixel-leakage digest suitable for baseline freezing and comparison."""
    bundle = _extract_bundle(result)
    arrays = {name: _array_digest(bundle.get(name)) for name, _, _ in _ARRAY_SPECS}
    reports = bundle.get("reports") or []
    stage_ids = bundle.get("stage_ids") or _stage_ids_for_reports(reports, graph=graph)
    stages = []
    for idx, rep in enumerate(reports):
        stage_id = stage_ids[idx] if idx < len(stage_ids) else str(idx)
        if isinstance(rep, StageReport):
            entry: dict[str, Any] = {
                "stage_id": stage_id,
                "stage": stage_id,
                "pipeline_stage": rep.stage.value,
                "actual_algorithm": rep.actual_algorithm,
                "device": rep.device,
                "elapsed_ms": float(rep.elapsed_ms),
                "cache_hit": bool(rep.cache_hit),
                "warning_codes": list(rep.warning_codes),
            }
            coarse_info = _extract_coarse_metrics(rep)
            if coarse_info is not None:
                entry["coarse"] = coarse_info
            stages.append(entry)
        elif isinstance(rep, dict):
            entry = dict(rep)
            entry.setdefault("stage_id", stage_id)
            entry["stage"] = stage_id
            coarse_info = _extract_coarse_metrics(rep)
            if coarse_info is not None and "coarse" not in entry:
                entry["coarse"] = coarse_info
            stages.append(entry)
    return sanitize_report({
        "arrays": arrays,
        "pair_status": bundle.get("pair_status"),
        "locked": bundle.get("locked"),
        "actual_algorithm": bundle.get("actual_algorithm"),
        "coarse_route": bundle.get("coarse_route"),
        "refine_route": bundle.get("refine_route"),
        "valid_stats": bundle.get("valid_stats"),
        "inliers_digest": _canonical_inliers_digest(bundle.get("inliers")),
        "needs_review": bool(bundle.get("needs_review", False)),
        "warning_codes": sorted(set(bundle.get("warning_codes") or ())),
        "error_kind": bundle.get("error_kind"),
        "stages": stages,
        "planned_ids": bundle.get("planned_ids", stage_ids if graph else _CANONICAL_STAGE_IDS),
    })


def _stage_semantics(digest, collapse=False):
    stages = []
    for entry in digest.get("stages", []):
        data = {k: v for k, v in entry.items() if k != "elapsed_ms"}
        if "coarse" in data:
            data["coarse"] = {k: v for k, v in data["coarse"].items() if k != "coarse_ms"}
        stages.append(data)
    if not collapse or tuple(s["stage_id"] for s in stages) != _SPLIT_STAGES:
        return stages
    # The original enhancer reported both operations in a single CPU stage.
    source, sharp, clean = stages[3:6]
    if any(s.get("warning_codes") != [] or s.get("cache_hit") is not False or s.get("device") != "cpu"
           for s in stages[3:6]):
        return stages
    if source.get("actual_algorithm") != "enhance.top" or sharp.get("actual_algorithm") not in (
            "sharpen", "passthrough", "enhance.sharpen"):
        return stages
    if clean.get("actual_algorithm") not in ("clean_oob", "passthrough"):
        return stages
    actual = "sharpen_clean_oob" if clean["actual_algorithm"] == "clean_oob" else "passthrough"
    return [*stages[:3], dict(source, actual_algorithm=actual), stages[-1]]


def _valid_plan_digest(digest):
    ids = [s.get("stage_id") for s in digest.get("stages", [])]
    return _matches_plan(ids, digest.get("planned_ids", _CANONICAL_STAGE_IDS))


def missing_evidence(digest):
    """Validate required arrays by actual mask route, including two equally incomplete reports."""
    stages = digest.get("stages", [])
    route = next((s.get("actual_algorithm") for s in stages if s.get("stage_id") == "mask.coverage"), None)
    required = ["aligned_top", "valid_mask", "flattened"]
    if route != AlgorithmId.MASK_FULL_TOP:
        required.append("coverage_mask")
        if digest.get("refine_route") != "align_only":
            required.append("warped_prior")
        if route not in (AlgorithmId.MASK_BLANK_PROJECT, "ctd_fallback", "ctd_dual"):
            required.extend(("text_mask", "oob_mask"))
    arrays = digest.get("arrays", {})
    missing = ["arrays." + k for k in required if not (arrays.get(k) or {}).get("sha256")]
    info = stages[0].get("coarse", {}) if stages else {}
    alg = str(digest.get("actual_algorithm"))
    # Legacy XFeat reports hashed a scalar count. Require the new count metadata
    # alongside the separate ordered trace so a legacy hash cannot pass by itself.
    if ("+patch_homography" in alg or alg == "resize+patch_check") and "patch_inliers" not in info:
        missing.append("patch_inliers")
    if "xfeat" in alg and "inliers" not in info:
        missing.append("inliers")
    if ("inliers" in info or "patch_inliers" in info) and not digest.get("inliers_digest"):
        missing.append("inliers_digest")
    return missing


def compare_digests(expected: dict[str, Any], actual: dict[str, Any], *, page_id: str) -> dict[str, Any]:
    """Compare two zero-leakage render digests strictly; any 1 px change alters sha256."""
    mismatches: list[dict[str, Any]] = []
    for side, digest in (("expected", expected), ("actual", actual)):
        for field in missing_evidence(digest):
            mismatches.append({"field": field, "missing": side})
    exp_arr = expected.get("arrays", {})
    act_arr = actual.get("arrays", {})
    for name, _, _ in _ARRAY_SPECS:
        if exp_arr.get(name) != act_arr.get(name):
            mismatches.append({"field": f"arrays.{name}", "expected": exp_arr.get(name), "actual": act_arr.get(name)})
    for key in ("pair_status", "locked", "actual_algorithm", "coarse_route", "refine_route", "valid_stats",
                "inliers_digest", "needs_review", "warning_codes", "error_kind"):
        if expected.get(key) != actual.get(key):
            mismatches.append({"field": key, "expected": expected.get(key), "actual": actual.get(key)})
    collapse = len(expected.get("stages", ())) != len(actual.get("stages", ()))
    if (not _valid_plan_digest(expected) or not _valid_plan_digest(actual)
            or _stage_semantics(expected, collapse) != _stage_semantics(actual, collapse)):
        mismatches.append({"field": "stages"})
    return {"page_id": page_id, "passed": not mismatches, "mismatches": mismatches}


def compute_stats(values_ms: list[float]) -> dict[str, Any]:
    """Compute exact n, min, p50, p95, max, and mean in milliseconds."""
    if not values_ms:
        return {"n": 0, "min_ms": None, "p50_ms": None, "p95_ms": None, "max_ms": None, "mean_ms": None}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "n": int(arr.size),
        "min_ms": round(float(np.min(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }


def compute_speedup_ratio(baseline_p50: float, candidate_p50: float) -> float:
    """Exact relative reduction: (baseline_p50 - candidate_p50) / baseline_p50."""
    if baseline_p50 <= 0.0:
        raise ValueError("baseline_p50 must be positive")
    return float((baseline_p50 - candidate_p50) / baseline_p50)


def _time_callable(fn: Callable[[], Any], iters: int, *, gpu_sync_diag: bool = False) -> tuple[dict[str, Any], Any]:
    last = fn()
    _maybe_gpu_sync(gpu_sync_diag)
    samples_ms: list[float] = []
    for _ in range(max(1, iters)):
        t0 = time.perf_counter()
        last = fn()
        _maybe_gpu_sync(gpu_sync_diag)
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    return compute_stats(samples_ms), last


def _micro_a1_sampling(
    shape: tuple[int, int],
    iters: int,
    *,
    warp_iters: int | None = None,
) -> dict[str, Any]:
    h, w = shape
    rng = np.random.default_rng(1234)
    base = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    top = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    mat = np.array([[1.002, 0.001, -1.5], [-0.001, 0.998, 2.0], [1e-6, -1e-6, 1.0]], dtype=np.float64)
    inv = np.linalg.inv(mat)
    strip_h = min(48, h)
    actual_iters = max(1, iters)
    actual_warp_iters = max(1, actual_iters if warp_iters is None else warp_iters)

    mesh_stats, xy = _time_callable(
        lambda: np.stack(np.meshgrid(np.arange(w), np.arange(strip_h)), -1), actual_iters
    )
    proj_stats, coords = _time_callable(lambda: geometry.project(inv, xy), actual_iters)
    cubic_stats, xs = _time_callable(lambda: sampling._cubic_axis(coords[..., 0], w), actual_iters)
    ys = sampling._cubic_axis(coords[..., 1], h)

    def _accum() -> np.ndarray:
        acc = np.zeros((*coords.shape[:2], 3), float)
        for iy, wy in ys:
            acc += wy * sum(top[iy, ix] * wx for ix, wx in xs)
        return acc

    accum_stats, _ = _time_callable(_accum, actual_iters)
    sample_stats, _ = _time_callable(lambda: sampling.sample(top, coords, 255), actual_iters)
    warp_none_stats, _ = _time_callable(
        lambda: sampling.warp(top, (h, w), lambda p: geometry.project(inv, p), fill=None), actual_warp_iters
    )
    warp_fill_stats, _ = _time_callable(
        lambda: sampling.warp(top, (h, w), lambda p: geometry.project(inv, p), fill=base), actual_warp_iters
    )
    return {
        "shape": [h, w],
        "meshgrid_strip": mesh_stats,
        "geometry_project_strip": proj_stats,
        "cubic_axis_strip": cubic_stats,
        "pixel_accumulate_strip": accum_stats,
        "sampling_sample_strip": sample_stats,
        "sampling_warp_fill_none": warp_none_stats,
        "sampling_warp_fill_base": warp_fill_stats,
    }


def _instrumented_patch_matches(a: np.ndarray, b: np.ndarray, sa: np.ndarray, sb: np.ndarray, radius: int) -> dict[str, Any]:
    margin = radius + 9
    coarse_ms, fine_ms = 0.0, 0.0
    valid_anchors, coarse_hits, fine_hits = 0, 0, 0
    discards = {"coarse_dark_ink_range": 0, "coarse_cost_threshold": 0, "fine_rejected": 0}
    tracemalloc.start()
    try:
        for i in range(144):
            x = margin + (sa.shape[1] - 2 * margin) * (i % 12) // 11
            y = margin + (sa.shape[0] - 2 * margin) * (i // 12) // 11
            ref = sa[y - 7:y + 8, x - 7:x + 8].astype(np.int16)
            if not 14 <= np.count_nonzero(ref < 110) <= 200:
                discards["coarse_dark_ink_range"] += 1
                continue
            valid_anchors += 1
            t0 = time.perf_counter()
            offset = patch._search(sa, sb, x, y, 0, 0, radius, 1)
            coarse_ms += (time.perf_counter() - t0) * 1000.0
            if offset is None:
                discards["coarse_cost_threshold"] += 1
                continue
            coarse_hits += 1
            t1 = time.perf_counter()
            fine = patch._search(a, b, 4 * x, 4 * y, 4 * offset[0], 4 * offset[1], 4, 3)
            fine_ms += (time.perf_counter() - t1) * 1000.0
            if fine is None:
                discards["fine_rejected"] += 1
            else:
                fine_hits += 1
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        "coarse_search_ms": round(coarse_ms, 4),
        "fine_search_ms": round(fine_ms, 4),
        "valid_anchors": valid_anchors,
        "coarse_candidates": valid_anchors * (2 * radius + 1)**2,
        "coarse_matches": coarse_hits,
        "fine_matches": fine_hits,
        "discards": discards,
        "peak_temp_bytes": int(peak_bytes),
    }


def _micro_a2_patch(shape: tuple[int, int], iters: int) -> dict[str, Any]:
    h, w = shape
    # Four-pixel cells retain contrast after thumbnail reduction at both search scales.
    cells = np.random.default_rng(72).integers(0, 2, ((h + 3)//4, (w + 3)//4, 1), np.uint8)
    base = (cells * 255).repeat(4, 0).repeat(4, 1)[:h, :w].repeat(3, 2)
    top = np.roll(base, shift=(4, -4), axis=(0, 1))
    gray_stats, a = _time_callable(lambda: patch.gray(base), iters)
    b = patch.gray(top)
    thumb_stats, sa = _time_callable(lambda: patch.thumbnail(a), iters)
    sb = patch.thumbnail(b)
    radius = min(56, max(5, min(shape) // 42))
    matches_stats, matches = _time_callable(lambda: list(patch._matches(a, b, sa, sb, radius)), iters)
    diag = _instrumented_patch_matches(a, b, sa, sb, radius)
    if len(matches) < 12 or diag["fine_matches"] != len(matches):
        raise ValueError("Patch benchmark did not exercise both matching passes")
    reg_stats, _ = _time_callable(lambda: patch.register(base, top, {}), iters)
    ctx = StageContext(ConfigV2())
    coarse_stats, _ = _time_callable(lambda: coarse.coarse_align(base, top, None, ctx), iters)
    return {
        "shape": [h, w],
        "patch_gray": gray_stats,
        "patch_thumbnail": thumb_stats,
        "patch_matches": matches_stats,
        "patch_matches_breakdown": diag,
        "patch_register": reg_stats,
        "coarse_align_direct": coarse_stats,
    }


def _micro_a5_and_io(iters: int) -> dict[str, Any]:
    sample = build_synthetic_benchmark_samples(include_large=False)[0]
    cfg_t = MaskCoverageMode.TEXT_ONLY
    cfg_p = MaskCoverageMode.PLAIN_BUBBLE
    compose_text, (m_text, _) = _time_callable(
        lambda: layout_mask.compose(
            sample.base_rgb, sample.top_rgb, sample.raw_objs, sample.top_objs,
            sample.prior, valid_bounds=sample.valid_bounds,
            mask_expand=MaskExpandLevel.STANDARD, mask_coverage=cfg_t,
        ),
        iters,
    )
    compose_plain, _ = _time_callable(
        lambda: layout_mask.compose(
            sample.base_rgb, sample.top_rgb, sample.raw_objs, sample.top_objs,
            sample.prior, valid_bounds=sample.valid_bounds,
            mask_expand=MaskExpandLevel.STANDARD, mask_coverage=cfg_p,
        ),
        iters,
    )
    blend_stats, _ = _time_callable(
        lambda: blend_soft_alpha(sample.base_rgb, sample.top_rgb, m_text), iters
    )
    buf = io.BytesIO()
    Image.fromarray(sample.base_rgb).save(buf, format="PNG")
    png_bytes = buf.getvalue()
    decode_stats, _ = _time_callable(lambda: np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB")), iters)
    ctx = StageContext(ConfigV2())
    inputs = {"base_rgb": sample.base_rgb, "top_rgb": sample.top_rgb}
    fp_stats, _ = _time_callable(
        lambda: _page_input_fingerprints(sample.raw_ref, sample.decision, sample.top_ref, inputs, ctx),
        iters,
    )
    return {
        "mask_compose_text_only": compose_text,
        "mask_compose_plain_bubble": compose_plain,
        "blend_soft_alpha": blend_stats,
        "png_decode_in_memory": decode_stats,
        "page_input_fingerprints": fp_stats,
    }


def run_micro_benchmarks(
    *,
    iters: int = 10,
    warp_iters: int | None = None,
    highres_shape: tuple[int, int] = (2880, 2030),
    patch_shape: tuple[int, int] = (640, 480),
) -> dict[str, Any]:
    """Run A1, A2, A5, and IO/fingerprint micro-benchmarks purely in memory."""
    actual_iters = max(1, iters)
    actual_warp_iters = max(1, actual_iters if warp_iters is None else warp_iters)
    return sanitize_report({
        "mode": "micro",
        "iters": actual_iters,
        "warp_iters": actual_warp_iters,
        "a1_sampling_highres": _micro_a1_sampling(highres_shape, actual_iters, warp_iters=actual_warp_iters),
        "a1_sampling_boundary": _micro_a1_sampling((256, 320), actual_iters, warp_iters=actual_warp_iters),
        "a2_patch_matching": _micro_a2_patch(patch_shape, actual_iters),
        "a5_and_io": _micro_a5_and_io(actual_iters),
        "peak_rss_bytes": _peak_rss_bytes(),
    })


def force_recompute_render(
    work: Workspace,
    pair: Pair,
    inputs: dict[str, np.ndarray] | None = None,
    *,
    use_render_inputs: bool = True,
    recompute_stage: str = "align.geometry",
    bypass_inner_cache: Callable[[Workspace], None] | None = None,
) -> PageOutcome:
    """Force full recompute from `recompute_stage` and reliably restore `runner.recompute`."""
    previous = work.runner.recompute
    work.runner.recompute = recompute_stage
    try:
        if bypass_inner_cache is not None:
            bypass_inner_cache(work)
        if use_render_inputs and inputs is not None:
            return work.render_inputs(pair, CancelToken(), inputs)
        return work.render(pair, CancelToken())
    finally:
        work.runner.recompute = previous


def run_paired_ab(
    pages: list[str],
    run_a: Callable[[str], dict[str, Any]],
    run_b: Callable[[str], dict[str, Any]],
    *,
    rounds: int = 3,
) -> dict[str, Any]:
    """Run alternating A/B and B/A paired trials on each page without dropping slow pages."""
    records: list[dict[str, Any]] = []
    buckets: dict[str, list[dict[str, Any]]] = {
        "completed": [], "failed": [], "cancelled": [], "cache_hit": [], "recompute": [],
    }
    for rnd in range(rounds):
        order = ("A", "B") if rnd % 2 == 0 else ("B", "A")
        for page_id in pages:
            row: dict[str, Any] = {"round": rnd, "page_id": page_id, "order": list(order)}
            for label in order:
                fn = run_a if label == "A" else run_b
                t0 = time.perf_counter()
                out = fn(page_id)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                status = str(out.get("status", "completed"))
                hit = bool(out.get("cache_hit", False))
                rec = {"page_id": page_id, "round": rnd, "variant": label, "elapsed_ms": round(elapsed_ms, 4), "status": status}
                row[label] = rec
                buckets.setdefault(status, []).append(rec)
                buckets["cache_hit" if hit else "recompute"].append(rec)
            records.append(row)
    a_ms = [r["A"]["elapsed_ms"] for r in records if r["A"]["status"] == "completed"]
    b_ms = [r["B"]["elapsed_ms"] for r in records if r["B"]["status"] == "completed"]
    a_stats, b_stats = compute_stats(a_ms), compute_stats(b_ms)
    ratio = None
    if a_stats["p50_ms"] and b_stats["p50_ms"] is not None:
        ratio = round(compute_speedup_ratio(a_stats["p50_ms"], b_stats["p50_ms"]), 6)
    return sanitize_report({
        "rounds": rounds, "pages": list(pages), "records": records,
        "summary_a": a_stats, "summary_b": b_stats, "speedup_ratio_p50": ratio,
        "buckets": {k: len(v) for k, v in buckets.items()},
    })


def _secondary_matrix_configs() -> dict[str, ConfigV2]:
    base = ConfigV2()
    return {
        "no_roma": replace(base, mask=replace(base.mask, roma_refine=False)),
        "xfeat_homography": replace(base, align=replace(base.align, algorithm_id=AlgorithmId.ALIGN_XFEAT_HOMOGRAPHY)),
        "manual_blank": replace(base, mask=replace(base.mask, manual_mode=True, model_id=AlgorithmId.MASK_BLANK_PROJECT)),
        "full_top": replace(base, mask=replace(base.mask, model_id=AlgorithmId.MASK_FULL_TOP)),
        "force_cpu": replace(base, resource=replace(base.resource, use_gpu_directml=False)),
        "no_cpu_fallback": replace(base, resource=replace(base.resource, allow_cpu_fallback=False)),
    }


class SubstageTimer:
    """Non-invasive monkeypatch context manager timing per-page substages with guaranteed restore."""

    def __init__(self, work: Any = None) -> None:
        self._work = work
        self._patches: list[tuple[Any, str, Any]] = []
        self._wrapped_detectors: set[int] = set()
        self._depth: dict[str, int] = {k: 0 for k in _SUBSTAGE_KEYS}
        self.totals_ms: dict[str, float] = {k: 0.0 for k in _SUBSTAGE_KEYS}

    def reset(self) -> None:
        for k in _SUBSTAGE_KEYS:
            self.totals_ms[k] = 0.0
            self._depth[k] = 0

    def _patch(self, target: Any, attr: str, wrapper: Any) -> None:
        orig = getattr(target, attr)
        self._patches.append((target, attr, orig))
        setattr(target, attr, wrapper)

    def _wrap_callable(self, key: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        timer = self

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            depth = timer._depth[key]
            timer._depth[key] = depth + 1
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                dt = (time.perf_counter() - t0) * 1000.0
                timer._depth[key] = depth
                if depth == 0:
                    timer.totals_ms[key] += dt

        return _wrapped

    def _wrap_generator(self, key: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        timer = self

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            gen = fn(*args, **kwargs)
            timer.totals_ms[key] += (time.perf_counter() - t0) * 1000.0
            while True:
                t1 = time.perf_counter()
                try:
                    item = next(gen)
                except StopIteration:
                    timer.totals_ms[key] += (time.perf_counter() - t1) * 1000.0
                    break
                except Exception:
                    timer.totals_ms[key] += (time.perf_counter() - t1) * 1000.0
                    raise
                timer.totals_ms[key] += (time.perf_counter() - t1) * 1000.0
                yield item

        return _wrapped

    def _wrap_detector_instance(self, detector: Any) -> None:
        if detector is None or not hasattr(detector, "detect"):
            return
        det_id = id(detector)
        if det_id in self._wrapped_detectors:
            return
        orig_detect = getattr(detector, "detect")
        self._wrapped_detectors.add(det_id)
        self._patch(detector, "detect", self._wrap_callable("detector", orig_detect))

    def __enter__(self) -> SubstageTimer:
        try:
            self._patch(_workflow_mod, "load_rgb", self._wrap_callable("decode", _workflow_mod.load_rgb))
            self._patch(_match_mod, "load_rgb", self._wrap_callable("decode", _match_mod.load_rgb))
            self._patch(
                _runner_mod,
                "_page_input_fingerprints",
                self._wrap_callable("fingerprint", _runner_mod._page_input_fingerprints),
            )
            self._patch(sampling, "direct_resize", self._wrap_callable("resize", sampling.direct_resize))
            self._patch(coarse, "direct_resize", self._wrap_callable("resize", coarse.direct_resize))
            self._patch(patch, "_matches", self._wrap_generator("patch_search", patch._matches))
            self._patch(geometry, "ransac", self._wrap_callable("ransac", geometry.ransac))
            self._patch(patch, "ransac", self._wrap_callable("ransac", patch.ransac))
            self._patch(sampling, "warp", self._wrap_callable("warp", sampling.warp))
            self._patch(coarse, "warp", self._wrap_callable("warp", coarse.warp))
            self._patch(patch, "warp", self._wrap_callable("warp", patch.warp))
            self._patch(coarse, "coarse_align", self._wrap_callable("coarse_align", coarse.coarse_align))
            self._patch(
                _align_engine_mod,
                "coarse_align",
                self._wrap_callable("coarse_align", _align_engine_mod.coarse_align),
            )
            self._patch(_align_engine_mod, "_ctd", self._wrap_callable("ctd", _align_engine_mod._ctd))
            self._patch(
                _mask_engine_mod,
                "predict_prob_map",
                self._wrap_callable("ctd", _mask_engine_mod.predict_prob_map),
            )
            orig_get_detector = LayoutInferenceService.get_detector
            timer = self

            def _wrapped_get_detector(svc: Any, *args: Any, **kwargs: Any) -> Any:
                det = orig_get_detector(svc, *args, **kwargs)
                timer._wrap_detector_instance(det)
                return det

            self._patch(LayoutInferenceService, "get_detector", _wrapped_get_detector)
            if self._work is not None and getattr(self._work, "layout", None) is not None:
                self._wrap_detector_instance(getattr(self._work.layout, "_detector", None))

            orig_align_top = _layout_service_mod._align_page_top

            def _wrapped_align_page_top(*args: Any, **kwargs: Any) -> Any:
                run_roma = bool(kwargs["run_roma"]) if "run_roma" in kwargs else (len(args) > 7 and bool(args[7]))
                if not run_roma:
                    return orig_align_top(*args, **kwargs)
                depth = timer._depth["roma"]
                timer._depth["roma"] = depth + 1
                t0 = time.perf_counter()
                try:
                    return orig_align_top(*args, **kwargs)
                finally:
                    dt = (time.perf_counter() - t0) * 1000.0
                    timer._depth["roma"] = depth
                    if depth == 0:
                        timer.totals_ms["roma"] += dt

            self._patch(_layout_service_mod, "_align_page_top", _wrapped_align_page_top)
            self._patch(layout_mask, "compose", self._wrap_callable("mask_compose", layout_mask.compose))
            for name in ("EnhancementStage", "SelectTop", "Sharpen", "SerialFilter", "CleanBounds"):
                cls = getattr(_mask_engine_mod, name, None)
                if cls is not None:
                    self._patch(cls, "run", self._wrap_callable("enhance", cls.run))
            self._patch(_blend_mod, "blend_soft_alpha", self._wrap_callable("blend", _blend_mod.blend_soft_alpha))
        except Exception:
            self._restore()
            raise
        return self

    def _restore(self) -> None:
        while self._patches:
            target, attr, orig = self._patches.pop()
            setattr(target, attr, orig)
        self._wrapped_detectors.clear()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._restore()

    def snapshot(self, total_ms: float) -> dict[str, float]:
        non_overlapping = sum(self.totals_ms[k] for k in _TOP_LEVEL_SUBSTAGES)
        out = {k: round(self.totals_ms[k], 4) for k in _SUBSTAGE_KEYS if k != "overhead"}
        out["overhead"] = round(max(0.0, total_ms - non_overlapping), 4)
        return out


def _run_hot_config(
    work: Workspace,
    samples: list[BenchmarkSample],
    mode: MaskCoverageMode,
    *,
    rounds: int,
    use_render_inputs: bool,
    allow_full_top: bool = False,
    gpu_sync_diag: bool = False,
) -> dict[str, Any]:
    if rounds < 1 or not samples or len({s.page_id for s in samples}) != len(samples):
        raise ValueError("Hot benchmark requires distinct pages and at least one round")
    work.runner.config = replace(work.runner.config, mask=replace(work.runner.config.mask, mask_coverage=mode))
    pairs = [Pair(s.raw_ref, s.top_ref, s.decision) for s in samples]
    inputs_list = [{"base_rgb": s.base_rgb, "top_rgb": s.top_rgb} for s in samples]
    force_recompute_render(work, pairs[0], inputs_list[0], use_render_inputs=True)

    per_page_ms: dict[str, list[float]] = {s.page_id: [] for s in samples}
    stage_totals: dict[str, list[float]] = {}
    coarse_by_page: dict[str, dict[str, Any]] = {}
    substage_runs: dict[str, dict[str, list[float]]] = {
        s.page_id: {k: [] for k in _SUBSTAGE_KEYS} for s in samples
    }
    substage_overall: dict[str, list[float]] = {k: [] for k in _SUBSTAGE_KEYS}
    digests: dict[str, Any] = {}
    validations: dict[str, Any] = {}
    trials = {s.page_id: [] for s in samples}
    all_ms: list[float] = []
    with SubstageTimer(work) as timer:
        for _ in range(rounds):
            for s, pair, inp in zip(samples, pairs, inputs_list, strict=True):
                use_inp = use_render_inputs or (pair.raw.path is None)
                timer.reset()
                with capture_render(work.runner) as evidence:
                    t0 = time.perf_counter()
                    out = force_recompute_render(work, pair, inp if use_inp else None, use_render_inputs=use_inp)
                    _maybe_gpu_sync(gpu_sync_diag)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                per_page_ms[s.page_id].append(dt_ms)
                all_ms.append(dt_ms)
                snap = timer.snapshot(dt_ms)
                for k, v in snap.items():
                    substage_runs[s.page_id][k].append(v)
                    substage_overall[k].append(v)
                stage_ids = _stage_ids_for_reports(out.reports, graph=getattr(work, "graph", None))
                for st_id, rep in zip(stage_ids, out.reports):
                    stage_totals.setdefault(st_id, []).append(float(rep.elapsed_ms))
                    if st_id == "align.geometry":
                        c_info = _extract_coarse_metrics(rep)
                        if c_info is not None:
                            coarse_by_page[s.page_id] = c_info
                bundle = captured_bundle(
                    out, evidence,
                    locked=pair.decision.locked if pair.decision else None,
                    stage_ids=stage_ids,
                )
                digests[s.page_id] = digest_render_result(bundle, graph=getattr(work, "graph", None))
                validation = validate_effective_render(
                    bundle, expected_mode=mode, expect_all_miss=True,
                    allow_full_top=allow_full_top, require_non_empty=s.page_id in ("target_005", "target_006"),
                )
                validation["reasons"].extend(missing_evidence(digests[s.page_id]))
                validation["passed"] = not validation["reasons"]
                trials[s.page_id].append(dict(digest=digests[s.page_id], validation=validation, elapsed_ms=dt_ms))
                if s.page_id not in validations or validations[s.page_id]["passed"]:
                    validations[s.page_id] = validation
    slowest = max(per_page_ms.items(), key=lambda kv: max(kv[1])) if per_page_ms else ("", [0.0])
    stages_out: dict[str, Any] = {st: compute_stats(vals) for st, vals in stage_totals.items() if vals}
    if "align.geometry" in stages_out and coarse_by_page:
        stages_out["align.geometry"]["coarse_by_page"] = coarse_by_page
    return {
        "mode": mode.name,
        "entry": "render_inputs" if use_render_inputs else "render",
        "overall": compute_stats(all_ms),
        "slowest_page": {"page_id": slowest[0], "max_ms": round(max(slowest[1]), 4)},
        "per_page": {pid: compute_stats(vals) for pid, vals in per_page_ms.items()},
        "stages": stages_out,
        "substage_breakdown": {
            "overall": {k: compute_stats(vals) for k, vals in substage_overall.items()},
            "per_page": {
                pid: {k: compute_stats(vals) for k, vals in page_map.items()}
                for pid, page_map in substage_runs.items()
            },
        },
        "trials": trials,
        "validations": validations,
        "digests": digests,
    }


def run_hot_benchmark(
    samples: list[BenchmarkSample],
    *,
    models_dir: Path | None = None,
    rounds: int = 3,
    include_matrix: bool = False,
    gpu_sync_diag: bool = False,
) -> dict[str, Any]:
    """Run hot recompute benchmark across TextOnly and PlainBubble plus optional config matrix."""
    cfg = ConfigV2()
    work = Workspace(cfg, models=models_dir)
    try:
        primary: dict[str, Any] = {}
        for mode in (MaskCoverageMode.TEXT_ONLY, MaskCoverageMode.PLAIN_BUBBLE):
            primary[f"{mode.name}_render_inputs"] = _run_hot_config(
                work, samples, mode, rounds=rounds, use_render_inputs=True, gpu_sync_diag=gpu_sync_diag
            )
            if all(s.raw_ref and s.raw_ref.path is not None for s in samples):
                primary[f"{mode.name}_render"] = _run_hot_config(
                    work, samples, mode, rounds=rounds, use_render_inputs=False, gpu_sync_diag=gpu_sync_diag
                )
        model_loads = {
            "detector_load_count": getattr(work.layout, "detector_load_count", 0),
            "roma_load_count": getattr(work.layout, "roma_load_count", 0),
        }
        cache_stats = work.runner.cache.stats()
    finally:
        work.close()

    matrix: dict[str, Any] = {}
    if include_matrix:
        for name, m_cfg in _secondary_matrix_configs().items():
            m_work = Workspace(m_cfg, models=models_dir)
            try:
                matrix[name] = _run_hot_config(
                    m_work, samples[:1], MaskCoverageMode.TEXT_ONLY,
                    rounds=1, use_render_inputs=True,
                    allow_full_top=(name in ("full_top", "manual_blank")),
                    gpu_sync_diag=gpu_sync_diag,
                )
            finally:
                m_work.close()

    return sanitize_report({
        "mode": "hot",
        "primary": primary,
        "matrix": matrix,
        "model_loads": model_loads,
        "cache_stats": cache_stats,
        "peak_rss_bytes": _peak_rss_bytes(),
        "vram": _gpu_vram_stats(),
    })


def run_cold_benchmark(
    *,
    runs: int = 3,
    models_dir: Path | None = None,
    synthetic_only: bool = True,
    project_root: Path | None = None,
    raw_dir: Path | None = None,
    top_dir: Path | None = None,
    page_id: str = "target_005",
) -> dict[str, Any]:
    """Run cold-start timings in isolated fresh Python subprocesses."""
    trials: list[dict[str, Any]] = []
    env = dict(os.environ, MANGA_BENCH_SRC=str(_SRC_DIR))
    for idx in range(max(1, runs)):
        cmd = [sys.executable, "-m", "tools.reference.perf_algorithm", "--mode", "_cold_worker"]
        if models_dir is not None:
            cmd.extend(["--models-dir", str(models_dir)])
        if project_root is not None:
            cmd.extend(["--project-root", str(project_root)])
        if raw_dir is not None:
            cmd.extend(["--raw-dir", str(raw_dir)])
        if top_dir is not None:
            cmd.extend(["--top-dir", str(top_dir)])
        if page_id:
            cmd.extend(["--pages", page_id])
        if synthetic_only:
            cmd.append("--synthetic-only")
        spawn_pc = time.perf_counter()
        cmd.extend(["--spawn-pc", f"{spawn_pc:.9f}"])
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True, timeout=300)
        wall_ms = (time.perf_counter() - spawn_pc) * 1000.0
        if proc.returncode != 0:
            trials.append({"run": idx, "passed": False, "wall_ms": round(wall_ms, 4)})
            continue
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        payload.update(run=idx, passed=True, wall_ms=round(wall_ms, 4))
        trials.append(payload)
    ok_trials = [t for t in trials if t.get("passed")]
    return sanitize_report({
        "mode": "cold",
        "runs": runs,
        "page_id": page_id,
        "synthetic_only": synthetic_only,
        "trials": trials,
        "process_startup_stats": compute_stats([t["process_startup_ms"] for t in ok_trials if "process_startup_ms" in t]),
        "model_init_stats": compute_stats([t["model_init_ms"] for t in ok_trials if "model_init_ms" in t]),
        "first_render_stats": compute_stats([t["first_render_ms"] for t in ok_trials if "first_render_ms" in t]),
        "total_cold_stats": compute_stats([t["total_cold_ms"] for t in ok_trials if "total_cold_ms" in t]),
        "wall_stats": compute_stats([t["wall_ms"] for t in ok_trials]),
    })


def _select_cold_sample(
    *,
    project_root: Path | None,
    raw_dir: Path | None,
    top_dir: Path | None,
    page_id: str,
    synthetic_only: bool,
) -> BenchmarkSample:
    root = project_root or PROJECT_ROOT
    r_dir = raw_dir or (root / "测试图集" / "底图")
    t_dir = top_dir or (root / "测试图集" / "顶图")
    if not synthetic_only and r_dir.is_dir() and t_dir.is_dir():
        suite = load_sample_suite(raw_dir=r_dir, top_dir=t_dir, include_real=True, include_synthetic=False)
        if suite.samples:
            for item in suite.samples:
                if item.page_id == page_id:
                    return item
            return suite.samples[0]
    synths = build_synthetic_benchmark_samples(include_large=False)
    for item in synths:
        if item.page_id == page_id:
            return item
    return synths[0]


def _run_cold_worker(
    models_dir: Path | None,
    *,
    project_root: Path | None = None,
    raw_dir: Path | None = None,
    top_dir: Path | None = None,
    page_id: str = "target_005",
    synthetic_only: bool = True,
    spawn_pc: float | None = None,
    entry_pc: float | None = None,
) -> dict[str, Any]:
    t_entry = entry_pc if entry_pc is not None else time.perf_counter()
    process_startup_ms = max(0.0, (t_entry - spawn_pc) * 1000.0) if spawn_pc is not None else 0.0

    t_sample_start = time.perf_counter()
    sample = _select_cold_sample(
        project_root=project_root, raw_dir=raw_dir, top_dir=top_dir, page_id=page_id, synthetic_only=synthetic_only
    )
    t_init_start = time.perf_counter()
    cfg = ConfigV2()
    work = Workspace(cfg, models=models_dir)
    manager = work.sessions()
    work.layout = LayoutInferenceService(work.models, **work.options)
    work.graph = build_page_graph(manager, work.layout)
    if cfg.mask.model_id != AlgorithmId.MASK_FULL_TOP and not cfg.mask.manual_mode:
        manager.get_session("ctd.onnx")
    if cfg.mask.koharu_layout:
        try:
            work.layout.get_detector()
            if cfg.mask.roma_refine:
                work.layout.get_roma()
        except (EngineError, RuntimeError, FileNotFoundError):
            if not cfg.resource.allow_cpu_fallback:
                raise
    t_init_end = time.perf_counter()

    pair = Pair(sample.raw_ref, sample.top_ref, sample.decision)
    inputs = {"base_rgb": sample.base_rgb, "top_rgb": sample.top_rgb}
    out = work.render_inputs(pair, CancelToken(), inputs)
    t_done = time.perf_counter()

    model_init_ms = (t_init_end - t_init_start) * 1000.0
    first_render_ms = (t_done - t_init_end) * 1000.0
    total_cold_ms = process_startup_ms + model_init_ms + first_render_ms
    loads = {
        "detector_load_count": getattr(work.layout, "detector_load_count", 0),
        "roma_load_count": getattr(work.layout, "roma_load_count", 0),
    }
    vram = _gpu_vram_stats()
    work.close()
    return sanitize_report({
        "page_id": sample.page_id,
        "source_kind": sample.source_kind,
        "process_startup_ms": round(process_startup_ms, 4),
        "sample_load_ms": round((t_init_start - t_sample_start) * 1000.0, 4),
        "model_init_ms": round(model_init_ms, 4),
        "init_ms": round(model_init_ms, 4),
        "first_render_ms": round(first_render_ms, 4),
        "total_cold_ms": round(total_cold_ms, 4),
        "status": out.status.value,
        "model_loads": loads,
        "peak_rss_bytes": _peak_rss_bytes(),
        "vram": vram,
    })


def run_sequence_benchmark(
    samples: list[BenchmarkSample],
    *,
    models_dir: Path | None = None,
    budgets_mib: tuple[int, ...] = (256, 512, 1024),
) -> dict[str, Any]:
    """Run Section-7 cache hit, mode-switch, sharpen, LRU budget, and invalidation sequences."""
    cfg = ConfigV2()
    work = Workspace(cfg, models=models_dir)
    s0 = samples[0]
    p0 = Pair(s0.raw_ref, s0.top_ref, s0.decision)
    inp0 = {"base_rgb": s0.base_rgb, "top_rgb": s0.top_rgb}
    try:
        out1 = work.render_inputs(p0, CancelToken(), inp0)
        t0 = time.perf_counter()
        out2 = work.render_inputs(p0, CancelToken(), inp0)
        repeat_ms = (time.perf_counter() - t0) * 1000.0
        repeat_cmp = compare_render_results(out1, out2, page_id=s0.page_id)
        all_hit = _repeat_hits(work.graph, out2.reports)

        mode_hits: list[dict[str, Any]] = []
        for mode in (MaskCoverageMode.TEXT_ONLY, MaskCoverageMode.PLAIN_BUBBLE, MaskCoverageMode.TEXT_ONLY):
            work.runner.config = replace(work.runner.config, mask=replace(work.runner.config.mask, mask_coverage=mode))
            tm = time.perf_counter()
            om = work.render_inputs(p0, CancelToken(), inp0)
            mode_hits.append({
                "mode": mode.name, "elapsed_ms": round((time.perf_counter() - tm) * 1000.0, 4),
                "hits": [r.cache_hit for r in om.reports],
            })

        work.runner.config = replace(
            work.runner.config, align=replace(work.runner.config.align, top_sharpen=TopSharpenLevel.MEDIUM)
        )
        out_sharp = work.render_inputs(p0, CancelToken(), inp0)
        sharpen_hits = [r.cache_hit for r in out_sharp.reports]

        out_forced = force_recompute_render(work, p0, inp0, recompute_stage="mask.coverage")
        forced_hits = [r.cache_hit for r in out_forced.reports]

        mut_top = s0.top_rgb.copy()
        mut_top[0, 0, 0] ^= 1
        out_mut = work.render_inputs(p0, CancelToken(), {"base_rgb": s0.base_rgb, "top_rgb": mut_top})
        invalidation_all_miss = all(not r.cache_hit for r in out_mut.reports)

        budget_results: dict[str, Any] = {}
        seq_samples = samples[:3] + [samples[0]]
        for mib in budgets_mib:
            work.runner.cache = BoundedMemoryCache(max_entries=64, max_bytes=mib * 1024 * 1024)
            step_hits = []
            for s in seq_samples:
                sp = Pair(s.raw_ref, s.top_ref, s.decision)
                so = work.render_inputs(sp, CancelToken(), {"base_rgb": s.base_rgb, "top_rgb": s.top_rgb})
                step_hits.append({"page_id": s.page_id, "hits": [r.cache_hit for r in so.reports]})
            budget_results[f"{mib}MiB"] = {"steps": step_hits, "stats": work.runner.cache.stats()}
    finally:
        work.close()

    return sanitize_report({
        "mode": "sequence",
        "repeat_preview": {"all_hit": all_hit, "elapsed_ms": round(repeat_ms, 4), "pixel_match": repeat_cmp["passed"]},
        "mode_switch_cycle": mode_hits,
        "sharpen_only_hits": sharpen_hits,
        "forced_recompute_hits": forced_hits,
        "pixel_mutation_invalidation_all_miss": invalidation_all_miss,
        "lru_budgets": budget_results,
    })


def run_self_drift_check(*, repeats: int = 3) -> dict[str, Any]:
    """Verify 0-px determinism across repeated runs of deterministic geometry and mask kernels."""
    sample = build_synthetic_benchmark_samples(include_large=False)[0]
    inv = np.linalg.inv(np.array([[1.0, 0.0, 1.5], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]], dtype=np.float64))
    ref_bundle: dict[str, Any] | None = None
    comparisons: list[dict[str, Any]] = []
    for run_idx in range(max(2, repeats)):
        warped = sampling.warp(sample.top_rgb, sample.base_rgb.shape[:2], lambda xy: geometry.project(inv, xy))
        cov, txt = layout_mask.compose(
            sample.base_rgb, warped, sample.raw_objs, sample.top_objs,
            sample.prior, valid_bounds=sample.valid_bounds,
            mask_expand=MaskExpandLevel.STANDARD, mask_coverage=MaskCoverageMode.TEXT_ONLY,
        )
        flat = blend_soft_alpha(sample.base_rgb, warped, cov)
        bundle = {
            "aligned_top": warped, "valid_mask": sample.valid_bounds, "warped_prior": sample.prior,
            "coverage_mask": cov, "text_mask": txt, "oob_mask": np.where(sample.valid_bounds, 0, cov).astype(np.uint8),
            "flattened": flat, "pair_status": "completed", "locked": True,
            "actual_algorithm": "align.direct_resize", "coarse_route": "align.direct_resize",
            "valid_stats": {"valid_px": int(np.count_nonzero(sample.valid_bounds))},
            "inliers": [0, 1, 2, 3], "needs_review": False, "warning_codes": [], "error_kind": None,
        }
        if ref_bundle is None:
            ref_bundle = bundle
        else:
            cmp_res = compare_render_results(ref_bundle, bundle, page_id=sample.page_id)
            comparisons.append({"run": run_idx, "passed": cmp_res["passed"], "first_failure": cmp_res["first_failure"]})
    return sanitize_report({
        "mode": "self-drift",
        "repeats": repeats,
        "deterministic_kernels_passed": all(c["passed"] for c in comparisons),
        "comparisons": comparisons,
    })


def _valid_trial(digest, validation):
    arrays = digest.get("arrays", {})
    stages = digest.get("stages", [])
    return (validation.get("passed") is True
            and digest.get("pair_status") in ("completed", "needs_review")
            and digest.get("error_kind") is None
            and all(name in arrays for name, _, _ in _ARRAY_SPECS)
            and not missing_evidence(digest)
            and _valid_plan_digest(digest)
            and all(s.get("cache_hit") is False for s in stages))


def _compare_page(b_sec, c_sec, pid):
    ref, cur = (sec["digests"][pid] for sec in (b_sec, c_sec))
    check = compare_digests(ref, cur, page_id=pid)
    for side, sec, digest in (("baseline", b_sec, ref), ("candidate", c_sec, cur)):
        validation = sec.get("validations", {}).get(pid, {})
        if not _valid_trial(digest, validation):
            check["mismatches"].append({"field": "invalid_render", "side": side})
        trials = sec.get("trials", {}).get(pid, [])
        count = sec["per_page"][pid].get("n", 1)
        if count < 1 or (count > 1 or "trials" in sec) and len(trials) != count:
            check["mismatches"].append({"field": "missing_trials", "side": side})
        for index, trial in enumerate(trials, 1):
            recorded = trial.get("digest", {})
            match = compare_digests(ref, recorded, page_id=pid)
            if not _valid_trial(recorded, trial.get("validation", {})) or not match["passed"]:
                check["mismatches"].append({"field": "trial", "side": side, "round": index,
                                            "differences": match["mismatches"]})
    if b_sec["per_page"][pid].get("n") != c_sec["per_page"][pid].get("n"):
        check["mismatches"].append({"field": "trial_count"})
    check["passed"] = not check["mismatches"]
    return check


def _compare_section(b_sec, c_sec):
    if not b_sec or not c_sec:
        return {"passed": False, "reason": "missing_section"}
    pages = set(b_sec.get("digests", {}))
    for sec in (b_sec, c_sec):
        if not pages or any(set(sec.get(k, {})) != pages for k in ("digests", "per_page", "validations")):
            return {"passed": False, "reason": "missing_or_unexpected_pages"}
        if "trials" in sec and set(sec["trials"]) != pages:
            return {"passed": False, "reason": "missing_or_unexpected_trials"}
        if not all(k in sec.get("overall", {}) for k in ("p50_ms", "p95_ms")):
            return {"passed": False, "reason": "missing_stats"}
    checks = {pid: _compare_page(b_sec, c_sec, pid) for pid in sorted(pages)}
    b, c = b_sec["overall"], c_sec["overall"]
    return {
        "passed": all(d["passed"] for d in checks.values()),
        "p50_speedup_ratio": round(compute_speedup_ratio(b["p50_ms"], c["p50_ms"]), 6) if b["p50_ms"] else None,
        "p95_delta_ms": round(c["p95_ms"] - b["p95_ms"], 4),
        "per_page_p50_delta_ms": {
            pid: round(c_sec["per_page"][pid]["p50_ms"] - b_sec["per_page"][pid]["p50_ms"], 4)
            for pid in sorted(pages)
        },
        "digests": checks,
    }


def compare_reports(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Compare every measured trial, including secondary configurations."""
    sections = {}
    for group in ("primary", "matrix"):
        base, cand = baseline.get(group, {}), candidate.get(group, {})
        for key in sorted(base.keys() | cand.keys()):
            label = key if group == "primary" else "matrix." + key
            sections[label] = _compare_section(base.get(key), cand.get(key))
    passed = bool(baseline.get("primary")) and all(s["passed"] for s in sections.values())
    return sanitize_report({
        "mode": "compare", "passed": passed, "sections": sections,
        "resources": {
            "baseline_rss": baseline.get("peak_rss_bytes"),
            "candidate_rss": candidate.get("peak_rss_bytes"),
            "baseline_vram": baseline.get("vram"),
            "candidate_vram": candidate.get("vram"),
        },
    })


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    cli = argparse.ArgumentParser(description="Manga Remake A0 performance benchmark and comparator.")
    cli.add_argument("--mode", choices=("micro", "cold", "hot", "sequence", "self-drift", "compare", "_cold_worker"), required=True)
    cli.add_argument("--iters", type=int, default=10)
    cli.add_argument("--warp-iters", type=int, default=None)
    cli.add_argument("--runs", type=int, default=3)
    cli.add_argument("--rounds", type=int, default=3)
    cli.add_argument("--pages", type=str, default="")
    cli.add_argument("--split", type=str, default="")
    cli.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    cli.add_argument("--raw-dir", type=Path, default=None)
    cli.add_argument("--top-dir", type=Path, default=None)
    cli.add_argument("--models-dir", type=Path, default=None)
    cli.add_argument("--synthetic-only", action="store_true")
    cli.add_argument("--real-only", action="store_true")
    cli.add_argument("--matrix", action="store_true")
    cli.add_argument("--budgets", type=str, default="256,512,1024")
    cli.add_argument("--gpu-sync-diag", action="store_true")
    cli.add_argument("--baseline", type=Path, default=None)
    cli.add_argument("--candidate", type=Path, default=None)
    cli.add_argument("--out", type=Path, default=None)
    cli.add_argument("--spawn-pc", type=float, default=None)
    return cli.parse_args(argv)


def _write_report(report: dict[str, Any], out_path: Path | None) -> Path:
    sanitized = sanitize_report(report)
    if out_path is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = PROJECT_ROOT / ".local" / "runs" / "perf_algorithm" / run_id / "report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sanitized, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_path


def _relative_report_path(out_path: Path) -> str:
    try:
        return out_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return out_path.name


def _emit_stdout_summary(mode: str, passed: bool, out_path: Path, summary: dict[str, Any]) -> None:
    payload = sanitize_report({
        "mode": mode,
        "passed": bool(passed),
        "report_path": _relative_report_path(out_path),
        "summary": summary,
    })
    print(json.dumps(payload, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    entry_pc = time.perf_counter()
    args = _parse_args(argv)
    if args.mode == "_cold_worker":
        page_id = args.pages.split(",")[0].strip() if args.pages.strip() else "target_005"
        models_dir = args.models_dir or (args.project_root / "models")
        print(
            json.dumps(
                _run_cold_worker(
                    models_dir,
                    project_root=args.project_root,
                    raw_dir=args.raw_dir,
                    top_dir=args.top_dir,
                    page_id=page_id,
                    synthetic_only=args.synthetic_only,
                    spawn_pc=args.spawn_pc,
                    entry_pc=entry_pc,
                ),
                ensure_ascii=False,
            )
        )
        return 0
    if args.mode == "compare":
        if not args.baseline or not args.candidate:
            raise ValueError("--baseline and --candidate are required for compare mode")
        base_doc = json.loads(args.baseline.read_text(encoding="utf-8"))
        cand_doc = json.loads(args.candidate.read_text(encoding="utf-8"))
        report = compare_reports(base_doc, cand_doc)
        written = _write_report(report, args.out)
        _emit_stdout_summary(
            "compare",
            bool(report["passed"]),
            written,
            {"sections": {k: {"passed": v.get("passed"), "p50_speedup_ratio": v.get("p50_speedup_ratio")} for k, v in report.get("sections", {}).items()}},
        )
        return 0 if report["passed"] else 1
    if args.mode == "micro":
        body = run_micro_benchmarks(iters=args.iters, warp_iters=args.warp_iters)
        payload = {"metadata": collect_metadata(), **body}
        written = _write_report(payload, args.out)
        _emit_stdout_summary(
            "micro",
            True,
            written,
            {
                "iters": body["iters"],
                "warp_iters": body["warp_iters"],
                "highres_warp_none_p50_ms": body["a1_sampling_highres"]["sampling_warp_fill_none"]["p50_ms"],
                "patch_register_p50_ms": body["a2_patch_matching"]["patch_register"]["p50_ms"],
            },
        )
        return 0
    if args.mode == "self-drift":
        body = run_self_drift_check(repeats=args.runs)
        payload = {"metadata": collect_metadata(), **body}
        written = _write_report(payload, args.out)
        passed = bool(body["deterministic_kernels_passed"])
        _emit_stdout_summary("self-drift", passed, written, {"repeats": body["repeats"]})
        return 0 if passed else 1
    if args.mode == "cold":
        page_id = args.pages.split(",")[0].strip() if args.pages.strip() else "target_005"
        models_dir = args.models_dir or (args.project_root / "models")
        body = run_cold_benchmark(
            runs=args.runs,
            models_dir=models_dir,
            synthetic_only=args.synthetic_only,
            project_root=args.project_root,
            raw_dir=args.raw_dir,
            top_dir=args.top_dir,
            page_id=page_id,
        )
        payload = {"metadata": collect_metadata(), **body}
        written = _write_report(payload, args.out)
        passed = all(bool(t.get("passed")) for t in body.get("trials", []))
        _emit_stdout_summary(
            "cold",
            passed,
            written,
            {
                "page_id": body["page_id"],
                "process_startup_p50_ms": body["process_startup_stats"]["p50_ms"],
                "model_init_p50_ms": body["model_init_stats"]["p50_ms"],
                "first_render_p50_ms": body["first_render_stats"]["p50_ms"],
                "total_cold_p50_ms": body["total_cold_stats"]["p50_ms"],
            },
        )
        return 0 if passed else 1

    raw_dir = args.raw_dir or (args.project_root / "测试图集" / "底图")
    top_dir = args.top_dir or (args.project_root / "测试图集" / "顶图")
    models_dir = args.models_dir or (args.project_root / "models")
    suite = load_sample_suite(
        raw_dir=raw_dir,
        top_dir=top_dir,
        include_real=not args.synthetic_only,
        include_synthetic=not args.real_only,
    )
    selected = filter_samples(suite.samples, splits=args.split, pages=args.pages, real_only=args.real_only)
    if args.mode == "hot":
        body = run_hot_benchmark(selected, models_dir=models_dir, rounds=args.rounds, include_matrix=args.matrix, gpu_sync_diag=args.gpu_sync_diag)
        passed = all(
            v.get("passed", False)
            for sec in (*body["primary"].values(), *body["matrix"].values())
            for v in sec.get("validations", {}).values()
        )
        summary = {
            "sample_count": len(selected),
            "primary_p50_ms": {k: sec["overall"]["p50_ms"] for k, sec in body.get("primary", {}).items()},
        }
    else:
        budgets = tuple(int(x.strip()) for x in args.budgets.split(",") if x.strip())
        body = run_sequence_benchmark(selected, models_dir=models_dir, budgets_mib=budgets)
        passed = bool(body["repeat_preview"]["all_hit"] and body["repeat_preview"]["pixel_match"]
                      and body["pixel_mutation_invalidation_all_miss"])
        summary = {
            "sample_count": len(selected),
            "repeat_all_hit": body["repeat_preview"]["all_hit"],
            "pixel_mutation_invalidation_all_miss": body["pixel_mutation_invalidation_all_miss"],
        }
    payload = {"metadata": collect_metadata(selected), "suite_summary": suite.summary, "unverified": suite.unverified, **body}
    written = _write_report(payload, args.out)
    _emit_stdout_summary(args.mode, passed, written, summary)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
