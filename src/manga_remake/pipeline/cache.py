"""Stage-isolated parameter fingerprints, cache keys, and bounded LRU cache."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
from typing import Any, Protocol

from ..domain.config import ConfigV2
from ..domain.types import AlignResult, MaskResult, PageLayers


def _stable_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def match_params_fingerprint(config: ConfigV2) -> str:
    """Hash only matching parameters; immune to align, mask, and export changes."""
    m = config.matching
    return _stable_hash(
        {
            "matcher_id": m.matcher_id,
            "similar_threshold": m.similar_threshold,
            "use_hungarian_matching": m.use_hungarian_matching,
            "recursive": m.recursive,
            "raw_recursive": m.raw_recursive,
            "top_recursive": m.top_recursive,
        }
    )


def align_params_fingerprint(config: ConfigV2) -> str:
    """Hash only alignment parameters; immune to mask_coverage and export changes."""
    a = config.align
    return _stable_hash(
        {
            "algorithm_id": a.algorithm_id,
            "mask_mode": config.mask.model_id,
            "manual": config.mask.manual_mode,
            "roma": config.mask.roma_refine,
            "koharu": config.mask.koharu_layout,
            "ctd": (config.mask.tiled_inference, config.mask.tile_size, config.mask.tile_overlap),
            "align_review_mae_threshold": a.align_review_mae_threshold,
            "roma_warp_mode": int(a.roma_warp_mode),
            "roma_nonrigid_strength": int(a.roma_nonrigid_strength),
            "align_resample_filter": int(a.align_resample_filter),
            "top_tone_match": int(a.top_tone_match),
            "fallback": config.resource.allow_cpu_fallback,
        }
    )


def mask_params_fingerprint(config: ConfigV2) -> str:
    """Hash only mask parameters; immune to export format/quality changes."""
    mk = config.mask
    return _stable_hash(
        {
            "model_id": mk.model_id,
            "tiled_inference": mk.tiled_inference,
            "tile_size": mk.tile_size,
            "tile_overlap": mk.tile_overlap,
            "roma_refine": mk.roma_refine,
            "koharu_layout": mk.koharu_layout,
            "manual_mode": mk.manual_mode,
            "mask_expand": int(mk.mask_expand),
            "mask_coverage": int(mk.mask_coverage),
        }
    )


def export_params_fingerprint(config: ConfigV2) -> str:
    """Hash blend and export parameters."""
    o = config.output
    return _stable_hash(
        {
            "blend_id": o.blend_id,
            "exporter_id": o.exporter_id,
            "output_format": o.output_format.value,
            "jpeg_quality": o.jpeg_quality,
            "png_compress_level": o.png_compress_level,
            "conflict_policy": o.conflict_policy.value,
            "rename_copy": o.rename_copy,
            "overwrite_existing_remake": o.overwrite_existing_remake,
        }
    )


@dataclass(frozen=True)
class StageCacheKey:
    """Content-addressed stage key that intentionally excludes `job_id`."""

    stage_id: str
    stage_version: str
    input_fingerprints: tuple[str, ...]
    crop_region: str
    coord_space: str
    model_digest: str
    params_hash: str
    upstream_keys: tuple[str, ...] = ()
    device_key: str = "cpu"

    def digest(self) -> str:
        return _stable_hash(
            {
                "stage_id": self.stage_id,
                "stage_version": self.stage_version,
                "input_fingerprints": list(self.input_fingerprints),
                "crop_region": self.crop_region,
                "coord_space": self.coord_space,
                "model_digest": self.model_digest,
                "params_hash": self.params_hash,
                "upstream_keys": list(self.upstream_keys),
                "device_key": self.device_key,
            }
        )


def _estimate_bytes(value: Any) -> int:
    if isinstance(value, AlignResult):
        return _estimate_bytes((value.aligned_top, value.valid_mask, value.warped_prior))
    if isinstance(value, MaskResult):
        return _estimate_bytes((value.coverage_mask, value.text_mask, value.oob_mask))
    if isinstance(value, PageLayers):
        return _estimate_bytes((value.base, value.top, value.mask, value.review_text, value.flattened))
    nbytes = getattr(value, "nbytes", None)
    if isinstance(nbytes, int):
        return nbytes
    if isinstance(value, (bytes, bytearray)):
        return len(value)
    if isinstance(value, dict):
        return sum(_estimate_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_estimate_bytes(v) for v in value)
    return 128


class CacheBackend(Protocol):
    def get(self, key: StageCacheKey) -> Any | None: ...
    def put(self, key: StageCacheKey, value: Any, size_bytes: int | None = None) -> None: ...
    def stats(self) -> dict[str, int]: ...


class NoopCache:
    """Cache backend that never stores or returns entries."""

    def __init__(self) -> None:
        self.misses = 0

    def get(self, key: StageCacheKey) -> Any | None:
        self.misses += 1
        return None

    def put(self, key: StageCacheKey, value: Any, size_bytes: int | None = None) -> None:
        return None

    def stats(self) -> dict[str, int]:
        return {"entries": 0, "bytes": 0, "hits": 0, "misses": self.misses, "evictions": 0}


class BoundedMemoryCache:
    """LRU in-memory cache bounded by both entry count and estimated byte size."""

    def __init__(self, max_entries: int = 32, max_bytes: int = 128 * 1024 * 1024) -> None:
        self.max_entries = max(1, max_entries)
        self.max_bytes = max(1, max_bytes)
        self._items: OrderedDict[str, tuple[Any, int]] = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key: StageCacheKey) -> Any | None:
        digest = key.digest()
        entry = self._items.get(digest)
        if entry is None:
            self.misses += 1
            return None
        self._items.move_to_end(digest)
        self.hits += 1
        return entry[0]

    def put(self, key: StageCacheKey, value: Any, size_bytes: int | None = None) -> None:
        size = _estimate_bytes(value) if size_bytes is None else max(0, size_bytes)
        if size > self.max_bytes:
            return
        digest = key.digest()
        old = self._items.pop(digest, None)
        if old is not None:
            self._bytes -= old[1]
        while self._items and (len(self._items) >= self.max_entries or self._bytes + size > self.max_bytes):
            _, (_, evicted_size) = self._items.popitem(last=False)
            self._bytes -= evicted_size
            self.evictions += 1
        self._items[digest] = (value, size)
        self._bytes += size

    def stats(self) -> dict[str, int]:
        return {
            "entries": len(self._items),
            "bytes": self._bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }
