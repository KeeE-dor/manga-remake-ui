"""Stage-isolated parameter fingerprints, cache keys, and bounded LRU cache."""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, fields, is_dataclass
import hashlib
import json
from typing import Any, Protocol

import numpy as np

from ..domain.config import ConfigV2
from ..domain.types import StageReport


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
            "local_alignment": a.local_alignment,
            "small_text_enhancement": config.mask.small_text_enhancement,
            "mask_mode": config.mask.model_id,
            "manual": config.mask.manual_mode,
            "roma": config.mask.roma_refine,
            "koharu": config.mask.koharu_layout,
            "koharu_cpu": config.resource.effective_koharu_percent,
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
            "small_text_enhancement": mk.small_text_enhancement,
            "tiled_inference": mk.tiled_inference,
            "tile_size": mk.tile_size,
            "tile_overlap": mk.tile_overlap,
            "roma_refine": mk.roma_refine,
            "koharu_layout": mk.koharu_layout,
            "koharu_cpu": config.resource.effective_koharu_percent,
            "manual_mode": mk.manual_mode,
            "mask_expand": int(mk.mask_expand),
            "mask_expand_px": mk.mask_expand_px,
            "mask_coverage": int(mk.mask_coverage),
            "apex_zoom_recheck": mk.apex_zoom_recheck,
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


@dataclass
class _Footprint:
    stage: str
    logical: int
    buffers: dict[int, int]
    extra: int

    @property
    def size(self):
        return self.extra + sum(self.buffers.values())


def _owner(value):
    # A tiny ROI can retain a full canvas. frombuffer also wraps bytes in memoryview.
    while True:
        if isinstance(value, memoryview):
            value = value.obj
        elif getattr(value, "base", None) is not None:
            value = value.base
        else:
            return value


def _buffers(value):
    if isinstance(value, (np.ndarray, bytes, bytearray, memoryview)):
        yield value
    elif isinstance(value, dict):
        yield from _buffers(tuple(value.values()))
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _buffers(child)
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            yield from _buffers(getattr(value, field.name))


def _measure(stage, value, size_bytes):
    buffers = {}
    logical = 0
    for view in _buffers(value):
        owner = _owner(view)
        logical += memoryview(view).nbytes
        buffers[id(owner)] = memoryview(owner).nbytes
    # Explicit estimates are a lower bound, never a way to hide a large backing array.
    minimum = (0 if buffers else 128) if size_bytes is None else size_bytes
    return _Footprint(stage, logical, buffers, max(0, minimum - sum(buffers.values())))



def _estimate_bytes(value: Any) -> int:
    """Estimate the unique backing storage of a single value."""
    return _measure("", value, None).size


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


# Preserve expensive registration and both detections before coverage or cheap copies.
_PRIORITY = {"align.geometry": 3, "mask.detect_top": 3, "mask.coverage": 1,
             "ctd.base": 2, "ctd.top": 2, "layout.base": 2}


class BoundedMemoryCache:
    """Tiered LRU. The byte limit covers retained buffers, not Python or process RSS."""

    def __init__(self, max_entries: int = 32, max_bytes: int = 256 * 1024 * 1024) -> None:
        self.max_entries = max(1, max_entries)
        self.max_bytes = max(1, max_bytes)
        self._items: OrderedDict[str, tuple[Any, int]] = OrderedDict()
        self._sizes: dict[str, _Footprint] = {}
        self._refs = Counter()
        self._bytes = 0
        self._events = defaultdict(Counter)
        self.hits = self.misses = self.evictions = 0

    def get(self, key: StageCacheKey) -> Any | None:
        digest = key.digest()
        entry = self._items.get(digest)
        if entry is None:
            self.misses += 1
            self._events[key.stage_id]["misses"] += 1
            return None
        self._items.move_to_end(digest)
        self.hits += 1
        self._events[key.stage_id]["hits"] += 1
        return entry[0]

    def _victims(self, digest, new):
        # Plan before mutating: a cheap insertion must never flush a protected tier.
        count = len(self._items) + 1
        total = self._bytes + new.extra + sum(n for k, n in new.buffers.items() if not self._refs[k])
        if digest not in self._items and count <= self.max_entries and total <= self.max_bytes:
            return {}
        refs = self._refs.copy()
        refs.update(new.buffers.keys())
        victims = {}
        for key in sorted(self._items, key=lambda k: -1 if k == digest else _PRIORITY.get(self._sizes[k].stage, 0)):
            if key != digest and count <= self.max_entries and total <= self.max_bytes:
                break
            old = self._sizes[key]
            if _PRIORITY.get(old.stage, 0) > _PRIORITY.get(new.stage, 0):
                return None
            victims[key] = "entry_limit" if count > self.max_entries else "byte_limit"
            count -= 1
            refs.subtract(old.buffers.keys())
            total -= old.extra + sum(n for k, n in old.buffers.items() if not refs[k])
        return victims

    def _remove(self, digest, reason):
        old = self._sizes.pop(digest)
        del self._items[digest]
        self._bytes -= old.extra
        for k, n in old.buffers.items():
            self._refs[k] -= 1
            if not self._refs[k]:
                del self._refs[k]
                self._bytes -= n
        if reason:
            self.evictions += 1
            self._events[old.stage][reason] += 1

    def put(self, key: StageCacheKey, value: Any, size_bytes: int | None = None) -> None:
        new = _measure(key.stage_id, value, size_bytes)
        events = self._events[key.stage_id]
        if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], StageReport):
            events["compute_ms"] += value[1].elapsed_ms
        if new.size > self.max_bytes:
            events["oversize"] += 1
            return
        digest = key.digest()
        victims = self._victims(digest, new)
        if victims is None:
            events["protected"] += 1
            return
        for victim, reason in victims.items():
            self._remove(victim, None if victim == digest else reason)
        self._items[digest] = (value, new.size)
        self._sizes[digest] = new
        self._bytes += new.extra + sum(n for k, n in new.buffers.items() if not self._refs[k])
        self._refs.update(new.buffers.keys())

    def stage_stats(self):
        """Per-stage retained bytes include buffers shared across stages. Global bytes count once."""
        rows = {stage: dict(events) for stage, events in self._events.items()}
        for stage, row in rows.items():
            sizes = [s for s in self._sizes.values() if s.stage == stage]
            owners = {k: n for s in sizes for k, n in s.buffers.items()}
            row.update(entries=len(sizes), logical_bytes=sum(s.logical for s in sizes),
                       buffers=len(owners), retained_bytes=sum(owners.values()) + sum(s.extra for s in sizes))
        return rows

    def stats(self) -> dict[str, int]:
        return {
            "entries": len(self._items),
            "bytes": self._bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
        }
