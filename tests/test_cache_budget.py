"""Backpressure, storage sharing and versioned replay for the page cache."""
from dataclasses import replace

import numpy as np

from manga_remake.pipeline import BoundedMemoryCache, StageCacheKey


def key(stage, index=0):
    return StageCacheKey(stage, "1", (str(index),), "full", "aligned", "model", "params")


def test_view_owner_counted_once_until_last_eviction():
    cache = BoundedMemoryCache(max_entries=2, max_bytes=100)
    data = np.zeros(100, np.uint8)
    a, b = key("a"), key("b")
    cache.put(a, {"raw_layout": [[(data[:1], (0, 0, 1, 1))]]})
    cache.put(b, (data[-3:], data[:3]))
    assert cache.stats()["bytes"] == 100
    assert cache.stage_stats()["b"]["logical_bytes"] == 6
    assert cache.stage_stats()["b"]["buffers"] == 1
    cache.put(key("c"), data[::2])
    assert cache.get(a) is None and cache.stats()["bytes"] == 100
    cache.put(key("d"), data[:2].copy())
    assert cache.stats()["bytes"] == 2
    assert cache.stage_stats()["b"]["entry_limit"] == 1


def test_atomic_admission_and_oversized_replacement():
    cache = BoundedMemoryCache(max_bytes=10)
    geo, blend = key("align.geometry"), key("blend.soft_alpha")
    cache.put(geo, b"12345678")
    cache.put(blend, b"ab")
    cache.put(geo, np.frombuffer(bytes(100), np.uint8)[:1], size_bytes=1)
    cache.put(key("enhance.top"), b"xyz")
    assert cache.get(geo) == b"12345678" and cache.get(blend) == b"ab"
    assert cache.stats()["evictions"] == 0
    assert cache.stage_stats()["align.geometry"]["oversize"] == 1
    assert cache.stage_stats()["enhance.top"]["protected"] == 1
    cache.put(geo, b"x")
    assert cache.stats()["bytes"] == 3


def test_tier_order_and_lru():
    cache = BoundedMemoryCache(max_entries=4)
    geo, detect = key("align.geometry"), key("mask.detect_top")
    mask, blend = key("mask.coverage"), key("blend.soft_alpha")
    for stage in (geo, detect, mask, blend):
        cache.put(stage, b"x")
    cache.put(replace(geo, stage_version="2"), b"y")
    assert cache.get(blend) is None
    assert cache.get(mask) == b"x"
    cache.put(key("mask.detect_top", 1), b"z")
    assert cache.get(mask) is None and cache.get(geo) == b"x"
    cache.put(key("align.geometry", 2), b"k")
    assert cache.get(detect) is None and cache.stats()["entries"] == 4


def test_replay_requires_same_crop_revision_and_device():
    from manga_remake.domain import ConfigV2, CropRegion, PageRef, PairDecision, VersionGuard
    from manga_remake.pipeline import SerialPipelineRunner, build_fake_page_graph

    runner = SerialPipelineRunner(ConfigV2(), simulated=True)
    graph = build_fake_page_graph()
    from pathlib import Path

    raw = PageRef("raw", "r.png", "r", "r")
    top = PageRef("top", "t.png", "t", "t")
    pixels = np.zeros((32, 32, 3), np.uint8)
    inputs = dict(base_rgb=pixels, top_rgb=pixels.copy())
    guard = VersionGuard("first", 1, 0)

    def replay(ref=top, version=guard):
        decision = PairDecision.manual(raw.page_id, ref.page_id)
        out = runner.run_page(graph, raw, decision, inputs, version, matched_ref=ref)
        assert out.error is None and out.reports
        return [r.cache_hit for r in out.reports]

    assert not any(replay())
    assert all(replay(version=replace(guard, job_id="second")))
    assert not any(replay(version=replace(guard, edit_version=1)))
    assert not any(replay(version=replace(guard, page_version=2)))
    assert not any(replay(replace(top, region=CropRegion.RIGHT_HALF)))
    assert not any(replay(replace(top, path=Path("other/t.png"))))
    runner.config = replace(runner.config, resource=replace(runner.config.resource, use_gpu_directml=False))
    assert not any(replay())


def test_duplicate_buffers_across_replacements_and_rejections():
    cache = BoundedMemoryCache(max_bytes=12)
    data = np.frombuffer(bytes(12), dtype=np.uint8)
    k1, k2 = key("align.geometry"), key("mask.detect_top")
    cache.put(k1, data[:1])
    cache.put(k2, data[2:])
    cache.put(k2, data[4:])
    assert cache.stats()["bytes"] == 12
    assert cache.stats()["evictions"] == 0
    cache.put(key("blend.soft_alpha"), data[:2].copy())
    assert cache.stats()["entries"] == 2
    cache.put(k1, data[:3].copy())
    assert cache.stats()["bytes"] == 3
    assert cache.get(k2) is None
    assert cache.stage_stats()["mask.detect_top"]["byte_limit"] == 1
