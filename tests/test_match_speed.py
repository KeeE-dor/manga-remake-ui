from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from manga_remake.application import workflow
from manga_remake.domain.config import ConfigV2
from manga_remake.engines.match.feature_cache import FeatureCache
from manga_remake.pipeline.cache import StageCacheKey


def test_persistent_features_use_content_model_and_region(tmp_path):
    key = StageCacheKey("match.feature", "1", ("image",), "full", "rgb224", "model", "v1")
    vector = np.array([0.6, 0.8], dtype=np.float32)
    cache = FeatureCache(tmp_path)
    cache.put(key, vector)
    cache.close()
    reopened = FeatureCache(tmp_path)
    try:
        np.testing.assert_array_equal(reopened.get(key), vector)
        assert reopened.get(replace(key, model_digest="other")) is None
        assert reopened.get(replace(key, input_fingerprints=("changed",))) is None
        assert reopened.get(replace(key, crop_region="left")) is None
    finally:
        reopened.clear_disk()


@pytest.mark.parametrize("strategy", ["name", "order"])
def test_preview_before_hash_with_identical_final_pairs(tmp_path, monkeypatch, strategy):
    raw, top = tmp_path / "raw", tmp_path / "top"
    for path in (raw, top):
        path.mkdir()
        for i in range(4):
            Image.new("RGB", (32, 16), (i, 0, 0)).save(path / f"{i}.png")
    work = workflow.Workspace(ConfigV2(), tmp_path)
    events = []
    original = workflow.fingerprint_pages

    def verify(pages, candidates, token, split):
        assert all(not page.content_fingerprint for page in (*pages, *candidates))
        events.append("hash")
        return original(pages, candidates, token, split)

    monkeypatch.setattr(workflow, "fingerprint_pages", verify)
    try:
        expected = work.match(raw, top, strategy, True)
        result = work.match(raw, top, strategy, True, preview=lambda rows: events.append(len(rows)))
        assert events == [8, "hash"]
        assert result == expected
    finally:
        work.close()


def test_score_session_reuse_and_cpu_override(tmp_path, monkeypatch):
    from manga_remake.ui.pair_scores import PairScores

    cfg = ConfigV2()
    cfg = replace(cfg, resource=replace(cfg.resource, use_gpu_directml=True))
    scores = PairScores(lambda *_: None, tmp_path)
    monkeypatch.delenv("MANGA_LAYOUT_FORCE_CPU", raising=False)
    try:
        manager = scores.pool.submit(scores._engine, cfg, tmp_path).result().manager
        assert manager.requested_device == "auto"
        assert scores.pool.submit(scores._engine, cfg, tmp_path).result().manager is manager
        monkeypatch.setenv("MANGA_LAYOUT_FORCE_CPU", "1")
        cpu = scores.pool.submit(scores._engine, cfg, tmp_path).result().manager
        assert cpu is not manager and cpu.requested_device == "cpu"
    finally:
        scores.close()
