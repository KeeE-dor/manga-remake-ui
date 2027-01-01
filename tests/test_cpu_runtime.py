"""CPU scheduling, reusable CTD buffers and image operation cache contracts."""
from dataclasses import replace
import struct

import numpy as np
import pytest

from manga_remake.domain.config import ConfigV2
from manga_remake.domain.errors import EngineError, PipelineStage
from manga_remake.inference.cpu_policy import _performance_cores
from manga_remake.inference.preprocess import preprocess_ctd_1024_rgb
from manga_remake.pipeline.cache import BoundedMemoryCache
from manga_remake.pipeline.operations import ImageSteps
from manga_remake.pipeline.stage import StageContext, StageSpec


def test_hybrid_budget_counts_cores_not_smt_siblings():
    def entry(core, efficiency):
        return struct.pack("<II4xHxB2xBB12x", 32, 0, 0, core, efficiency, 0)
    assert _performance_cores(entry(0, 1) * 2 + entry(1, 1) + entry(2, 0)) == 2
    assert _performance_cores(bytes(32)) == 0


def test_ctd_reuses_padded_tensor_without_residue():
    out = np.full((1, 3, 32, 32), np.nan, np.float32)
    for shape in ((32, 32), (16, 32), (64, 15)):
        image = np.full((*shape, 3), 73, np.uint8)
        actual, meta = preprocess_ctd_1024_rgb(image, 32, out=out)
        assert actual is out
        _, _, h, w = meta[0]
        assert not actual[:, :, h:, :].any() and not actual[:, :, :, w:].any()
        assert np.all(actual[:, :, :h, :w] == np.float32(73 / 255))


def test_detection_cache_isolated_and_refreshable():
    cfg = ConfigV2()
    cfg = replace(cfg, resource=replace(cfg.resource, use_gpu_directml=False))
    ctx = StageContext(cfg, cache=BoundedMemoryCache())
    spec = StageSpec("align.geometry", "model-v1", PipelineStage.ALIGN, (), ())
    image = np.zeros((4, 4, 3), np.uint8)
    calls = []

    def detect():
        calls.append(1)
        return image[:, :, 0].copy()

    def run(params=(32,), stage=spec):
        steps = ImageSteps(ctx, stage)
        result = steps.run_image("ctd.base", image, params, detect)
        steps.commit()
        return result

    run()[:] = 9
    assert not run().any() and len(calls) == 1
    run((64,))
    run(stage=replace(spec, version="model-v2"))
    image[0, 0] = 1
    run()
    ctx.refresh = True
    run()
    assert len(calls) == 5
    ctx.cancel_token.cancel()
    with pytest.raises(EngineError):
        run()
