"""Registration direction, native geometry, fallback and stage invariants."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from manga_remake.domain.config import AlgorithmId as Id, ConfigV2, MaskConfig
from manga_remake.domain.errors import EngineError, ErrorCode, PipelineStage
from manga_remake.engines.align import AlignmentEngine, coarse, engine, geometry, patch, sampling, xfeat
from manga_remake.inference.layout_service import _post_align_top
from manga_remake.layout import align, enhance, protocol
from manga_remake.pipeline.cache import align_params_fingerprint, _estimate_bytes
from manga_remake.pipeline.stage import StageContext


def _inputs():
    rng = np.random.default_rng(13)
    return dict(base_rgb=rng.integers(0, 256, (80, 90, 3), np.uint8),
                top_rgb=rng.integers(0, 256, (60, 60, 3), np.uint8))


def _ctx(**kwargs):
    return StageContext(ConfigV2(mask=MaskConfig(**kwargs)))


def test_resize_center_clamp_and_marker():
    rgb = np.zeros((5, 3, 3), np.uint8)
    rgb[1, 1] = 95
    actual = sampling.direct_resize(rgb, (5, 8))
    assert np.all(actual[:, :2] == 255) and np.all(actual[:, 5:] == 255)
    np.testing.assert_array_equal(actual[:, 2:5], rgb)
    assert sampling.direct_resize(rgb, (1, 1)).shape == (1, 1, 3)
    np.testing.assert_array_equal(sampling.resize(np.full_like(rgb, 201), (9, 7)), 201)


def test_sampling_oob_and_subpixel():
    image = np.zeros((12, 12, 3), np.uint8)
    image[..., 0] = np.arange(12) * 20
    points = np.array([[4.5, 5.25], [-.01, 0], [11, 11], [1, np.nan]])
    out = sampling.sample(image, points)
    assert out[:, 0].tolist() == [90, 255, 220, 255]


def test_peak_decoding_coarse_reliability():
    heat = np.zeros((1, 1, 32, 32), np.float32)
    heat[0, 0, 10, 10:12] = [.9, .8]
    heat[0, 0, 1, 1] = .99
    points, desc = xfeat.decode(dict(descriptors=np.ones((1, 64, 4, 4), np.float32),
                                     heatmap=heat, reliability=np.ones((1, 1, 4, 4))), (64, 96))
    np.testing.assert_array_equal(points, [[30, 20]])
    np.testing.assert_allclose(desc, .125)
    assert xfeat.mutual(desc, desc).tolist() == [[0, 0]]


def test_mutual_ratio_direction_and_empty():
    src = np.array([[0., 0.], [1., 1.], [2., 2.]], np.float32)
    dst = src[[2, 0]]
    assert xfeat.mutual(src, dst).tolist() == [[0, 1], [2, 0]]
    assert not len(xfeat.mutual(src[:0], dst))


@pytest.mark.parametrize("tps", [False, True])
def test_ransac_outliers_inverse_partial_cell(tps):
    points = np.indices((8, 9)).reshape(2, -1).T.astype(float) * 10
    target = points + [3, -2]
    target[:5] += 200
    metrics = {}
    inverse, reason = coarse.estimate(points, target, (83, 82), (83, 82), tps, metrics)
    assert reason is None and metrics["inliers"] == 67
    xy = np.array([[[3, 8], [81, 82]]])
    np.testing.assert_allclose(inverse(xy), xy - [3, -2], atol=1e-7)


def test_reject_flip_degenerate_few_and_nonfinite():
    points = np.array([[0., 0.], [0., 4.], [3., 2.], [4., 4.]])
    args = ((5, 5), (5, 5), 5, {})
    flip = lambda xy: xy * [-1, 1]
    assert geometry.quality(points, flip(points), flip, *args) == "flipped_or_extreme_scale"
    assert geometry.quality(points, points, lambda p: p*np.nan, *args) == "invalid_projection"
    line = np.ones_like(points)
    assert geometry.quality(line, line, flip, *args) == "degenerate_distribution"
    assert coarse.estimate(points, points, (5, 5), (5, 5), False, {})[1] == "insufficient_matches"


def test_patch_translation_and_flat_rejection():
    rng = np.random.default_rng(12)
    base = np.repeat(rng.integers(0, 2, (100, 100, 1), np.uint8)*255, 3, 2)
    base = base.repeat(4, 0).repeat(4, 1)
    shifted = np.roll(base, (4, 8), (0, 1))
    metrics = {}
    fixed = patch.register(base, shifted, metrics)
    assert fixed is not None and metrics["patch_inliers"] >= 12
    assert metrics["patch_mae_after"] < metrics["patch_mae_before"] * .03
    np.testing.assert_array_equal(fixed, base)
    white = np.full_like(base, 255)
    assert patch.register(white, white, {}) is None


class Layout:
    requested_device = actual_device = "cpu"
    allow_cpu_fallback = True

    def get_detector(self):
        return SimpleNamespace(detect=lambda rgb: [[], [], [], []])

    def prepare_alignment(self, base, selected, raw, opts, prior, native, roma, token):
        self.args = selected, prior, native, roma
        return base.copy(), np.ones(prior.shape, bool), {"mode":"test"}, 1, "off", prior


@pytest.mark.parametrize("roma,manual,flags", [(True, False, 29), (False, False, 8), (True, True, 15)])
def test_inputs_and_priors(monkeypatch, roma, manual, flags):
    data, layout, calls = _inputs(), Layout(), []

    def predict(manager, rgb, config, token):
        calls.append(rgb.shape)
        return np.full(rgb.shape[:2], 20*len(calls), np.uint8)

    monkeypatch.setattr(engine, "_ctd", predict)
    result = AlignmentEngine(None, layout).run(data, _ctx(roma_refine=roma, manual_mode=manual))["align_result"]
    assert result.metrics["flags"] == flags
    selected, prior, native, actual = layout.args
    assert actual is roma and selected.shape == data["top_rgb" if roma else "base_rgb"].shape
    assert (native is not None) == (roma and not manual)
    assert calls == ([] if manual else [data["base_rgb"].shape, selected.shape])
    assert int(prior.max()) == (0 if manual else 20 if roma else 40)
    assert not result.aligned_top.flags.writeable and not result.valid_mask.flags.writeable
    assert _estimate_bytes(result) >= 5 * prior.size


def test_no_false_prior_beyond_bounds():
    a = np.full((32, 32, 3), 100, np.uint8)
    valid = np.ones(a.shape[:2], bool)
    valid[:4] = False
    prior = np.zeros(valid.shape, np.uint8)
    prior[1, 1] = 41
    _, bounds, _, merged = _post_align_top(enhance, a, a, valid, {}, protocol._DEFAULT_ALIGN_OPTS,
                                            prior, np.full_like(prior, 255))
    assert merged[1, 1] == 41 and merged[0, 0] == 0 and merged[bounds].min() == 255


@pytest.mark.parametrize("mode", [Id.MASK_FULL_TOP, Id.MASK_BLANK_PROJECT])
def test_explicit_local_mode_no_models(mode):
    result = AlignmentEngine(None, Layout()).run(_inputs(), _ctx(model_id=mode, roma_refine=False))
    assert result["align_result"].valid_mask.all() and result["raw_layout"] == []
    assert result["align_result"].warped_prior is None


def test_cancel_or_missing_ctd_cannot_become_full_top():
    stage, ctx = AlignmentEngine(None, Layout()), _ctx()
    ctx.cancel_token.cancel()
    with pytest.raises(EngineError) as caught:
        stage.run(_inputs(), ctx)
    assert caught.value.code == ErrorCode.CANCELLED

    def missing(_):
        raise EngineError(PipelineStage.SEGMENT, ErrorCode.MISSING_MODEL, "no CTD")

    with pytest.raises(EngineError) as caught:
        AlignmentEngine(SimpleNamespace(get_session=missing), Layout()).run(_inputs(), _ctx())
    assert caught.value.code == ErrorCode.MISSING_MODEL


def test_layout_error_recomputes_processed_prior(monkeypatch):
    calls = []

    def detect(manager, rgb, cfg, token):
        calls.append(rgb.shape)
        return np.full(rgb.shape[:2], len(calls), np.uint8)

    def fail():
        raise RuntimeError("unavailable")

    layout = Layout()
    layout.get_detector = fail
    monkeypatch.setattr(engine, "_ctd", detect)
    result = AlignmentEngine(None, layout).run(_inputs(), _ctx())["align_result"]
    assert result.route == "ctd_fallback" and result.report.fallback_reason
    assert calls[0] == calls[2] != calls[1] and result.warped_prior.min() == 3


def test_geometry_cache_excludes_coverage():
    cfg = ConfigV2()
    key = align_params_fingerprint(cfg)
    for setting in ("manual_mode", "koharu_layout", "roma_refine", "tiled_inference"):
        changed = replace(cfg.mask, **{setting: not getattr(cfg.mask, setting)})
        assert key != align_params_fingerprint(replace(cfg, mask=changed))


@pytest.mark.parametrize("interp", [0, 1])
def test_low_confidence_and_half_pixel_centers(interp):
    a = _inputs()
    xy = np.stack(np.meshgrid(np.arange(16), np.arange(16)), -1)
    grid = ((xy + .5) / 8 - 1).astype(np.float32)
    chosen = np.ones((16, 16), bool)
    p, q = align._sample_roma_correspondences(chosen, grid, 80, 90, 500, th=60, tw=60)
    np.testing.assert_allclose(p[0], [90/32-.5, 80/32-.5])
    np.testing.assert_allclose(q[0], [60/32-.5, 60/32-.5])
    rgb, valid, metrics, prior = align._apply_roma_warp_with_bounds(
        a["base_rgb"], a["top_rgb"], [[], [], [], []], grid, chosen.astype(float)*.65,
        resample_filter=interp, top_prior=np.full((60, 60), 200, np.uint8))
    assert metrics["mode"] == "fallback_few_pts" and rgb.shape == a["base_rgb"].shape
    assert valid.sum() == 80*80 and not prior[~valid].any()


def test_runner_preserves_manual_pair_retries_and_caches(monkeypatch):
    from manga_remake.domain import PageRef, PairDecision, CropRegion, VersionGuard, PageBusinessStatus
    from manga_remake.pipeline import SerialPipelineRunner, BoundedMemoryCache, PipelineGraph

    raw = PageRef("base", "1", "1", "a", CropRegion.FULL)
    top = PageRef("translation", "7", "7", "b", CropRegion.FULL)
    pair = PairDecision.manual(raw.page_id, top.page_id)
    layout = Layout()
    stage = AlignmentEngine(None, layout)
    graph = PipelineGraph([stage], frozenset(stage.spec.inputs))
    runner = SerialPipelineRunner(_ctx(manual_mode=True).config, cache=BoundedMemoryCache())
    data = _inputs()

    def run():
        return runner.run_page(graph, raw, pair, data, VersionGuard("p4", 1, 0), matched_ref=top)

    with monkeypatch.context() as m:
        def failure():
            raise RuntimeError("transient detector fault")
        m.setattr(layout, "get_detector", failure)
        first = run()
    assert first.status == PageBusinessStatus.NEEDS_REVIEW and first.reports[0].fallback_reason
    second, third = run(), run()
    assert not second.reports[0].cache_hit and third.reports[0].cache_hit
    assert not second.reports[0].fallback_reason and pair.locked and pair.matched_page == top.page_id


def test_disabling_roma_consumes_processed_pixels_once(monkeypatch):
    data = _inputs()
    monkeypatch.setattr(engine, "_ctd", lambda m, rgb, c, t: rgb[..., 0].copy())
    result = AlignmentEngine(None, Layout()).run(data, _ctx(koharu_layout=False))["align_result"]
    expected = sampling.direct_resize(data["top_rgb"], data["base_rgb"].shape[:2])
    np.testing.assert_array_equal(result.aligned_top, expected)
    np.testing.assert_array_equal(result.warped_prior, np.maximum(data["base_rgb"][..., 0], expected[..., 0]))
    assert result.route == "ctd_direct"
