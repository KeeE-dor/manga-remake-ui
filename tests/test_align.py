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


def test_disable_local_alignment_keeps_initial_resize(monkeypatch):
    cfg = ConfigV2()
    simple = replace(cfg, align=replace(cfg.align, local_alignment=False))
    assert align_params_fingerprint(simple) != align_params_fingerprint(cfg)
    inputs = _inputs()
    calls = []
    monkeypatch.setattr(coarse, "check_patch", lambda *args: calls.append(1))
    for config in (simple, cfg):
        result = coarse.coarse_align(inputs["base_rgb"], inputs["top_rgb"], None, StageContext(config))
        assert result.image.shape == inputs["base_rgb"].shape
        assert len(calls) == int(config.align.local_alignment)


def test_geometry_cache_excludes_coverage():
    cfg = ConfigV2()
    key = align_params_fingerprint(cfg)
    for setting in ("manual_mode", "koharu_layout", "roma_refine", "tiled_inference", "small_text_enhancement"):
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


def _reference_cubic_axis(coords, size):
    start = np.floor(coords).astype(int)
    frac = (coords - start)[..., None]
    f2, f3 = frac**2, frac**3
    weights = (-.5*frac + f2 - .5*f3, 1 - 2.5*f2 + 1.5*f3,
               .5*frac + 2*f2 - 1.5*f3, -.5*f2 + .5*f3)
    return [((start + i - 1).clip(0, size - 1), w) for i, w in enumerate(weights)]


def _reference_sample(rgb, xy, fill=255):
    h, w = rgb.shape[:2]
    x, y = xy[..., 0], xy[..., 1]
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    xs = _reference_cubic_axis(np.where(inside, x, 0.), w)
    ys = _reference_cubic_axis(np.where(inside, y, 0.), h)
    acc = np.zeros((*inside.shape, 3), float)
    for iy, wy in ys:
        acc += wy * sum(rgb[iy, ix] * wx for ix, wx in xs)
    return np.where(inside[..., None], np.floor(acc + .5).clip(0, 255), fill).astype(np.uint8)


def _reference_warp(rgb, shape, inverse, fill=None):
    h, w = shape
    out = np.empty((h, w, 3), np.uint8)
    for y in range(0, h, 48):
        rows = slice(y, min(y + 48, h))
        xy = np.stack(np.meshgrid(np.arange(w), np.arange(y, rows.stop)), -1)
        out[rows] = _reference_sample(rgb, inverse(xy), 255 if fill is None else fill[rows])
    return out


def _assert_warp_exact(rgb, shape, inverse, base):
    for fill in (None, base):
        expected = _reference_warp(rgb, shape, inverse, fill=fill)
        actual = sampling.warp(rgb, shape, inverse, fill=fill)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("matrix", [
    np.eye(3, dtype=np.float64),
    np.array([[1.0, 0.0, 3.0], [0.0, 1.0, -2.0], [0.0, 0.0, 1.0]]),
    np.array([[1.0, 0.0, 0.5], [0.0, 1.0, -0.5], [0.0, 0.0, 1.0]]),
])
def test_warp_exact_identity_and_translations(matrix):
    rng = np.random.default_rng(101)
    rgb = rng.integers(0, 256, (73, 64, 3), np.uint8)
    base = rng.integers(0, 256, (73, 64, 3), np.uint8)
    _assert_warp_exact(rgb, base.shape[:2], lambda xy, m=matrix: geometry.project(m, xy), base)


def test_warp_exact_random_perspective_and_singular_divisor():
    rng = np.random.default_rng(2026)
    rgb = rng.integers(0, 256, (97, 89, 3), np.uint8)
    base = rng.integers(0, 256, (97, 89, 3), np.uint8)
    homography = np.eye(3, dtype=np.float64)
    homography[:2, :2] += rng.uniform(-0.08, 0.08, (2, 2))
    homography[:2, 2] = rng.uniform(-6.0, 6.0, 2)
    homography[2, :2] = rng.uniform(-4e-4, 4e-4, 2)
    _assert_warp_exact(rgb, base.shape[:2], lambda xy: geometry.project(homography, xy), base)

    near_singular = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [2e-13, 0.0, -6e-12],
    ], dtype=np.float64)
    _assert_warp_exact(rgb, base.shape[:2], lambda xy: geometry.project(near_singular, xy), base)

    probe_xy = np.array([[0.0, 1.0], [29.0, 1.0], [30.0, 1.0], [31.0, 1.0], [36.0, 1.0]])
    proj = geometry.project(near_singular, probe_xy)
    assert np.isnan(proj[1]).all() and np.isnan(proj[2]).all() and np.isnan(proj[3]).all()
    assert np.isfinite(proj[0]).all() and np.isfinite(proj[4]).all()


def test_sample_exact_nonfinite_oob_and_tight_boundaries():
    rng = np.random.default_rng(303)
    rgb = rng.integers(0, 256, (17, 23, 3), np.uint8)
    h, w = rgb.shape[:2]
    xs = [
        np.nan, np.inf, -np.inf, -10.0, -1e-12, 0.0, 1e-12,
        w - 1 - 1e-12, float(w - 1), w - 1 + 1e-12, w + 5.0,
    ]
    ys = [
        np.nan, np.inf, -np.inf, -5.0, -1e-12, 0.0, 1e-12,
        h - 1 - 1e-12, float(h - 1), h - 1 + 1e-12, h + 3.0,
    ]
    grid_x, grid_y = np.meshgrid(np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64))
    xy = np.stack((grid_x, grid_y), axis=-1)
    base_fill = rng.integers(0, 256, (*xy.shape[:-1], 3), np.uint8)
    for fill in (255, base_fill):
        np.testing.assert_array_equal(sampling.sample(rgb, xy, fill=fill),
                                      _reference_sample(rgb, xy, fill=fill))
    np.testing.assert_array_equal(sampling.sample(rgb, xy.reshape(-1, 2), fill=255),
                                  _reference_sample(rgb, xy.reshape(-1, 2), fill=255))
    empty = np.empty((0, 2), dtype=np.float64)
    out_empty = sampling.sample(rgb, empty)
    assert out_empty.shape == (0, 3) and out_empty.dtype == np.uint8


def test_warp_exact_noncontiguous_narrow_and_tail_blocks():
    rng = np.random.default_rng(404)
    raw = rng.integers(0, 256, (120, 110, 3), np.uint8)
    matrix = np.array([[1.02, -0.03, 1.25], [0.02, 0.98, -0.75], [2e-4, -1e-4, 1.0]])
    inv = lambda xy: geometry.project(matrix, xy)
    for view in (raw[:, ::-1, :], raw[::2, ::2, :], np.transpose(raw, (1, 0, 2))):
        base = rng.integers(0, 256, view.shape, np.uint8)
        _assert_warp_exact(view, view.shape[:2], inv, base)

    for shape in ((1, 1), (100, 2), (2, 100), (49, 37), (73, 41), (100, 33)):
        img = rng.integers(0, 256, (*shape, 3), np.uint8)
        base = rng.integers(0, 256, (*shape, 3), np.uint8)
        _assert_warp_exact(img, shape, lambda xy: xy + np.array([0.5, -0.5]), base)


def test_warp_exact_white_checkerboard_thin_strokes_and_tps():
    h, w = 73, 64
    white = np.full((h, w, 3), 255, np.uint8)
    base = np.full((h, w, 3), 180, np.uint8)
    pattern = np.full((h, w, 3), 255, np.uint8)
    yy, xx = np.indices((h, w))
    pattern[(yy + xx) % 2 == 0] = 0
    pattern[:, 17] = 0
    pattern[29, :] = 0
    pattern[np.arange(min(h, w)), np.arange(min(h, w))] = 0

    shift = lambda xy: xy + np.array([0.5, -0.25])
    _assert_warp_exact(white, (h, w), shift, base)
    _assert_warp_exact(pattern, (h, w), shift, base)

    ctrl = np.indices((6, 6)).reshape(2, -1).T.astype(np.float64) * 11.0
    dst = ctrl + np.column_stack((np.sin(ctrl[:, 1] * 0.08) * 1.5, np.cos(ctrl[:, 0] * 0.08) * 1.2))
    tps = geometry.fit_tps(ctrl, dst)
    tps_inv = geometry.grid_inverse(tps, (h, w), step=16)
    _assert_warp_exact(pattern, (h, w), tps_inv, base)


def test_warp_exact_block_rows_and_parallel_workers():
    rng = np.random.default_rng(505)
    shape = (520, 520)
    rgb = rng.integers(0, 256, (*shape, 3), np.uint8)
    base = rng.integers(0, 256, (*shape, 3), np.uint8)
    matrix = np.array([[1.01, -0.02, 2.5], [0.015, 0.99, -1.75], [1e-4, -1.5e-4, 1.0]])
    inv = lambda xy: geometry.project(matrix, xy)

    for fill in (None, base):
        expected = _reference_warp(rgb, shape, inv, fill=fill)
        for block_rows in (24, 48, 96, 192):
            serial = sampling._warp_blocks(rgb, shape, inv, fill=fill, block_rows=block_rows, workers=1)
            np.testing.assert_array_equal(serial, expected)
        parallel = sampling._warp_blocks(rgb, shape, inv, fill=fill, block_rows=48, workers=4)
        np.testing.assert_array_equal(parallel, expected)


def _reference_patch_search(a, b, x, y, dx, dy, radius, step):
    edge = step * 7
    ref = a[y-edge:y+edge+1:step, x-edge:x+edge+1:step].astype(np.int16)
    if not 14 <= np.count_nonzero(ref < 110) <= 200:
        return None
    ref -= ref.sum() // 225
    ext = edge + radius
    region = b[y+dy-ext:y+dy+ext+1, x+dx-ext:x+dx+ext+1]
    windows = np.lib.stride_tricks.sliding_window_view(region, (edge*2+1,)*2)
    data = windows[:, :, ::step, ::step].astype(np.int16)
    data -= data.sum((2, 3), dtype=np.int32, keepdims=True) // 225
    costs = abs(data - ref).sum((2, 3), dtype=np.int32)
    iy, ix = np.unravel_index(costs.argmin(), costs.shape)
    if costs[iy, ix] >= 225 * 35:
        return None
    return dx+ix-radius, dy+iy-radius


def _reference_patch_matches(a, b, sa, sb, radius):
    margin = radius + 9
    for i in range(144):
        x = margin + (sa.shape[1]-2*margin)*(i % 12)//11
        y = margin + (sa.shape[0]-2*margin)*(i // 12)//11
        offset = _reference_patch_search(sa, sb, x, y, 0, 0, radius, 1)
        if offset is None:
            continue
        x, y = 4*x, 4*y
        fine = _reference_patch_search(a, b, x, y, 4*offset[0], 4*offset[1], 4, 3)
        if fine is not None:
            yield (x+fine[0], y+fine[1]), (x, y)


def _assert_search_exact(a, b, x, y, dx, dy, radius, step=1):
    expected = _reference_patch_search(a, b, x, y, dx, dy, radius, step)
    assert patch._search(a, b, x, y, dx, dy, radius, step) == expected
    assert patch._search(a, b, x, y, dx, dy, radius, step, chunk_size=17) == expected
    assert patch._search(a, b, x, y, dx, dy, radius, step, use_pruning=False) == expected
    if step == 1 and b.shape[0] >= 15 and b.shape[1] >= 15:
        idx = patch._CoarseSearchIndex(b)
        assert patch._search_with_index(a, idx, x, y, dx, dy, radius) == expected
        assert patch._search_with_index(a, idx, x, y, dx, dy, radius, chunk_size=17) == expected
        assert patch._search_with_index(a, idx, x, y, dx, dy, radius, use_pruning=False) == expected
    return expected


def _assert_patch_pipeline_exact(base, top, radius):
    a, b = patch.gray(base), patch.gray(top)
    sa, sb = patch.thumbnail(a), patch.thumbnail(b)
    margin = radius + 9
    idx = patch._CoarseSearchIndex(sb)
    for i in range(144):
        x = margin + (sa.shape[1] - 2 * margin) * (i % 12) // 11
        y = margin + (sa.shape[0] - 2 * margin) * (i // 12) // 11
        ref_coarse = _reference_patch_search(sa, sb, x, y, 0, 0, radius, 1)
        assert patch._search(sa, sb, x, y, 0, 0, radius, 1) == ref_coarse
        assert patch._search_with_index(sa, idx, x, y, 0, 0, radius) == ref_coarse
        if ref_coarse is not None:
            ref_fine = _reference_patch_search(a, b, 4 * x, 4 * y, 4 * ref_coarse[0], 4 * ref_coarse[1], 4, 3)
            assert patch._search(a, b, 4 * x, 4 * y, 4 * ref_coarse[0], 4 * ref_coarse[1], 4, 3) == ref_fine

    expected_pts = list(_reference_patch_matches(a, b, sa, sb, radius))
    actual_pts = list(patch._matches(a, b, sa, sb, radius))
    assert actual_pts == expected_pts
    assert list(patch._matches(a, b, sa, sb, radius, chunk_size=64)) == expected_pts
    assert list(patch._matches(a, b, sa, sb, radius, use_pruning=False)) == expected_pts
    assert list(patch._matches(a, b, sa, sb, radius, workers=2)) == expected_pts

    ref_m, act_m = {}, {}
    ref_inv = patch._estimate(expected_pts, base.shape[:2], radius, ref_m)
    act_inv = patch._estimate(actual_pts, base.shape[:2], radius, act_m)
    assert act_m == ref_m
    if ref_inv is None:
        assert act_inv is None
    else:
        np.testing.assert_array_equal(act_inv, ref_inv)


def _make_threshold_pair(target_cost):
    a = np.full((60, 60), 150, dtype=np.int16)
    a[23:28, 23:38] = 0
    cand = np.full((15, 15), 126, dtype=np.int16)
    cand[:5, :] = 48
    delta = target_cost - 7200
    inc = (delta + 1) // 2
    dec = delta // 2
    flat_low = cand[:5, :].ravel()
    flat_high = cand[5:, :].ravel()
    for i in range(inc):
        flat_low[i % len(flat_low)] += 1
    for i in range(dec):
        flat_high[i % len(flat_high)] -= 1
    b = np.full((60, 60), 100, dtype=np.int16)
    b[26:41, 21:36] = cand
    return a, b


def test_patch_exact_periodic_ties():
    yy, xx = np.indices((120, 120))
    sa = np.where((yy % 4 < 2) & (xx % 4 < 2), 40, 220).astype(np.int16)
    sb = sa.copy()
    for anchor in ((60, 60), (61, 63), (58, 62)):
        got = _assert_search_exact(sa, sb, anchor[0], anchor[1], 0, 0, radius=16, step=1)
        assert got == (-16, -16)

    sa_perturbed = sa.copy()
    sa_perturbed[60, 60] = 55
    got_nonzero_tie = _assert_search_exact(sa_perturbed, sb, 60, 60, 0, 0, radius=16, step=1)
    assert got_nonzero_tie == (-16, -16)


def test_patch_exact_cost_threshold_boundaries():
    a_ok, b_ok = _make_threshold_pair(225 * 35 - 1)
    assert _assert_search_exact(a_ok, b_ok, 30, 30, 0, 0, radius=12, step=1) == (-2, 3)

    a_rej, b_rej = _make_threshold_pair(225 * 35)
    assert _assert_search_exact(a_rej, b_rej, 30, 30, 0, 0, radius=12, step=1) is None


@pytest.mark.parametrize("dark_count,accepted", [
    (0, False),
    (13, False),
    (14, True),
    (200, True),
    (201, False),
    (225, False),
])
def test_patch_exact_dark_pixel_boundaries(dark_count, accepted):
    a = np.full((60, 60), 200, dtype=np.int16)
    win = np.full((15, 15), 110, dtype=np.int16)
    win.ravel()[:dark_count] = 109
    a[23:38, 23:38] = win
    b = a.copy()
    got = _assert_search_exact(a, b, 30, 30, 0, 0, radius=12, step=1)
    assert (got is not None) is accepted
    if accepted:
        assert got == (0, 0)


def test_patch_exact_cost_diff_by_one():
    a = np.full((100, 100), 150, dtype=np.int16)
    a[43:48, 43:58] = 0
    ref = a[43:58, 43:58].copy()

    def _window_with_cost(extra):
        win = ref.copy()
        win[0, 0] += extra
        return win

    for c_first, c_second, expected_off in ((20, 19, (9, 9)), (19, 20, (-9, -9)), (19, 19, (-9, -9))):
        b = np.full((100, 100), 100, dtype=np.int16)
        b[34:49, 34:49] = _window_with_cost(c_first)
        b[52:67, 52:67] = _window_with_cost(c_second)
        got = _assert_search_exact(a, b, 50, 50, 0, 0, radius=16, step=1)
        assert got == expected_off


def test_patch_exact_edge_clipping_large_and_small_radius():
    rng = np.random.default_rng(707)
    a_clip = (rng.integers(0, 2, (80, 80), np.int16) * 200 + 20)
    b_clip = np.roll(a_clip, (3, -2), (0, 1))
    _assert_search_exact(a_clip, b_clip, 40, 40, 20, 18, radius=25, step=1)

    base_small = np.repeat(rng.integers(0, 2, (100, 100, 1), np.uint8) * 255, 3, 2).repeat(4, 0).repeat(4, 1)
    top_small = np.roll(base_small, (4, -8), (0, 1))
    _assert_patch_pipeline_exact(base_small, top_small, radius=5)

    base_large = np.repeat(rng.integers(0, 2, (160, 160, 1), np.uint8) * 255, 3, 2).repeat(4, 0).repeat(4, 1)
    top_large = np.roll(base_large, (12, -16), (0, 1))
    _assert_patch_pipeline_exact(base_large, top_large, radius=24)
    m_reg = {}
    fixed = patch.register(base_large, top_large, m_reg)
    assert fixed is not None and m_reg["patch_inliers"] >= 12
    np.testing.assert_array_equal(fixed, base_large)


def test_patch_register_strict_improvement_threshold(monkeypatch):
    base = np.full((400, 400, 3), 120, np.uint8)
    top = np.full((400, 400, 3), 130, np.uint8)
    monkeypatch.setattr(patch, "_matches", lambda *args, **kwargs: iter(()))
    monkeypatch.setattr(patch, "_estimate", lambda *args, **kwargs: np.eye(3, dtype=np.float64))
    monkeypatch.setattr(patch, "warp", lambda rgb, *args, **kwargs: rgb.copy())

    for after_err, accepted in ((970, False), (969, True)):
        vals = iter((1000, after_err))
        monkeypatch.setattr(patch, "_error", lambda *args: next(vals))
        metrics = {}
        out = patch.register(base, top, metrics)
        assert (out is not None) is accepted


def test_coarse_check_patch_xfeat_fallback_boundaries(monkeypatch):
    base = np.full((64, 64, 3), 120, np.uint8)
    native = np.full((64, 64, 3), 180, np.uint8)
    fixed_img = np.full((64, 64, 3), 125, np.uint8)
    alt_img = np.full((64, 64, 3), 140, np.uint8)
    monkeypatch.setattr(coarse, "direct_resize", lambda img, shape: alt_img)

    cases = [
        (fixed_img, 25.0, 22.9, "resize+patch_check", "high_xfeat_error", fixed_img),
        (None, 25.0, 22.5, "direct_resize", "high_xfeat_error", alt_img),
        (fixed_img, 25.0, 23.0, Id.ALIGN_XFEAT_HOMOGRAPHY, None, None),
    ]
    for reg_out, xfeat_err, alt_err, exp_route, exp_reason, exp_img in cases:
        init_img = np.full((64, 64, 3), 200, np.uint8)
        result = coarse.Coarse(init_img, Id.ALIGN_XFEAT_HOMOGRAPHY)
        errs = iter((xfeat_err, alt_err))
        monkeypatch.setattr(patch, "centered_mae", lambda *args: next(errs))
        monkeypatch.setattr(patch, "register", lambda *args, out=reg_out: out)
        coarse.check_patch(base, native, result)
        assert result.route == exp_route
        assert result.reason == exp_reason
        np.testing.assert_array_equal(result.image, init_img if exp_img is None else exp_img)


class GpuLayout(Layout):
    requested_device = actual_device = "cuda"
    allow_cpu_fallback = True


def _gpu_manager(actual_device="cuda", allow_cpu_fallback=True):
    return SimpleNamespace(requested_device="cuda", actual_device=actual_device,
                           allow_cpu_fallback=allow_cpu_fallback,
                           get_session=lambda _: SimpleNamespace(session=object()))


def test_overlap_coarse_matches_serial_and_runs_concurrently(monkeypatch):
    import threading

    data = _inputs()
    real_coarse = engine.coarse_align
    coarse_entered, gpu_entered = threading.Event(), threading.Event()
    coarse_calls, ctd_calls = [], []

    def fake_ctd(manager, rgb, cfg, token):
        ctd_calls.append(rgb.shape)
        if coarse_calls_barrier[0] and len(ctd_calls) == 1:
            gpu_entered.set()
            assert coarse_entered.wait(timeout=2.0), "coarse_align did not overlap with CTD"
        return np.full(rgb.shape[:2], 15 * len(ctd_calls), np.uint8)

    def fake_coarse(base, top, manager, ctx, **kwargs):
        coarse_calls.append((base.shape, top.shape))
        if coarse_calls_barrier[0]:
            coarse_entered.set()
            assert gpu_entered.wait(timeout=2.0), "CTD did not overlap with coarse_align"
        return real_coarse(base, top, manager, ctx, **kwargs)

    coarse_calls_barrier = [False]
    monkeypatch.setattr(engine, "_ctd", fake_ctd)
    monkeypatch.setattr(engine, "coarse_align", fake_coarse)

    serial_layout, overlap_layout = GpuLayout(), GpuLayout()
    mgr = _gpu_manager()
    ctx = _ctx(roma_refine=True, manual_mode=False)

    serial_out = AlignmentEngine(mgr, serial_layout, overlap_coarse=False).run(data, ctx)
    assert len(coarse_calls) == 1 and ctd_calls == [data["base_rgb"].shape, data["top_rgb"].shape]

    coarse_calls.clear()
    ctd_calls.clear()
    coarse_calls_barrier[0] = True
    overlap_out = AlignmentEngine(mgr, overlap_layout, overlap_coarse=True).run(data, ctx)

    assert len(coarse_calls) == 1 and ctd_calls == [data["base_rgb"].shape, data["top_rgb"].shape]
    serial_ops = serial_out["report"].details["operations"]
    parallel_ops = overlap_out["report"].details["operations"]
    assert [op["slot"] for op in serial_ops] == [op["slot"] for op in parallel_ops]
    assert parallel_ops[0]["slot"] == "align.coarse"
    assert all(op["status"] == "ok" for op in parallel_ops)
    s_res, o_res = serial_out["align_result"], overlap_out["align_result"]
    np.testing.assert_array_equal(o_res.aligned_top, s_res.aligned_top)
    np.testing.assert_array_equal(o_res.valid_mask, s_res.valid_mask)
    np.testing.assert_array_equal(o_res.warped_prior, s_res.warped_prior)
    assert overlap_out["raw_layout"] == serial_out["raw_layout"]
    np.testing.assert_array_equal(overlap_out["ctd_backup"][0], serial_out["ctd_backup"][0])
    np.testing.assert_array_equal(overlap_out["ctd_backup"][1], serial_out["ctd_backup"][1])
    assert overlap_out["report"].details["coarse"] == serial_out["report"].details["coarse"]
    assert overlap_out["report"].warning_codes == serial_out["report"].warning_codes
    assert overlap_out["report"].actual_algorithm == serial_out["report"].actual_algorithm
    assert overlap_out["cacheable"] is serial_out["cacheable"] is True


@pytest.mark.parametrize("inject_error", [
    lambda: RuntimeError("detector down"),
    lambda: EngineError(PipelineStage.ALIGN, ErrorCode.EXTERNAL_TOOL_FAILED, "roma down"),
])
def test_overlap_coarse_refine_failure_falls_back_identically(monkeypatch, inject_error):
    from manga_remake.domain.errors import WARN_ALIGN_FALLBACK, WARN_ALIGN_NEEDS_REVIEW

    data = _inputs()
    ctd_calls = []

    def fake_ctd(manager, rgb, cfg, token):
        ctd_calls.append(rgb.shape)
        return np.full(rgb.shape[:2], 10 * len(ctd_calls), np.uint8)

    def fail(*args, **kwargs):
        raise inject_error()

    monkeypatch.setattr(engine, "_ctd", fake_ctd)
    mgr = _gpu_manager()
    s_layout, o_layout = GpuLayout(), GpuLayout()
    s_layout.get_detector = fail
    o_layout.get_detector = fail

    s_out = AlignmentEngine(mgr, s_layout, overlap_coarse=False).run(data, _ctx())
    s_calls = list(ctd_calls)
    ctd_calls.clear()
    o_out = AlignmentEngine(mgr, o_layout, overlap_coarse=True).run(data, _ctx())

    assert ctd_calls == s_calls == [data["base_rgb"].shape, data["top_rgb"].shape, data["base_rgb"].shape]
    s_res, o_res = s_out["align_result"], o_out["align_result"]
    assert o_res.route == s_res.route == "ctd_fallback"
    assert o_out["cacheable"] is False and s_out["cacheable"] is False
    assert WARN_ALIGN_FALLBACK in o_out["report"].warning_codes
    assert WARN_ALIGN_NEEDS_REVIEW in o_out["report"].warning_codes
    np.testing.assert_array_equal(o_res.aligned_top, s_res.aligned_top)
    np.testing.assert_array_equal(o_res.valid_mask, s_res.valid_mask)
    np.testing.assert_array_equal(o_res.warped_prior, s_res.warped_prior)


def test_overlap_coarse_detection_stage_fallback(monkeypatch):
    from manga_remake.engines.mask import engine as mask_engine
    from manga_remake.engines.mask.engine import DetectionStage

    data = _inputs()
    mgr = _gpu_manager()
    layout = GpuLayout()
    monkeypatch.setattr(engine, "_ctd", lambda m, rgb, c, t: np.full(rgb.shape[:2], 21, np.uint8))
    align_out = AlignmentEngine(mgr, layout, overlap_coarse=True).run(data, _ctx())

    def fail_detector():
        raise RuntimeError("top detect fail")

    fail_layout = GpuLayout()
    fail_layout.get_detector = fail_detector
    monkeypatch.setattr(mask_engine, "predict_prob_map",
                        lambda sess, img, **kw: np.full(img.shape[:2], 99, np.uint8))

    det_stage = DetectionStage(mgr, fail_layout)
    det_out = det_stage.run(dict(align_result=align_out["align_result"],
                                 ctd_backup=align_out["ctd_backup"]), _ctx())
    assert det_out["cacheable"] is False
    np.testing.assert_array_equal(det_out["detection_failure"][0], align_out["ctd_backup"][0])
    np.testing.assert_array_equal(det_out["detection_failure"][1],
                                  np.maximum(align_out["ctd_backup"][1], 99))

    strict_layout = GpuLayout()
    strict_layout.allow_cpu_fallback = False
    strict_layout.get_detector = fail_detector
    strict_cfg = replace(_ctx().config, resource=replace(_ctx().config.resource, allow_cpu_fallback=False))
    with pytest.raises(EngineError) as caught:
        DetectionStage(mgr, strict_layout).run(
            dict(align_result=align_out["align_result"], ctd_backup=align_out["ctd_backup"]),
            StageContext(strict_cfg),
        )
    assert caught.value.code == ErrorCode.EXTERNAL_TOOL_FAILED


def test_overlap_coarse_strict_policy_and_no_fallback_drain(monkeypatch):
    import threading

    data = _inputs()
    coarse_calls = []
    coarse_started, coarse_finished = threading.Event(), threading.Event()
    real_coarse = engine.coarse_align

    def tracked_coarse(base, top, manager, ctx, **kwargs):
        coarse_started.set()
        coarse_calls.append(1)
        try:
            return real_coarse(base, top, manager, ctx, **kwargs)
        finally:
            coarse_finished.set()

    monkeypatch.setattr(engine, "coarse_align", tracked_coarse)
    monkeypatch.setattr(engine, "_ctd", lambda m, rgb, c, t: np.full(rgb.shape[:2], 12, np.uint8))

    strict_cfg = replace(_ctx().config, resource=replace(_ctx().config.resource, allow_cpu_fallback=False))
    permissive_mgr = _gpu_manager(allow_cpu_fallback=True)
    with pytest.raises(EngineError) as caught:
        AlignmentEngine(permissive_mgr, GpuLayout(), overlap_coarse=True).run(data, StageContext(strict_cfg))
    assert caught.value.code == ErrorCode.INVALID_CONFIG
    assert coarse_calls == []

    strict_mgr = _gpu_manager(allow_cpu_fallback=False)
    strict_layout = GpuLayout()
    strict_layout.allow_cpu_fallback = False

    def fail_after_coarse_starts():
        assert coarse_started.wait(timeout=2.0), "background coarse task did not start"
        raise EngineError(PipelineStage.ALIGN, ErrorCode.EXTERNAL_TOOL_FAILED, "strict roma failure")

    strict_layout.get_detector = fail_after_coarse_starts
    with pytest.raises(EngineError) as caught:
        AlignmentEngine(strict_mgr, strict_layout, overlap_coarse=True).run(data, StageContext(strict_cfg))
    assert caught.value.code == ErrorCode.EXTERNAL_TOOL_FAILED
    assert coarse_finished.is_set(), "background coarse task was not drained before returning"


def test_overlap_coarse_cancel_drains_and_retries_cleanly(monkeypatch):
    import threading
    import time
    from manga_remake.domain import PageBusinessStatus, PageRef, PairDecision, CropRegion, VersionGuard
    from manga_remake.pipeline import SerialPipelineRunner, BoundedMemoryCache, PipelineGraph
    from manga_remake.pipeline.stage import CancelToken

    data = _inputs()
    real_coarse = engine.coarse_align
    coarse_entered, coarse_finished = threading.Event(), threading.Event()
    should_cancel = [True]

    def fake_coarse(base, top, manager, ctx, **kwargs):
        coarse_entered.set()
        if should_cancel[0]:
            time.sleep(0.03)
        try:
            return real_coarse(base, top, manager, ctx, **kwargs)
        finally:
            coarse_finished.set()

    def fake_ctd(manager, rgb, cfg, token):
        if should_cancel[0]:
            assert coarse_entered.wait(timeout=2.0)
            token.cancel()
            token.check_cancelled(PipelineStage.ALIGN)
        return np.full(rgb.shape[:2], 17, np.uint8)

    monkeypatch.setattr(engine, "coarse_align", fake_coarse)
    monkeypatch.setattr(engine, "_ctd", fake_ctd)

    raw = PageRef("base", "1", "1", "a", CropRegion.FULL)
    top = PageRef("translation", "2", "2", "b", CropRegion.FULL)
    pair = PairDecision.manual(raw.page_id, top.page_id)
    stage = AlignmentEngine(_gpu_manager(), GpuLayout(), overlap_coarse=True)
    graph = PipelineGraph([stage], frozenset(stage.spec.inputs))
    cache = BoundedMemoryCache()
    runner = SerialPipelineRunner(_ctx().config, cache=cache)

    first = runner.run_page(graph, raw, pair, data, VersionGuard("a3", 1, 0),
                            matched_ref=top, cancel_token=CancelToken())
    assert first.status == PageBusinessStatus.CANCELLED
    assert first.error is not None and first.error.code == ErrorCode.CANCELLED
    assert coarse_finished.is_set(), "background coarse task leaked past cancellation"
    assert cache.stats()["entries"] == 0

    should_cancel[0] = False
    second = runner.run_page(graph, raw, pair, data, VersionGuard("a3", 1, 0),
                             matched_ref=top, cancel_token=CancelToken())
    third = runner.run_page(graph, raw, pair, data, VersionGuard("a3", 1, 0),
                            matched_ref=top, cancel_token=CancelToken())
    assert not second.reports[0].cache_hit and third.reports[0].cache_hit


@pytest.mark.parametrize("mask_kw,align_id,use_gpu,layout_dev,mgr_dev,manual,expected", [
    (dict(roma_refine=False), Id.ALIGN_DIRECT_RESIZE, True, "cuda", "cuda", False, False),
    (dict(koharu_layout=False), Id.ALIGN_DIRECT_RESIZE, True, "cuda", "cuda", False, False),
    (dict(roma_refine=True), Id.ALIGN_XFEAT_HOMOGRAPHY, True, "cuda", "cuda", False, False),
    (dict(model_id=Id.MASK_FULL_TOP), Id.ALIGN_DIRECT_RESIZE, True, "cuda", "cuda", False, False),
    (dict(roma_refine=True), Id.ALIGN_DIRECT_RESIZE, False, "cuda", "cuda", False, False),
    (dict(roma_refine=True), Id.ALIGN_DIRECT_RESIZE, True, "cpu", "cuda", False, False),
    (dict(roma_refine=True), Id.ALIGN_DIRECT_RESIZE, True, "cuda", "cpu", False, False),
    (dict(roma_refine=True), Id.ALIGN_DIRECT_RESIZE, True, "cuda", "cuda", False, True),
    (dict(roma_refine=True), Id.ALIGN_DIRECT_RESIZE, True, "cuda", None, False, True),
    (dict(roma_refine=True), Id.ALIGN_DIRECT_RESIZE, True, "cuda", "cpu", True, True),
])
def test_should_overlap_coarse_policy_matrix(mask_kw, align_id, use_gpu, layout_dev, mgr_dev, manual, expected):
    cfg = ConfigV2(
        mask=MaskConfig(**mask_kw, manual_mode=manual),
        align=replace(ConfigV2().align, algorithm_id=align_id),
        resource=replace(ConfigV2().resource, use_gpu_directml=use_gpu),
    )
    layout = SimpleNamespace(requested_device="cpu" if layout_dev == "cpu" else "cuda",
                             actual_device=layout_dev, allow_cpu_fallback=True)
    mgr = SimpleNamespace(requested_device="cpu" if mgr_dev == "cpu" else "cuda",
                          actual_device=mgr_dev, allow_cpu_fallback=True)
    stage = AlignmentEngine(mgr, layout, overlap_coarse=None)
    roma = cfg.mask.koharu_layout and cfg.mask.roma_refine
    assert stage._should_overlap_coarse(StageContext(cfg), manual, roma) is expected


@pytest.mark.parametrize("load_count,expected", [(0, True), (1, False)])
def test_should_overlap_coarse_cold_start_layout(load_count, expected):
    cfg = _ctx(roma_refine=True, manual_mode=False).config
    layout = SimpleNamespace(requested_device="auto", actual_device="cpu",
                             detector_load_count=load_count, allow_cpu_fallback=True)
    mgr = _gpu_manager()
    stage = AlignmentEngine(mgr, layout, overlap_coarse=None)
    assert stage._should_overlap_coarse(StageContext(cfg), False, True) is expected


def test_warp_inplace_inverse_isolated_ordered_strips():
    for shape in ((120, 48), (513, 512)):
        rgb = np.random.default_rng(42).integers(0, 256, (*shape, 3), np.uint8)
        calls = []

        def shift(xy):
            calls.append(int(xy[0, 0, 1]))
            xy[..., 0] += 1
            return xy

        expected = np.full_like(rgb, 255)
        expected[:, :-1] = rgb[:, 1:]
        np.testing.assert_array_equal(sampling.warp(rgb, shape, shift), expected)
        assert calls == list(range(0, shape[0], 48))


def test_projection_preserves_input_precision():
    rng = np.random.default_rng(72)
    xy = rng.uniform(0, 98, (20000, 2)).astype(np.float32)
    m = np.array([[1, .001, .5], [.002, 1, -.1], [.0003, -.0002, 1]], np.float32)
    ref = (xy @ m[:2, :2].T + m[:2, 2]) / (xy @ m[2, :2] + m[2, 2])[:, None]
    np.testing.assert_array_equal(geometry.project(m, xy), ref, strict=True)


def test_overlap_failure_priority_and_strict_coarse_error(monkeypatch):
    def fail_coarse(*args, **kwargs):
        raise EngineError(PipelineStage.ALIGN, ErrorCode.INVALID_SHAPE, "coarse")

    def fail_ctd(*args):
        raise EngineError(PipelineStage.ALIGN, ErrorCode.MISSING_MODEL, "ctd")

    monkeypatch.setattr(engine, "coarse_align", fail_coarse)
    monkeypatch.setattr(engine, "_ctd", fail_ctd)
    for overlap in (False, True):
        with pytest.raises(EngineError) as exc:
            AlignmentEngine(_gpu_manager(), GpuLayout(), overlap_coarse=overlap).run(_inputs(), _ctx())
        assert exc.value.code == ErrorCode.INVALID_SHAPE

    def runtime(*args, **kwargs):
        raise RuntimeError("coarse failed")

    monkeypatch.setattr(engine, "coarse_align", runtime)
    monkeypatch.setattr(engine, "_ctd", lambda m, a, c, t: np.zeros(a.shape[:2], np.uint8))
    layout = GpuLayout()
    layout.allow_cpu_fallback = False
    with pytest.raises(RuntimeError, match="^coarse failed$"):
        AlignmentEngine(_gpu_manager(), layout, overlap_coarse=True).run(_inputs(), _ctx())


def test_overlap_uses_ctd_session_device():
    sessions = [{"model_id": "xfeat.onnx", "actual_device": "cuda"}]
    mgr = SimpleNamespace(requested_device="auto", allow_cpu_fallback=True,
                          diagnostics=lambda: {"sessions": sessions})
    stage = AlignmentEngine(mgr, GpuLayout())
    sessions.append({"model_id": "ctd.onnx", "requested_device": "auto", "actual_device": "cpu"})
    assert not stage._should_overlap_coarse(_ctx(), False, True)
    sessions[-1]["actual_device"] = "cuda"
    assert stage._should_overlap_coarse(_ctx(), False, True)


def test_lazy_coarse_skips_when_roma_succeeds_and_runs_on_roma_off(monkeypatch):
    data = _inputs()
    coarse_calls = []
    real_coarse = engine.coarse_align

    def tracked_coarse(base, top, manager, ctx, **kwargs):
        coarse_calls.append(1)
        return real_coarse(base, top, manager, ctx, **kwargs)

    monkeypatch.setattr(engine, "coarse_align", tracked_coarse)
    monkeypatch.setattr(engine, "_ctd", lambda m, rgb, c, t: np.full(rgb.shape[:2], 15, np.uint8))

    out_roma = AlignmentEngine(None, Layout()).run(data, _ctx(roma_refine=True, koharu_layout=True))
    assert coarse_calls == []
    assert isinstance(out_roma["ctd_backup"][0], engine.DeferredCoarse)
    assert out_roma["report"].details["coarse"]["deferred"] is True
    assert out_roma["report"].details["coarse_ms"] == 0

    out_no_roma = AlignmentEngine(None, Layout()).run(data, _ctx(roma_refine=False, koharu_layout=True))
    assert len(coarse_calls) == 1
    assert isinstance(out_no_roma["ctd_backup"][0], np.ndarray)
    assert not out_no_roma["report"].details["coarse"].get("deferred", False)


def test_lazy_coarse_materializes_on_refine_and_detect_top_fallback(monkeypatch):
    from manga_remake.engines.mask import engine as mask_engine
    from manga_remake.engines.mask.engine import DetectionStage

    data = _inputs()
    coarse_calls = []
    real_coarse = engine.coarse_align

    def tracked_coarse(base, top, manager, ctx, **kwargs):
        coarse_calls.append(1)
        return real_coarse(base, top, manager, ctx, **kwargs)

    monkeypatch.setattr(engine, "coarse_align", tracked_coarse)
    monkeypatch.setattr(mask_engine, "coarse_align", tracked_coarse)
    monkeypatch.setattr(engine, "_ctd", lambda m, rgb, c, t: np.full(rgb.shape[:2], 21, np.uint8))
    monkeypatch.setattr(mask_engine, "predict_prob_map",
                        lambda sess, img, **kw: np.full(img.shape[:2], 88, np.uint8))

    # 1. Refine failure materializes coarse inside AlignmentEngine.
    fail_align_layout = Layout()
    fail_align_layout.get_detector = lambda: (_ for _ in ()).throw(RuntimeError("detector down"))
    fallback_out = AlignmentEngine(None, fail_align_layout).run(data, _ctx(roma_refine=True))
    assert len(coarse_calls) == 1
    assert fallback_out["align_result"].route == "ctd_fallback"
    assert fallback_out["cacheable"] is False

    # 2. Align succeeds lazily, then DetectionStage fails and materializes DeferredCoarse.
    coarse_calls.clear()
    mgr = _gpu_manager()
    align_out = AlignmentEngine(mgr, GpuLayout()).run(data, _ctx(roma_refine=True))
    assert coarse_calls == []
    assert isinstance(align_out["ctd_backup"][0], engine.DeferredCoarse)

    fail_top_layout = GpuLayout()
    fail_top_layout.get_detector = lambda: (_ for _ in ()).throw(RuntimeError("top detect fail"))
    det_out = DetectionStage(mgr, fail_top_layout).run(
        dict(align_result=align_out["align_result"], ctd_backup=align_out["ctd_backup"]), _ctx(roma_refine=True)
    )
    assert len(coarse_calls) == 1
    assert det_out["cacheable"] is False
    expected_coarse = real_coarse(data["base_rgb"], data["top_rgb"], mgr, _ctx(roma_refine=True)).image
    np.testing.assert_array_equal(det_out["detection_failure"][0], expected_coarse)
    np.testing.assert_array_equal(det_out["detection_failure"][1], np.maximum(align_out["ctd_backup"][1], 88))


def test_align_mae_uses_final_valid_region_even_when_coarse_deferred(monkeypatch):
    from manga_remake.domain.errors import WARN_ALIGN_NEEDS_REVIEW

    base = np.full((64, 64, 3), 100, np.uint8)
    top = base.copy()
    aligned = np.full((64, 64, 3), 130, np.uint8)
    valid = np.ones((64, 64), bool)
    # Invalid border with extreme difference should be excluded from MAE.
    valid[:16, :] = False
    aligned[:16, :] = 0

    class ValidAwareLayout(Layout):
        def prepare_alignment(self, base_rgb, top_rgb, raw, opts, prior, native_prior, roma, token):
            return aligned.copy(), valid.copy(), {"mode": "roma"}, 5, "off", prior

    monkeypatch.setattr(engine, "_ctd", lambda m, rgb, c, t: np.zeros(rgb.shape[:2], np.uint8))
    cfg_tight = _ctx(roma_refine=True, koharu_layout=True)
    cfg_tight.config = replace(
        cfg_tight.config,
        align=replace(cfg_tight.config.align, align_review_mae_threshold=28.0),
    )
    out = AlignmentEngine(None, ValidAwareLayout()).run(dict(base_rgb=base, top_rgb=top), cfg_tight)
    report = out["report"]
    assert report.details["coarse"]["deferred"] is True
    assert abs(report.details["mae_after"] - 30.0) < 0.01
    assert abs(report.details["coarse"]["mae_after"] - 30.0) < 0.01
    assert report.details["grade"] == "warning"
    assert WARN_ALIGN_NEEDS_REVIEW in report.warning_codes


def test_align_mae_threshold_has_no_hard_32_cap(monkeypatch):
    from manga_remake.domain.errors import WARN_ALIGN_NEEDS_REVIEW

    base = np.full((64, 64, 3), 100, np.uint8)
    aligned = np.full((64, 64, 3), 136, np.uint8)
    valid = np.ones((64, 64), bool)

    class FixedDiffLayout(Layout):
        def prepare_alignment(self, base_rgb, top_rgb, raw, opts, prior, native_prior, roma, token):
            return aligned.copy(), valid.copy(), {"mode": "roma"}, 4, "off", prior

    monkeypatch.setattr(engine, "_ctd", lambda m, rgb, c, t: np.zeros(rgb.shape[:2], np.uint8))

    ctx_relaxed = _ctx(roma_refine=True, koharu_layout=True)
    ctx_relaxed.config = replace(
        ctx_relaxed.config,
        align=replace(ctx_relaxed.config.align, align_review_mae_threshold=40.0),
    )
    out_ok = AlignmentEngine(None, FixedDiffLayout()).run(dict(base_rgb=base, top_rgb=base), ctx_relaxed)
    assert abs(out_ok["report"].details["mae_after"] - 36.0) < 0.01
    assert out_ok["report"].details["grade"] == "good"
    assert WARN_ALIGN_NEEDS_REVIEW not in out_ok["report"].warning_codes

    ctx_strict = _ctx(roma_refine=True, koharu_layout=True)
    ctx_strict.config = replace(
        ctx_strict.config,
        align=replace(ctx_strict.config.align, align_review_mae_threshold=20.0),
    )
    out_poor = AlignmentEngine(None, FixedDiffLayout()).run(dict(base_rgb=base, top_rgb=base), ctx_strict)
    assert out_poor["report"].details["grade"] == "poor"
    assert WARN_ALIGN_NEEDS_REVIEW in out_poor["report"].warning_codes
