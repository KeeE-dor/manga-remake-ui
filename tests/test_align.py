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
    _assert_patch_pipeline_exact(base_large, top_large, radius=48)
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
