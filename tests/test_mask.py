"""P5 regression under fixed apexD1 detections, enhancement, blending, and mask expansion."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from manga_remake.domain.config import AlgorithmId as Id, ConfigV2, MaskConfig, TopSharpenLevel
from manga_remake.domain.errors import EngineError, ErrorCode, PipelineStage, WARN_MASK_EMPTY
from manga_remake.domain.types import AlignResult, CropRegion, MaskResult, PageRef, VersionGuard
from manga_remake.engines.blend import BlendEngine, apply_manual_mask, blend_soft_alpha
from manga_remake.engines.mask import MaskEngine, build_page_graph
from manga_remake.engines.mask.engine import SelectTop, Sharpen, CleanBounds
from manga_remake.layout.apex_mask import ApexDetection, adjust_mask_pixels
from manga_remake.pipeline import BoundedMemoryCache, SerialPipelineRunner, StageContext


def _make_scene(changed: bool = True):
    h, w = 160, 180
    base = np.full((h, w, 3), 255, dtype=np.uint8)
    top = np.full((h, w, 3), 255, dtype=np.uint8)
    # Unchanged text block
    base[20:48, 20:50] = 20
    top[20:48, 20:50] = 20
    det_b = ApexDetection(
        norm_mask=np.zeros((h, w), dtype=bool),
        extra_mask=np.zeros((h, w), dtype=bool),
        kept_boxes=np.array([[18, 18, 52, 50]], dtype=np.float32),
        kept_kinds=np.array([0], dtype=np.int64),
    )
    det_b.norm_mask[20:48, 20:50] = True
    det_p = ApexDetection(
        norm_mask=np.zeros((h, w), dtype=bool),
        extra_mask=np.zeros((h, w), dtype=bool),
        kept_boxes=np.array([[18, 18, 52, 50]], dtype=np.float32),
        kept_kinds=np.array([0], dtype=np.int64),
    )
    det_p.norm_mask[20:48, 20:50] = True
    if changed:
        base[24:50, 100:136] = 15
        top[90:118, 100:136] = 15
        det_b.norm_mask[24:50, 100:136] = True
        det_p.norm_mask[90:118, 100:136] = True
        det_b = ApexDetection(
            norm_mask=det_b.norm_mask,
            extra_mask=det_b.extra_mask,
            kept_boxes=np.array([[18, 18, 52, 50], [96, 20, 140, 54]], dtype=np.float32),
            kept_kinds=np.array([0, 0], dtype=np.int64),
        )
        det_p = ApexDetection(
            norm_mask=det_p.norm_mask,
            extra_mask=det_p.extra_mask,
            kept_boxes=np.array([[18, 18, 52, 50], [96, 86, 140, 122]], dtype=np.float32),
            kept_kinds=np.array([0, 0], dtype=np.int64),
        )
    valid = np.ones((h, w), dtype=bool)
    return base, top, det_b, det_p, valid


def _fixed(base, top, det_b, det_p, valid, route="identity"):
    aligned = AlignResult(top, valid, "base_to_top_sampling", route)
    return dict(base_rgb=base, raw_layout=det_b, translated=det_p, align_result=aligned)


def _render(data, cfg):
    ctx = StageContext(cfg)
    state = dict(data)
    for stage in (MaskEngine(), SelectTop(), Sharpen(), CleanBounds(), BlendEngine()):
        state.update(stage.run(state, ctx))
    return state


@pytest.mark.parametrize(
    "mode,manual",
    [
        (Id.MASK_BLANK_PROJECT, False),
        (Id.MASK_APEX_D1, True),
        (Id.MASK_FULL_TOP, False),
        (Id.MASK_APEX_D1, False),
    ],
)
def test_explicit_modes_and_empty(mode, manual):
    base, top, det_b, det_p, valid = _make_scene(changed=False)
    cfg = ConfigV2(mask=MaskConfig(model_id=mode, manual_mode=manual, roma_refine=False))
    data = _fixed(base, top, det_b, det_p, valid, "align_only" if manual or mode == Id.MASK_BLANK_PROJECT else "identity")
    full = mode == Id.MASK_FULL_TOP
    if full:
        data["align_result"] = replace(data["align_result"], aligned_top=255 - top, route="full_top")
    state = _render(data, cfg)
    np.testing.assert_array_equal(state["layers"].flattened, 255 - top if full else base)
    auto = mode == Id.MASK_APEX_D1 and not manual
    assert (state["layers"].mask is None) == full
    if not full:
        assert not state["layers"].mask.any()
    assert (WARN_MASK_EMPTY in state["report"].warning_codes) == auto
    assert (state["mask_result"].text_mask is None) == (not auto)
    assert state["layers"].review_text is None


def _runner(base, top, valid, detections, roma=True):
    from manga_remake.engines.match import MatchEngine

    detector = SimpleNamespace(
        detect_detail=Mock(side_effect=detections),
        predict_crop_detail=Mock(return_value=(np.zeros((10, 10), bool), np.zeros((10, 10), bool))),
        device="cpu",
    )
    prepare = Mock(return_value=(top.copy(), valid, {"mode": "identity"}, 0, "off"))
    layout = SimpleNamespace(
        requested_device="cpu",
        actual_device="cpu",
        allow_cpu_fallback=True,
        get_apex_detector=lambda: detector,
        prepare_components=prepare,
    )
    graph = build_page_graph(None, layout)
    runner = SerialPipelineRunner(ConfigV2(mask=MaskConfig(roma_refine=roma)), cache=BoundedMemoryCache())
    raw, top_ref = [PageRef(key, "1.jpg", "1", key, CropRegion.FULL) for key in ("raw", "top")]
    matcher = MatchEngine(None, strategy="order")
    matcher.run = Mock(wraps=matcher.run)
    decisions, _ = runner.run_batch_match([raw], [top_ref], matcher)
    inputs = dict(base_rgb=base, top_rgb=top)

    def run(expand_px=0, sharpen=TopSharpenLevel.OFF):
        cfg = runner.config
        runner.config = replace(
            cfg,
            mask=replace(cfg.mask, mask_expand_px=expand_px),
            align=replace(cfg.align, top_sharpen=sharpen),
        )
        result = runner.run_page(graph, raw, decisions[0], inputs, VersionGuard("p5", 1, 0), matched_ref=top_ref)
        assert decisions[0].matched_page == top_ref.page_id
        return result

    return run, matcher.run, prepare, detector.detect_detail


def test_switch_reuses_match_roma_and_detections():
    base, top, det_b, det_p, valid = _make_scene(changed=True)
    run, match, prepare, detect = _runner(base, top, valid, [det_b, det_p])
    first = run(0)
    second = run(3)
    sharp = run(3, TopSharpenLevel.STRONG)
    again = run(0)
    assert match.call_count == prepare.call_count == 1 and detect.call_count == 2
    assert prepare.call_args.args[4] is True
    assert [r.cache_hit for r in second.reports] == [True, True, False, False, False, False, False]
    assert [r.cache_hit for r in sharp.reports] == [True, True, True, False, False, False, False]
    assert [r.cache_hit for r in again.reports] == [True, True, True, False, False, True, True]
    assert not np.array_equal(first.layers.mask, second.layers.mask)
    np.testing.assert_array_equal(first.layers.flattened, again.layers.flattened)
    np.testing.assert_array_equal(top, detect.call_args.args[0])
    assert not again.layers.mask.flags.writeable


def test_cancelled_detection_does_not_downgrade():
    base, top, det_b, _, valid = _make_scene(changed=True)
    failure = EngineError(PipelineStage.SEGMENT, ErrorCode.CANCELLED, "cancel")
    run, _, _, _ = _runner(base, top, valid, [det_b, failure])
    result = run(0)
    assert result.error.code == ErrorCode.CANCELLED and result.layers is None


def test_switch_recomputes_oob_fill_without_changing_aligned_top():
    base, top, det_b, det_p, valid = _make_scene(changed=True)
    valid[:6, :] = False
    data = _fixed(base, top, det_b, det_p, valid)
    original = top.copy()
    shape = base.shape[:2]
    base[1, 1] = 10
    for enabled in (True, False, True):
        alpha = np.zeros(shape, np.uint8)
        if enabled:
            alpha[1, 1] = 255
        data["mask_result"] = MaskResult(alpha, alpha, alpha, "apex_d1+zoom", shape)
        result = dict(data)
        ctx = StageContext(ConfigV2())
        for stage in (SelectTop(), Sharpen(), CleanBounds()):
            result.update(stage.run(result, ctx))
        assert result["processed_top"][1, 1, 0] == (255 if enabled else 10)
    np.testing.assert_array_equal(original, data["align_result"].aligned_top)


@pytest.mark.parametrize("level", list(TopSharpenLevel))
def test_sharpen_then_clean_follows_reference(level):
    from manga_remake.layout.enhance import _apply_top_sharpen, _clean_oob_pixels

    base, top, det_b, det_p, valid = _make_scene(changed=True)
    valid[:8, :] = False
    cfg = ConfigV2(align=replace(ConfigV2().align, top_sharpen=level))
    state = _render(_fixed(base, top, det_b, det_p, valid), cfg)
    mask_result = state["mask_result"]
    layers = state["layers"]
    expected_top = _clean_oob_pixels(
        base,
        _apply_top_sharpen(top, level),
        valid,
        mask_result.coverage_mask,
    )
    np.testing.assert_array_equal(layers.top, expected_top)
    np.testing.assert_array_equal(layers.flattened, blend_soft_alpha(base, layers.top, layers.mask))
    assert set(np.unique(layers.mask)) <= {0, 255}
    assert layers.mask.any()
    assert not mask_result.oob_mask[valid].any()


def test_blend_soft_alpha_rounding_bounds_and_manual_mask():
    from manga_remake.domain.types import PageLayers

    alpha = np.arange(256, dtype=np.uint8)[None, :]
    base = np.full((1, 256, 3), [0, 100, 255], np.uint8)
    top = np.full_like(base, [255, 200, 0])
    expected = [
        [[(x * (255 - a) + y * a + 127) // 255 for x, y in ((0, 255), (100, 200), (255, 0))] for a in range(256)]
    ]
    np.testing.assert_array_equal(blend_soft_alpha(base, top, alpha), expected)

    b4 = np.full((4, 4, 3), [0, 100, 200], np.uint8)
    t3 = np.full((3, 2, 3), [255, 200, 0], np.uint8)
    m2 = np.full((2, 3), 128, np.uint8)
    m2[0, :2] = 0, 255
    out = blend_soft_alpha(b4, t3, m2)
    assert out[0, 0].tolist() == [0, 100, 200] and out[0, 1].tolist() == [255, 200, 0]
    np.testing.assert_array_equal(out[2:], b4[2:])
    with pytest.raises(EngineError):
        blend_soft_alpha(b4, t3, m2.astype(float))

    old = PageLayers(np.zeros((1, 6, 3), np.uint8), np.full((1, 6, 3), 255, np.uint8), np.zeros((1, 6), np.uint8))
    soft = np.array([[0, 1, 127, 128, 254, 255]], np.uint8)
    edited = apply_manual_mask(old, soft)
    np.testing.assert_array_equal(edited.flattened[..., 0], soft)
    soft.fill(0)
    assert edited.edit_version == 1 and edited.mask[0, 2] == 127 and old.edit_version == 0
    with pytest.raises(EngineError):
        BlendEngine().run(
            dict(
                base_rgb=b4[:2, :2],
                processed_top=255 - b4[:2, :2],
                mask_result=MaskResult(None, None, None, "auto", (2, 2)),
            ),
            StageContext(ConfigV2()),
        )


@pytest.mark.parametrize("pixels", [-64, -3, 0, 3, 64])
def test_mask_pixel_preset_and_cache_roundtrip(pixels):
    from manga_remake.domain.config import load_config_dict
    from manga_remake.pipeline.cache import align_params_fingerprint, mask_params_fingerprint
    from manga_remake.pipeline.plan import apply_preset, export_preset
    from manga_remake.storage.files import config_dict

    cfg = ConfigV2()
    changed = replace(cfg, mask=replace(cfg.mask, mask_expand_px=pixels))
    assert load_config_dict(config_dict(changed)).mask.mask_expand_px == pixels
    restored = apply_preset(cfg, export_preset(changed, include_params=True))
    assert restored.mask == changed.mask
    assert align_params_fingerprint(restored) == align_params_fingerprint(cfg)
    assert (mask_params_fingerprint(restored) == mask_params_fingerprint(cfg)) == (pixels == 0)


def test_mask_expand_px_morphology_and_config():
    from manga_remake.domain.config import load_config_dict
    from manga_remake.layout.apex_mask import compose_apex_result

    mask = np.zeros((31, 31), np.uint8)
    mask[10:21, 10:21] = 255
    valid = np.ones(mask.shape, bool)
    assert adjust_mask_pixels(mask, 0, valid) is mask
    grow = adjust_mask_pixels(mask, 3, valid)
    shrink = adjust_mask_pixels(mask, -3, valid)
    assert np.count_nonzero(grow) > np.count_nonzero(mask) > np.count_nonzero(shrink)
    assert grow[7, 15] == 255 and grow[6, 15] == 0
    assert shrink[13, 15] == 255 and shrink[12, 15] == 0
    assert not adjust_mask_pixels(mask, -16, valid).any()
    valid[:, :10] = False
    assert not adjust_mask_pixels(mask, 3, valid)[:, :10].any()

    for bad in (True, 1.5, "3", -65, 65):
        with pytest.raises(EngineError):
            load_config_dict({"version": 2, "mask": {"mask_expand_px": bad}})

    base, top, det_b, det_p, valid_s = _make_scene(changed=True)
    old = compose_apex_result(base, top, det_b, det_p, valid_bounds=valid_s, zoom_recheck=False)[0]
    small = compose_apex_result(base, top, det_b, det_p, valid_bounds=valid_s, zoom_recheck=False, mask_expand_px=-3)[0]
    big = compose_apex_result(base, top, det_b, det_p, valid_bounds=valid_s, zoom_recheck=False, mask_expand_px=3)[0]
    assert np.count_nonzero(small) < np.count_nonzero(old) < np.count_nonzero(big)
