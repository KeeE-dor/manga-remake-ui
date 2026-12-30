"""P5 regression under fixed detections and priors."""
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from manga_remake.domain.config import (AlgorithmId as Id, ConfigV2, MaskConfig, MaskCoverageMode,
                                        MaskExpandLevel, TopSharpenLevel)
from manga_remake.domain.errors import EngineError, ErrorCode, WARN_MASK_EMPTY
from manga_remake.domain.types import AlignResult, PageRef, VersionGuard, CropRegion
from manga_remake.engines.align import engine
from manga_remake.engines.mask import MaskEngine, EnhancementStage, build_page_graph
from manga_remake.engines.blend import BlendEngine
from manga_remake.pipeline import BoundedMemoryCache, SerialPipelineRunner, StageContext
from tools.reference.synthetic_gen import build_grayscale_matrix_cases, build_synthetic_scenarios


@pytest.fixture(scope="module")
def legacy():
    from tools.reference.khl_capture import _legacy_scripts_path
    root = Path(os.environ.get("MANGA_RS_ROOT", Path(__file__).resolve().parents[2] / "manga-remake-rs"))
    with _legacy_scripts_path(root):
        import koharu_layout
    return koharu_layout


def fixed(sample, route="identity"):
    valid = getattr(sample, "valid_bounds", np.ones(sample.base.shape[:2], bool))
    aligned = AlignResult(sample.top, valid, "base_to_top_sampling", route, warped_prior=sample.prior)
    return dict(base_rgb=sample.base, raw_layout=sample.raw_objs, translated=sample.top_objs,
                align_result=aligned, detection_failure=None)


def render(data, cfg):
    ctx = StageContext(cfg)
    state = dict(data)
    for stage in (MaskEngine(), EnhancementStage(), BlendEngine()):
        state.update(stage.run(state, ctx))
    return state


@pytest.mark.parametrize("case", build_grayscale_matrix_cases(),
                         ids=lambda c: f"{c.group}-{c.gray}-{c.source}-{c.mode_name}")
def test_gray_room_paper_is_not_changed_ink(case, legacy):
    cfg = ConfigV2(mask=MaskConfig(mask_coverage=MaskCoverageMode(case.mode)))
    state = render(fixed(case), cfg)
    mask = state["mask_result"].coverage_mask
    if case.group == "core":
        assert not mask[case.blank_paper_slice].any()
        assert mask[case.glyph_mask].all()
        assert mask[case.top_glyph_slice].all()
    else:
        reference, _ = legacy.compose(case.base, case.top, case.raw_objs, case.top_objs, case.prior,
                                         valid_bounds=np.ones(mask.shape, bool), mask_coverage=case.mode)
        np.testing.assert_array_equal(mask, (reference >= 128).astype(np.uint8) * 255)
    assert set(np.unique(mask)) <= {0, 255}


@pytest.mark.parametrize("mode", list(MaskCoverageMode))
@pytest.mark.parametrize("expand", list(MaskExpandLevel))
def test_fixed_coverage(mode, expand):
    sample = build_synthetic_scenarios()["text_shift"]
    result = render(fixed(sample), ConfigV2(mask=MaskConfig(mask_coverage=mode, mask_expand=expand)))
    assert result["layers"].mask.any()
    assert result["mask_result"].text_mask.any()
    assert not result["mask_result"].oob_mask.any()
    assert np.any(result["layers"].flattened != sample.base)


@pytest.mark.parametrize("mode,manual", [(Id.MASK_BLANK_PROJECT, False),
                                         (Id.MASK_HYBRID_TEXT_BUBBLE, True),
                                         (Id.MASK_FULL_TOP, False), (Id.MASK_HYBRID_TEXT_BUBBLE, False)])
def test_explicit_modes_and_empty(mode, manual):
    sample = build_synthetic_scenarios()["unchanged"]
    cfg = ConfigV2(mask=MaskConfig(model_id=mode, manual_mode=manual, roma_refine=False))
    data = fixed(sample, "align_only" if manual or mode == Id.MASK_BLANK_PROJECT else "identity")
    full = mode == Id.MASK_FULL_TOP
    if full:
        data["align_result"] = replace(data["align_result"], aligned_top=255-sample.top, route="full_top")
    state = render(data, cfg)
    np.testing.assert_array_equal(state["layers"].flattened, 255-sample.top if full else sample.base)
    auto = mode == Id.MASK_HYBRID_TEXT_BUBBLE and not manual
    assert (state["layers"].mask is None) == full
    if not full:
        assert not state["layers"].mask.any()
    assert (WARN_MASK_EMPTY in state["report"].warning_codes) == auto
    assert (state["mask_result"].text_mask is None) == (not auto)
    assert state["layers"].review_text is None


def test_ctd_fallback_dilation_threshold_and_no_full_replacement():
    sample = build_synthetic_scenarios()["unchanged"]
    sample.prior[0, 0], sample.prior[30, 30] = 128, 127
    data = fixed(sample, "ctd_fallback")
    out = render(data, ConfigV2())
    assert (out["layers"].mask[:6, :6] == 255).all()
    assert np.count_nonzero(out["layers"].mask) == 36
    assert out["mask_result"].report.warning_codes == ("segment.koharu_fallback_ctd",)
    data["align_result"] = replace(data["align_result"], warped_prior=None)
    with pytest.raises(EngineError) as exc:
        render(data, ConfigV2())
    assert exc.value.code == ErrorCode.MISSING_MODEL


def _runner(monkeypatch, sample, detections, roma=True):
    from manga_remake.engines.match import MatchEngine

    detector = SimpleNamespace(detect=Mock(side_effect=detections), device="cpu")
    prepare = Mock(return_value=(sample.top.copy(), sample.valid_bounds, {"mode": "identity"},
                                 0, "off", sample.prior))
    layout = SimpleNamespace(requested_device="cpu", actual_device="cpu", allow_cpu_fallback=True,
                             get_detector=lambda: detector, prepare_alignment=prepare)
    monkeypatch.setattr(engine, "_ctd", lambda *_: sample.prior)
    graph = build_page_graph(None, layout)
    runner = SerialPipelineRunner(ConfigV2(mask=MaskConfig(roma_refine=roma)), cache=BoundedMemoryCache())
    raw, top = [PageRef(key, "1.jpg", "1", key, CropRegion.FULL) for key in ("raw", "top")]
    matcher = MatchEngine(None, strategy="order")
    matcher.run = Mock(wraps=matcher.run)
    decisions, _ = runner.run_batch_match([raw], [top], matcher)
    inputs = dict(base_rgb=sample.base, top_rgb=sample.top)

    def run(mode, sharpen=TopSharpenLevel.OFF):
        cfg = runner.config
        runner.config = replace(cfg, mask=replace(cfg.mask, mask_coverage=mode),
                                align=replace(cfg.align, top_sharpen=sharpen))
        result = runner.run_page(graph, raw, decisions[0], inputs, VersionGuard("p5", 1, 0), matched_ref=top)
        assert decisions[0].matched_page == top.page_id
        return result
    return run, matcher.run, prepare, detector.detect


def test_switch_reuses_match_roma_and_detections(monkeypatch):
    sample = build_synthetic_scenarios()["text_shift"]
    run, match, prepare, detect = _runner(monkeypatch, sample, [sample.raw_objs, sample.top_objs])
    first = run(MaskCoverageMode.TEXT_ONLY)
    second = run(MaskCoverageMode.PLAIN_BUBBLE)
    sharp = run(MaskCoverageMode.PLAIN_BUBBLE, TopSharpenLevel.STRONG)
    again = run(MaskCoverageMode.TEXT_ONLY)
    assert match.call_count == prepare.call_count == 1 and detect.call_count == 2
    assert prepare.call_args.args[6] is True
    assert [r.cache_hit for r in second.reports] == [True, True, False, False, False, False, False]
    assert [r.cache_hit for r in sharp.reports] == [True, True, True, False, False, False, False]
    assert [r.cache_hit for r in again.reports] == [True, True, True, False, False, True, True]
    assert not np.array_equal(first.layers.mask, second.layers.mask)
    np.testing.assert_array_equal(first.layers.flattened, again.layers.flattened)
    np.testing.assert_array_equal(sample.top, detect.call_args.args[0])
    assert not again.layers.mask.flags.writeable


def test_transient_top_failure_never_poison_downstream(monkeypatch):
    sample = build_synthetic_scenarios()["text_shift"]
    run, _, prepare, detect = _runner(monkeypatch, sample, [sample.raw_objs, RuntimeError(), sample.top_objs], False)
    failed = run(MaskCoverageMode.TEXT_ONLY)
    assert "segment.koharu_fallback_ctd" in failed.warnings
    assert not failed.layers.mask.any()
    recovered = run(MaskCoverageMode.TEXT_ONLY)
    assert recovered.layers.mask.any()
    assert recovered.reports[0].cache_hit and not any(r.cache_hit for r in recovered.reports[1:])
    assert prepare.call_count == 1 and detect.call_count == 3
    assert [r.cache_hit for r in run(MaskCoverageMode.TEXT_ONLY).reports] == [True, True, True, False, False, True, True]


def test_cancelled_detection_does_not_downgrade(monkeypatch):
    from manga_remake.domain.errors import PipelineStage
    sample = build_synthetic_scenarios()["text_shift"]
    failure = EngineError(PipelineStage.SEGMENT, ErrorCode.CANCELLED, "cancel")
    run, _, _, _ = _runner(monkeypatch, sample, [sample.raw_objs, failure])
    result = run(MaskCoverageMode.TEXT_ONLY)
    assert result.error.code == ErrorCode.CANCELLED and result.layers is None


def test_switch_recomputes_oob_fill_without_changing_aligned_top():
    from manga_remake.domain.types import MaskResult

    sample = build_synthetic_scenarios()["cropped_border"]
    data = fixed(sample)
    original = sample.top.copy()
    shape = sample.prior.shape
    sample.base[1, 1] = 10
    for enabled in (True, False, True):
        alpha = np.zeros(shape, np.uint8)
        if enabled:
            alpha[1, 1] = 255
        data["mask_result"] = MaskResult(alpha, alpha, alpha, "koharu_highres+hybrid", shape)
        result = EnhancementStage().run(data, StageContext(ConfigV2()))
        assert result["processed_top"][1, 1, 0] == (255 if enabled else 10)
    np.testing.assert_array_equal(original, data["align_result"].aligned_top)


def test_automatic_threshold_and_invalid_prior():
    sample = build_synthetic_scenarios()["unchanged"]
    sample.prior[4, :4] = [127, 128, 254, 255]
    sample.valid_bounds[4, 3] = False
    out = render(fixed(sample), ConfigV2())
    assert out["layers"].mask[4, :4].tolist() == [0, 255, 255, 0]


def test_native_detection_failure_uses_coarse_prior_and_pixels(monkeypatch):
    from manga_remake.engines.mask import DetectionStage
    from manga_remake.engines.mask import engine as masking

    sample = build_synthetic_scenarios()["text_shift"]
    data = fixed(sample)
    coarse = np.full_like(sample.top, 89)
    prior = np.zeros_like(sample.prior)
    prior[7, 7] = 128
    data["ctd_backup"] = coarse, prior
    other = np.zeros_like(prior)
    other[50, 50] = 192
    predict = Mock(return_value=other)
    monkeypatch.setattr(masking, "predict_prob_map", predict)
    detector = SimpleNamespace(detect=Mock(side_effect=RuntimeError()))
    layout = SimpleNamespace(get_detector=lambda: detector, requested_device="cpu", allow_cpu_fallback=True)
    data.update(DetectionStage(Mock(), layout).run(data, StageContext(ConfigV2())))
    result = render(data, ConfigV2())
    assert predict.call_count == 1 and predict.call_args.args[1] is coarse
    assert result["layers"].mask[7, 7] == result["layers"].mask[50, 50] == 255
    np.testing.assert_array_equal(result["layers"].top, coarse)
    assert not sample.prior.any()


@pytest.mark.parametrize("level", list(TopSharpenLevel))
def test_sharpen_then_clean_follows_reference(level, legacy):
    from tools.reference.mask_checks import compare_case

    sample = build_synthetic_scenarios()["cropped_border"]
    cfg = ConfigV2(align=replace(ConfigV2().align, top_sharpen=level))
    metrics = compare_case(legacy, fixed(sample), cfg, {"valid": sample.valid_bounds})
    assert metrics["passed"]
