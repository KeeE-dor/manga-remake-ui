"""Offline unit tests for A0 performance benchmark and strict comparator."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import numpy as np
import pytest

from manga_remake.domain.config import ConfigV2, MaskCoverageMode
from manga_remake.domain.errors import PipelineStage
from manga_remake.domain.types import (
    AlignResult,
    MaskResult,
    PageBusinessStatus,
    PageLayers,
    PageOutcome,
    StageReport,
    VersionGuard,
)
from manga_remake.engines.align import coarse, geometry, patch, sampling
from tools.reference import perf_algorithm as pa
from tools.reference.verify_matrix import check_reference


def _base_bundle() -> dict:
    h, w = 16, 16
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[4:12, 4:12] = 255
    valid = np.ones((h, w), dtype=bool)
    return {
        "aligned_top": rgb.copy(),
        "valid_mask": valid.copy(),
        "warped_prior": mask.copy(),
        "coverage_mask": mask.copy(),
        "text_mask": mask.copy(),
        "oob_mask": np.zeros((h, w), dtype=np.uint8),
        "flattened": rgb.copy(),
        "pair_status": "completed",
        "locked": True,
        "actual_algorithm": "align.direct_resize",
        "coarse_route": "align.direct_resize",
        "valid_stats": {"valid_px": h * w, "in_bounds_pct": 100.0},
        "inliers": [1, 3, 5, 7],
        "needs_review": False,
        "warning_codes": ["align.minor_warn"],
        "error_kind": None,
        "reports": [
            StageReport(None, PipelineStage.ALIGN, "a", "a", "cpu", 1.0, cache_hit=False),
            StageReport(None, PipelineStage.SEGMENT, "s", "s", "cpu", 1.0, cache_hit=False),
            StageReport(None, PipelineStage.SEGMENT, "m", "m", "cpu", 1.0, cache_hit=False),
            StageReport(None, PipelineStage.ENHANCE, "e", "e", "cpu", 1.0, cache_hit=False),
            StageReport(None, PipelineStage.BLEND, "b", "b", "cpu", 1.0, cache_hit=False),
        ],
    }


def test_compare_arrays_single_pixel_single_channel_plus_one() -> None:
    expected = np.full((8, 8, 3), 50, dtype=np.uint8)
    actual = expected.copy()
    actual[3, 5, 1] = 51
    res = pa.compare_arrays(expected, actual, name="flattened", is_rgb=True)
    assert not res["passed"]
    assert res["diff_px"] == 1
    assert res["max_abs_diff"] == 1
    assert res["mismatch_kind"] == "pixel_diff"


def test_compare_arrays_swapped_diff_positions_have_distinct_fingerprints() -> None:
    base = np.zeros((8, 8), dtype=np.uint8)
    cand_a = base.copy()
    cand_b = base.copy()
    cand_a[0, 0] = 1
    cand_b[0, 1] = 1
    res_a = pa.compare_arrays(base, cand_a, name="coverage_mask")
    res_b = pa.compare_arrays(base, cand_b, name="coverage_mask")
    assert not res_a["passed"] and not res_b["passed"]
    assert res_a["diff_px"] == res_b["diff_px"] == 1
    assert res_a["diff_pos_sha16"] != res_b["diff_pos_sha16"]
    assert res_a["actual_sha256"] != res_b["actual_sha256"]


def test_compare_arrays_distinguishes_none_and_empty_array() -> None:
    empty = np.empty((0, 0), dtype=np.uint8)
    res_none_vs_empty = pa.compare_arrays(None, empty, name="warped_prior")
    assert not res_none_vs_empty["passed"]
    assert res_none_vs_empty["mismatch_kind"] == "none_vs_array"
    res_both_empty = pa.compare_arrays(empty, empty.copy(), name="warped_prior")
    assert res_both_empty["passed"]
    res_both_none = pa.compare_arrays(None, None, name="warped_prior")
    assert res_both_none["passed"]


def test_compare_arrays_rgb_multi_channel_same_pixel_counts_as_one() -> None:
    expected = np.full((6, 6, 3), 10, dtype=np.uint8)
    actual = expected.copy()
    actual[2, 2, :] = [11, 20, 35]
    res = pa.compare_arrays(expected, actual, name="aligned_top", is_rgb=True)
    assert not res["passed"]
    assert res["diff_px"] == 1
    assert res["max_abs_diff"] == 25


@pytest.mark.parametrize(
    "field_name,new_value",
    [
        ("coarse_route", "align.xfeat_homography"),
        ("warning_codes", ["align.other_warn"]),
        ("needs_review", True),
        ("inliers", [1, 5, 3, 7]),
        ("error_kind", "external_tool_failed"),
    ],
)
def test_compare_render_results_catches_semantic_mismatches(field_name: str, new_value: object) -> None:
    exp = _base_bundle()
    act = _base_bundle()
    act[field_name] = new_value
    res = pa.compare_render_results(exp, act, page_id="target_005")
    assert not res["passed"]
    assert res["first_failure"] is not None
    assert res["first_failure"]["page_id"] == "target_005"
    assert res["first_failure"]["field"] == field_name


def test_sanitize_report_blocks_paths_and_raw_filenames() -> None:
    clean = {"page_id": "target_005", "branch_path": "align.direct_resize", "p50_ms": 12.5}
    assert pa.sanitize_report(clean) == clean

    bad_payloads = [
        {"path": r"D:\manga-remake\page.png"},
        {"note": "loaded from 测试图集"},
        {"posix": "/home/user/manga/raw"},
        {"file": "005.png"},
    ]
    for bad in bad_payloads:
        with pytest.raises(pa.SanitizationError):
            pa.sanitize_report(bad)


def test_validate_effective_render_blocks_cache_hit_skip_and_full_top() -> None:
    good = _base_bundle()
    assert pa.validate_effective_render(good, expected_mode=MaskCoverageMode.TEXT_ONLY, expect_all_miss=True)["passed"]

    hit_bundle = _base_bundle()
    hit_bundle["reports"][2] = StageReport(None, PipelineStage.SEGMENT, "m", "m", "cpu", 0.0, cache_hit=True)
    res_hit = pa.validate_effective_render(hit_bundle, expected_mode=MaskCoverageMode.TEXT_ONLY, expect_all_miss=True)
    assert not res_hit["passed"]
    assert any("unexpected_cache_hit" in r for r in res_hit["reasons"])

    skipped = _base_bundle()
    skipped["pair_status"] = "excluded"
    assert not pa.validate_effective_render(skipped, expected_mode=MaskCoverageMode.TEXT_ONLY)["passed"]

    full_top_none = _base_bundle()
    full_top_none["coverage_mask"] = None
    assert not pa.validate_effective_render(full_top_none, expected_mode=MaskCoverageMode.PLAIN_BUBBLE)["passed"]
    assert pa.validate_effective_render(
        full_top_none, expected_mode=MaskCoverageMode.PLAIN_BUBBLE, allow_full_top=True
    )["passed"]


def test_synthetic_micro_self_drift_and_stats_math() -> None:
    drift = pa.run_self_drift_check(repeats=3)
    assert drift["deterministic_kernels_passed"]
    assert len(drift["comparisons"]) == 2
    assert all(c["passed"] for c in drift["comparisons"])

    micro = pa.run_micro_benchmarks(iters=2, highres_shape=(128, 128), patch_shape=(420, 420))
    assert micro["a1_sampling_highres"]["sampling_warp_fill_none"]["n"] == 2
    diag = micro["a2_patch_matching"]["patch_matches_breakdown"]
    assert diag["valid_anchors"] > 0 and diag["coarse_candidates"] > 0 and diag["fine_matches"] >= 12
    assert micro["a5_and_io"]["mask_compose_text_only"]["n"] == 2

    stats = pa.compute_stats([10.0, 20.0, 30.0, 40.0, 50.0])
    assert stats["n"] == 5
    assert stats["p50_ms"] == 30.0
    assert stats["p95_ms"] == pytest.approx(48.0)
    assert pa.compute_speedup_ratio(100.0, 75.0) == pytest.approx(0.25)


def test_force_recompute_restores_state_on_exception() -> None:
    @dataclass
    class _FakeRunner:
        recompute: str | None = "mask.coverage"

    class _FakeWorkspace:
        def __init__(self) -> None:
            self.runner = _FakeRunner()

        def render_inputs(self, pair, token, inputs):
            assert self.runner.recompute == "align.geometry"
            raise RuntimeError("injected render failure")

        def render(self, pair, token):
            raise AssertionError("unexpected render call")

    work = _FakeWorkspace()
    with pytest.raises(RuntimeError, match="injected render failure"):
        pa.force_recompute_render(work, None, {"base_rgb": np.zeros((4, 4, 3), np.uint8)})  # type: ignore[arg-type]
    assert work.runner.recompute == "mask.coverage"


def test_five_stages_distinct_with_coarse_metrics_and_seven_uncached_arrays() -> None:
    bundle = _base_bundle()
    bundle["reports"][0] = StageReport(
        None,
        PipelineStage.ALIGN,
        "align.direct_resize",
        "align.direct_resize+patch_homography",
        "cpu",
        12.5,
        cache_hit=False,
        details={"coarse": {"mae_after": 3.25}, "coarse_ms": 8.0},
    )
    digest = pa.digest_render_result(bundle)
    stage_ids = [s["stage_id"] for s in digest["stages"]]
    assert stage_ids == [
        "align.geometry",
        "mask.detect_top",
        "mask.coverage",
        "enhance.top",
        "blend.soft_alpha",
    ]
    assert digest["stages"][0]["coarse"] == {
        "mae_after": 3.25,
        "route": "align.direct_resize+patch_homography",
        "coarse_ms": 8.0,
    }

    sample = pa.build_synthetic_benchmark_samples(include_large=False)[0]
    h, w = sample.base_rgb.shape[:2]
    valid_mask = np.ones((h, w), dtype=bool)
    warped_prior = np.zeros((h, w), dtype=np.uint8)
    warped_prior[2:10, 2:10] = 255
    cov_mask = np.zeros((h, w), dtype=np.uint8)
    cov_mask[4:12, 4:12] = 255
    text_mask = cov_mask.copy()
    oob_mask = np.zeros((h, w), dtype=np.uint8)

    class _FakeHotRunner:
        def __init__(self) -> None:
            self.config = ConfigV2()
            self.recompute: str | None = None

        def _run_stage(self, outputs, report):
            return outputs, report, "key"

    class _FakeHotWorkspace:
        def __init__(self) -> None:
            self.runner = _FakeHotRunner()
            self.graph = None
            self.layout = None

        def render_inputs(self, pair, token, inputs):
            pid = pair.raw.page_id
            reps = (
                StageReport(pid, PipelineStage.ALIGN, "a", "align.direct_resize", "cpu", 5.0, details={"coarse": {"mae_after": 1.5}, "coarse_ms": 4.0}),
                StageReport(pid, PipelineStage.SEGMENT, "s", "detect_top", "cpu", 3.0),
                StageReport(pid, PipelineStage.SEGMENT, "m", "koharu_highres+hybrid", "cpu", 2.0),
                StageReport(pid, PipelineStage.ENHANCE, "e", "sharpen_clean_oob", "cpu", 1.0),
                StageReport(pid, PipelineStage.BLEND, "b", "blend.soft_alpha", "cpu", 1.0),
            )
            align_res = AlignResult(sample.top_rgb, valid_mask, "base_to_top_sampling", "identity", warped_prior=warped_prior, report=reps[0])
            mask_res = MaskResult(cov_mask, text_mask, oob_mask, "koharu_highres+hybrid", (h, w), reps[2])
            self.runner._run_stage({"align_result": align_res}, reps[0])
            self.runner._run_stage({"mask_result": mask_res}, reps[2])
            layers = PageLayers(sample.base_rgb, sample.top_rgb, cov_mask, text_mask, sample.base_rgb.copy(), reps)
            return PageOutcome(pid, PageBusinessStatus.COMPLETED, VersionGuard("render", 1, 0), reps, layers=layers)

    res = pa._run_hot_config(
        _FakeHotWorkspace(),  # type: ignore[arg-type]
        [sample],
        MaskCoverageMode.TEXT_ONLY,
        rounds=2,
        use_render_inputs=True,
    )
    assert len(res["trials"][sample.page_id]) == 2
    assert res["validations"][sample.page_id]["passed"]
    assert set(res["stages"].keys()) == {
        "align.geometry",
        "mask.detect_top",
        "mask.coverage",
        "enhance.top",
        "blend.soft_alpha",
    }
    assert res["stages"]["align.geometry"]["coarse_by_page"][sample.page_id]["mae_after"] == 1.5
    arrays = res["digests"][sample.page_id]["arrays"]
    for name in ("aligned_top", "valid_mask", "warped_prior", "coverage_mask", "text_mask", "oob_mask", "flattened"):
        assert arrays[name] is not None
        assert arrays[name]["sha256"]


def test_filter_samples_split_and_real_only_and_cli_flags() -> None:
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    samples = [
        pa.BenchmarkSample("target_005", "tuning", "real", img, img),
        pa.BenchmarkSample("holdout_120", "holdout", "real", img, img),
        pa.BenchmarkSample("supp_017", "supplemental", "real", img, img),
        pa.BenchmarkSample("synth_text_shift", "synthetic", "synthetic", img, img),
    ]
    real_only = pa.filter_samples(samples, real_only=True)
    assert [s.page_id for s in real_only] == ["target_005", "holdout_120", "supp_017"]

    split_filtered = pa.filter_samples(samples, splits="tuning,holdout")
    assert [s.page_id for s in split_filtered] == ["target_005", "holdout_120"]

    combined = pa.filter_samples(samples, splits="tuning,synthetic", real_only=True)
    assert [s.page_id for s in combined] == ["target_005"]

    args = pa._parse_args(["--mode", "hot", "--real-only", "--split", "tuning,holdout", "--warp-iters", "12"])
    assert args.real_only is True
    assert args.split == "tuning,holdout"
    assert args.warp_iters == 12


def test_substage_timer_structure_and_finally_restore() -> None:
    orig_warp = sampling.warp
    orig_matches = patch._matches
    orig_coarse = coarse.coarse_align
    orig_ransac = geometry.ransac

    with pa.SubstageTimer() as timer:
        assert sampling.warp is not orig_warp
        assert patch._matches is not orig_matches
        img = np.full((32, 32, 3), 240, dtype=np.uint8)
        _ = sampling.direct_resize(img, (16, 16))
        snap = timer.snapshot(10.0)
        assert set(snap.keys()) == set(pa._SUBSTAGE_KEYS)
        assert snap["resize"] >= 0.0
        assert snap["overhead"] >= 0.0

    assert sampling.warp is orig_warp
    assert patch._matches is orig_matches
    assert coarse.coarse_align is orig_coarse
    assert geometry.ransac is orig_ransac

    with pytest.raises(RuntimeError, match="boom"):
        with pa.SubstageTimer():
            assert sampling.warp is not orig_warp
            raise RuntimeError("boom")

    assert sampling.warp is orig_warp
    assert patch._matches is orig_matches
    assert coarse.coarse_align is orig_coarse
    assert geometry.ransac is orig_ransac


def test_compare_reports_blocks_single_pixel_digest_change() -> None:
    base_bundle = _base_bundle()
    cand_bundle = _base_bundle()
    cand_bundle["flattened"][0, 0, 0] ^= 1

    baseline = {
        "primary": {
            "TEXT_ONLY_render_inputs": {
                "overall": {"p50_ms": 100.0, "p95_ms": 120.0},
                "per_page": {"target_005": {"p50_ms": 100.0}},
                "validations": {"target_005": {"passed": True}},
                "digests": {"target_005": pa.digest_render_result(base_bundle)},
            }
        }
    }
    candidate = {
        "primary": {
            "TEXT_ONLY_render_inputs": {
                "overall": {"p50_ms": 80.0, "p95_ms": 95.0},
                "per_page": {"target_005": {"p50_ms": 80.0}},
                "validations": {"target_005": {"passed": True}},
                "digests": {"target_005": pa.digest_render_result(cand_bundle)},
            }
        }
    }
    cmp_ok = pa.compare_reports(baseline, baseline)
    assert cmp_ok["passed"] is True

    cmp_diff = pa.compare_reports(baseline, candidate)
    assert cmp_diff["passed"] is False
    sec = cmp_diff["sections"]["TEXT_ONLY_render_inputs"]
    assert sec["passed"] is False
    assert any(m["field"] == "arrays.flattened" for m in sec["digests"]["target_005"]["mismatches"])


def test_micro_a1_sampling_respects_full_iters_and_warp_iters() -> None:
    micro = pa.run_micro_benchmarks(iters=5, warp_iters=4, highres_shape=(64, 64), patch_shape=(420, 420))
    assert micro["a1_sampling_highres"]["sampling_warp_fill_none"]["n"] == 4
    assert micro["a1_sampling_highres"]["sampling_warp_fill_base"]["n"] == 4
    assert micro["a1_sampling_highres"]["meshgrid_strip"]["n"] == 5
    assert micro["a2_patch_matching"]["patch_matches"]["n"] == 5


def test_enriched_bundle_uses_raw_alignment_not_processed_layer():
    bundle = _base_bundle()
    img = bundle["aligned_top"].copy()
    img[0, 0, 0] ^= 1
    aligned = AlignResult(img, bundle["valid_mask"], "base_to_top_sampling", "identity")
    enriched = pa._build_enriched_bundle(bundle, align_result=aligned)
    np.testing.assert_array_equal(enriched["aligned_top"], img)


def test_report_rejects_empty_matrix_changes_failed_validation_and_earlier_drift():
    assert not pa.compare_reports({}, {})["passed"]
    d = pa.digest_render_result(_base_bundle())
    ok = {"passed": True, "reasons": []}
    section = {
        "overall": {"p50_ms": 2, "p95_ms": 3, "n": 2},
        "per_page": {"p": {"p50_ms": 2, "n": 2}},
        "digests": {"p": d}, "validations": {"p": ok},
        "trials": {"p": [{"digest": deepcopy(d), "validation": deepcopy(ok)} for _ in range(2)]},
    }
    base = {"primary": {"main": section}, "matrix": {"no_roma": deepcopy(section)}}
    assert pa.compare_reports(base, base)["passed"]
    for change in ("matrix", "cached", "invalid", "mae", "earlier", "empty", "missing"):
        cand = deepcopy(base)
        sec = cand["primary"]["main"]
        stage = sec["digests"]["p"]["stages"][0]
        if change == "matrix":
            cand["matrix"]["no_roma"]["digests"]["p"]["arrays"]["flattened"]["sha256"] = "changed"
        elif change == "cached":
            stage["cache_hit"] = True
        elif change == "invalid":
            sec["validations"]["p"]["passed"] = False
        elif change == "mae":
            stage["coarse"] = {"mae_after": 99.5}
        elif change == "earlier":
            sec["trials"]["p"][0]["digest"]["arrays"]["flattened"]["sha256"] = "changed"
        elif change == "empty":
            sec["digests"].clear()
        else:
            sec["trials"]["p"].pop()
        assert not pa.compare_reports(base, cand)["passed"], change


def test_version_selection_and_identical_reference_fail_closed(monkeypatch):
    monkeypatch.delenv("MANGA_BENCH_SRC", raising=False)
    monkeypatch.setattr(pa, "PROJECT_ROOT", pa.PROJECT_ROOT / "other")
    monkeypatch.setattr(pa.sys, "path", [str(pa._SRC_DIR)])
    assert pa._benchmark_source() == pa._SRC_DIR
    with pytest.raises(RuntimeError, match="Unexpected benchmark source"):
        pa.verified_source_digest(pa.PROJECT_ROOT / "src")
    with pytest.raises(ValueError, match="distinct"):
        check_reference({"source_sha256": "same"}, "same", {"no_roma": None})
    with pytest.raises(ValueError, match="Incomplete"):
        check_reference({"source_sha256": "different"}, "same", {"no_roma": None})


@pytest.mark.parametrize("key", ["aligned_top", "valid_mask", "warped_prior", "text_mask",
                                  "coverage_mask", "oob_mask", "flattened"])
def test_identical_missing_arrays_do_not_pass(key):
    digest = pa.digest_render_result(_base_bundle())
    digest["arrays"][key] = None
    assert not pa.compare_digests(digest, digest, page_id="005")["passed"]
    assert not pa._valid_trial(digest, {"passed": True})


@pytest.mark.parametrize("mode", ["mask.blank_project", "mask.full_top"])
def test_intentionally_absent_layers(mode):
    digest = pa.digest_render_result(_base_bundle())
    digest["stages"][2]["actual_algorithm"] = mode
    digest["arrays"].update(text_mask=None, oob_mask=None)
    if mode == "mask.full_top":
        digest["arrays"].update(coverage_mask=None, warped_prior=None)
    assert pa.compare_digests(digest, digest, page_id="005")["passed"]
    digest["arrays"]["valid_mask"] = None
    assert not pa.compare_digests(digest, digest, page_id="005")["passed"]


def test_inlier_order_both_paths_and_exception_restore(monkeypatch):
    class Runner:
        def _run_stage(self):
            return {}, None, "key"

    runner = Runner()
    points = np.arange(12, dtype=float).reshape(6, 2)
    ids = np.array([1, 4, 5])

    def fake(src, dst):
        return None, ids.copy()

    monkeypatch.setattr(patch, "ransac", fake)
    monkeypatch.setattr(geometry, "ransac", fake)
    digests = []
    for _ in range(2):
        with pa.capture_render(runner) as (_, traces):
            patch.ransac(points, points)
            geometry.ransac(points, points)
        assert set(traces) == {"patch_inliers", "inliers"}
        bundle = _base_bundle()
        bundle["inliers"] = traces
        bundle["actual_algorithm"] = "resize+patch_check"
        digest = pa.digest_render_result(bundle)
        assert "patch_inliers" in pa.missing_evidence(digest)
        digest["stages"][0]["coarse"] = {"patch_inliers": 3, "inliers": 3}
        assert not pa.missing_evidence(digest)
        digests.append(digest)
        ids[:] = ids[::-1]
    result = pa.compare_digests(*digests, page_id="005")
    assert [m["field"] for m in result["mismatches"]] == ["inliers_digest"]
    digests[0]["inliers_digest"] = None
    assert not pa.compare_digests(digests[0], digests[0], page_id="005")["passed"]
    with pytest.raises(RuntimeError):
        with pa.capture_render(runner):
            raise RuntimeError("test")
    assert patch.ransac is geometry.ransac is fake
    assert "_run_stage" not in vars(runner)
