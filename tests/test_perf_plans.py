"""Benchmark checks against real compiled plans, with no models or private files."""
from dataclasses import replace

import numpy as np
import pytest

from tools.reference import cache_budget as cache
from tools.reference import perf_algorithm as perf


def _exercise(tmp_path, extra=False, sharpen=False):
    cfg = perf._secondary_matrix_configs()["full_top"]
    operations = (("enhance.filter", "builtin.contrast", "1"),) if extra else ()
    level = perf.TopSharpenLevel.LIGHT if sharpen else perf.TopSharpenLevel.OFF
    cfg = replace(cfg, operations=operations, resource=replace(cfg.resource, use_gpu_directml=False),
                  align=replace(cfg.align, algorithm_id=perf.AlgorithmId.ALIGN_DIRECT_RESIZE, top_sharpen=level),
                  mask=replace(cfg.mask, roma_refine=False, koharu_layout=False))
    work = perf.Workspace(cfg, models=tmp_path)
    raw, top = [perf.PageRef(side, "1", "1", side, perf.CropRegion.FULL) for side in ("base", "top")]
    pair = perf.Pair(raw, top, perf.PairDecision.manual(raw.page_id, top.page_id))
    inputs = {k: np.full((80, 96, 3), v, np.uint8) for k, v in (("base_rgb", 10), ("top_rgb", 90))}
    try:
        work.runner.cache = cache.ProbeCache(16)
        with perf.capture_render(work.runner) as evidence:
            out = perf.force_recompute_render(work, pair, inputs)
        bundle = perf.captured_bundle(out, evidence, locked=True)
        again = work.render_inputs(pair, perf.CancelToken(), inputs)
        assert perf._repeat_hits(work.graph, again.reports)
        return bundle, work.graph, out, evidence
    finally:
        work.close()


def _validate(bundle):
    return perf.validate_effective_render(bundle, expected_mode=perf.MaskCoverageMode.TEXT_ONLY,
                                          expect_all_miss=True, allow_full_top=True)


@pytest.mark.parametrize("extra,sharpen", [(False, False), (False, True), (True, False)])
def test_compiled_execution_and_incomplete_reports(tmp_path, extra, sharpen):
    bundle, graph, out, evidence = _exercise(tmp_path, extra, sharpen)
    digest = perf.digest_render_result(bundle, graph=graph)
    assert len(out.reports) == 7 + int(extra)
    assert [s["stage_id"] for s in digest["stages"]] == [s.stage_id for s in graph.ordered_specs]
    assert perf._valid_trial(digest, _validate(bundle))
    assert not _validate(dict(bundle, reports=out.reports[:-1]))["passed"]
    swapped = list(out.reports)
    swapped[1], swapped[2] = swapped[2], swapped[1]
    wrong = perf.captured_bundle(replace(out, reports=tuple(swapped)), evidence, locked=True)
    assert not _validate(wrong)["passed"]
    assert not _validate(dict(bundle, stage_ids=bundle["stage_ids"][::-1]))["passed"]
    hits = [replace(out.reports[0], cache_hit=True), *out.reports[1:]]
    assert not _validate(dict(bundle, reports=hits))["passed"]
    assert not perf._valid_trial(dict(digest, stages=digest["stages"][:-1]), {"passed": True})


def test_compare_legacy_and_modular_without_hiding_semantic_changes(tmp_path):
    bundle, graph, _, _ = _exercise(tmp_path)
    current = perf.digest_render_result(bundle, graph=graph)
    stages = current["stages"]
    legacy = dict(current, stages=stages[:3] + [dict(stages[3], actual_algorithm="passthrough"), stages[-1]])
    legacy.pop("planned_ids")
    assert perf.compare_digests(legacy, current, page_id="1")["passed"]
    assert len(current["stages"]) == 7
    for field, value in (("device", "cuda"), ("warning_codes", ["unexpected"]), ("cache_hit", True)):
        changed = [*stages]
        changed[4] = dict(stages[4], **{field: value})
        assert not perf.compare_digests(legacy, dict(current, stages=changed), page_id="1")["passed"]


def test_cache_probe_checks_dependency_refresh_and_transient_views(tmp_path):
    _, graph, _, _ = _exercise(tmp_path)
    plan = cache._plan(graph)
    row = dict(plan=plan, force="mask.coverage", lookups={"align.geometry": True, "mask.detect_top": True})
    assert cache._expected_hits(row) == [True, True, False, False, False, False, False]
    row["lookups"]["blend.soft_alpha"] = True
    with pytest.raises(ValueError, match="Unexpected lookup"):
        cache._expected_hits(row)
    row.update(force=None, lookups={s["id"]: True for s in plan if s["enabled"]})
    with pytest.raises(ValueError, match="transient"):
        cache._expected_hits(row)
