"""Page isolation and replay guarantees for the P5/P6 boundary."""
from dataclasses import replace
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from manga_remake.domain import (
    AlgorithmId, ConfigV2, CropRegion, ErrorCode, PageBusinessStatus, PageLayers,
    PageRef, PairDecision, PipelineStage, VersionGuard,
)
from manga_remake.engines.align import engine as alignment
from manga_remake.engines.blend import apply_manual_mask
from manga_remake.engines.mask import build_page_graph
from manga_remake.pipeline import BoundedMemoryCache, CancelToken, NoopCache, SerialPipelineRunner


def _refs(number=1):
    return tuple(PageRef(side, f"{number}.png", str(number), str(number), CropRegion.FULL)
                 for side in ("raw", "top"))


def _setup(*, cache=None, strict=False, **mask):
    cfg = ConfigV2()
    cfg = replace(cfg, mask=replace(cfg.mask, **mask),
                  resource=replace(cfg.resource, allow_cpu_fallback=not strict))
    layout = SimpleNamespace(requested_device="cpu", actual_device="cpu", allow_cpu_fallback=True)
    return SerialPipelineRunner(cfg, cache=cache), layout


def _run(runner, graph, images, number=1, *, ref=True, token=None):
    raw, top = _refs(number)
    decision = PairDecision.manual(raw.page_id, top.page_id)
    return runner.run_page(graph, raw, decision, images, VersionGuard("p51", 1, 0),
                           cancel_token=token, matched_ref=top if ref is True else ref)


@pytest.fixture
def images():
    base = np.zeros((24, 24, 3), np.uint8)
    return dict(base_rgb=base, top_rgb=np.full_like(base, 10))


@pytest.mark.parametrize("ref", [None, True])
def test_same_name_new_pixels_invalidate_every_stage(images, ref, monkeypatch):
    monkeypatch.setattr(alignment, "_ctd", lambda *args: np.full((24, 24), 255, np.uint8))
    runner, layout = _setup(koharu_layout=False)
    graph = build_page_graph(None, layout)
    first = _run(runner, graph, images, ref=ref)
    images["top_rgb"][:] = 20
    second = _run(runner, graph, images, ref=ref)
    assert not any(stage.cache_hit for stage in second.reports)
    assert np.all(first.layers.flattened == 10)
    assert np.all(second.layers.flattened == 20)
    images["base_rgb"][:] = 3
    third = _run(runner, graph, images, ref=ref)
    assert not any(stage.cache_hit for stage in third.reports)
    assert np.all(second.layers.base == 0) and np.all(third.layers.base == 3)
    replay = _run(runner, graph, images, ref=ref)
    assert [r.cache_hit for r in replay.reports] == [True, True, True, False, False, True, True]


def test_wrong_ref_rejected_before_cached_render(images):
    runner, layout = _setup(model_id=AlgorithmId.MASK_FULL_TOP)
    graph = build_page_graph(None, layout)
    assert _run(runner, graph, images).layers is not None
    out = _run(runner, graph, images, ref=_refs(2)[1])
    assert out.status == PageBusinessStatus.FAILED and out.error.code == ErrorCode.INPUT_CHANGED
    assert out.layers is None and not out.reports


def test_snapshot_detaches_external_views_and_reuses_unchanged_storage(images):
    base, top = images.values()
    mask = np.zeros(base.shape[:2], np.uint8)
    layers = PageLayers(base.view(), top, mask, review_text=mask, flattened=base)
    base[:] = top[:] = mask[:] = 89
    assert np.all(layers.base == 0) and np.all(layers.top == 10)
    assert not layers.mask.any() and not layers.review_text.any() and not layers.flattened.any()
    with pytest.raises(ValueError):
        layers.base.setflags(write=True)
    edited = apply_manual_mask(layers, np.zeros_like(mask))
    assert not edited.flattened.any()
    assert np.shares_memory(edited.top, layers.top) and np.shares_memory(edited.base, layers.base)


def test_same_pixels_but_distinct_page_ids_never_reuse_reports(images):
    runner, layout = _setup(model_id=AlgorithmId.MASK_FULL_TOP)
    graph = build_page_graph(None, layout)
    a, top = _refs()
    b = replace(a, relative_path="another.png")
    for raw in (a, b):
        out = runner.run_page(graph, raw, PairDecision.manual(raw.page_id, top.page_id), images,
                              VersionGuard("id", 1, 0), matched_ref=top)
        assert all(report.page_id == raw.page_id and not report.cache_hit for report in out.reports)


def test_142_pages_one_malformed_ctd_response_continues(images, monkeypatch):
    runner, layout = _setup(koharu_layout=False, cache=NoopCache())
    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="rgb")])
    grid = np.ones((1, 1, 1024, 1024), np.float32)
    calls = 0

    def predict(*args):
        nonlocal calls
        calls += 1
        return [grid[:, :, :1, :1] if calls == 141 else grid]

    session.run = predict
    manager = SimpleNamespace(get_session=lambda _: SimpleNamespace(session=session))
    graph = build_page_graph(manager, layout)
    monkeypatch.setattr("manga_remake.inference.ctd.preprocess_ctd_1024_rgb",
                        lambda rgb: (grid, ((24, 24, 24, 24),)))
    results = [_run(runner, graph, images, i) for i in range(1, 143)]
    summary = runner.summarize(results)
    assert (summary.total, summary.completed, summary.failed) == (142, 141, 1)
    bad = results[70]
    assert bad.error.page_id == _refs(71)[0].page_id and bad.error.stage == PipelineStage.ALIGN
    assert bad.error.code == ErrorCode.EXTERNAL_TOOL_FAILED and not bad.error.is_fatal_batch_error()
    assert "Invalid CTD" in str(bad.error) and bad.layers is None
    assert np.array_equal(results[-1].layers.flattened, images["top_rgb"]) and calls == 283


@pytest.mark.parametrize("where", ["base", "top"])
def test_strict_config_never_falls_back_with_permissive_cpu_service(images, where, monkeypatch):
    runner, layout = _setup(strict=True, roma_refine=False)
    prior = np.zeros((24, 24), np.uint8)
    monkeypatch.setattr(alignment, "_ctd", lambda *args: prior)
    failure = RuntimeError("detector error")
    sequence = [failure] if where == "base" else [[[], [], [], []], failure]
    detector = SimpleNamespace(device="cpu", detect=Mock(side_effect=sequence))
    layout.get_detector = lambda: detector
    layout.prepare_alignment = lambda *_: (images["top_rgb"], prior == 0, {"mode": "identity"}, 0, "off", prior)
    out = _run(runner, build_page_graph(None, layout), images)
    assert out.status == PageBusinessStatus.FAILED
    assert out.error.code == ErrorCode.EXTERNAL_TOOL_FAILED and "detector error" in str(out.error)
    assert out.layers is None and "segment.koharu_fallback_ctd" not in out.warnings


def test_strict_provider_mismatch_fails_before_session_creation(images):
    runner, layout = _setup(strict=True, koharu_layout=False)
    manager = SimpleNamespace(requested_device="cuda", allow_cpu_fallback=True, get_session=Mock())
    result = _run(runner, build_page_graph(manager, layout), images)
    assert result.status == PageBusinessStatus.FAILED and result.error.code == ErrorCode.INVALID_CONFIG
    manager.get_session.assert_not_called()


def test_native_failure_and_late_cancel_are_page_local(images, monkeypatch):
    runner, layout = _setup(model_id=AlgorithmId.MASK_FULL_TOP)
    graph = build_page_graph(None, layout)
    blend = graph.stages["blend.soft_alpha"]
    original = blend.run
    token = CancelToken()

    def cancelled(inputs, ctx):
        data = original(inputs, ctx)
        token.cancel()
        return data

    with monkeypatch.context() as patch:
        patch.setattr(blend, "run", Mock(side_effect=RuntimeError("broken blend")))
        out = _run(runner, graph, images)
        assert out.error.stage == PipelineStage.BLEND and "broken blend" in str(out.error)
        patch.setattr(blend, "run", cancelled)
        out = _run(runner, graph, images, token=token)
        assert out.status == PageBusinessStatus.CANCELLED and out.layers is None
    assert not _run(runner, graph, images).reports[-1].cache_hit


def test_default_cache_budget_and_explicit_disable(images):
    runner, layout = _setup(model_id=AlgorithmId.MASK_FULL_TOP)
    assert isinstance(runner.cache, BoundedMemoryCache)
    assert runner.cache.max_bytes == 256 * 1024 * 1024
    runner.cache = NoopCache()
    graph = build_page_graph(None, layout)
    _run(runner, graph, images)
    assert not any(stage.cache_hit for stage in _run(runner, graph, images).reports)


def test_source_identity_includes_uncommitted_changes(tmp_path):
    from tools.verify import _source_identity

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "src").mkdir()
    path = tmp_path / "src" / "algo.py"
    path.write_text("x = 1", encoding="utf8")
    before = _source_identity(tmp_path)
    path.write_text("x = 2", encoding="utf8")
    after = _source_identity(tmp_path)
    assert before["dirty"] and after["dirty"]
    assert before["source_sha256"] != after["source_sha256"]
