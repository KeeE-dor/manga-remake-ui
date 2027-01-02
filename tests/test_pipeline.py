"""Pipeline tests for Stage DAG checks, caching, cancellation, guards, and replay."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from manga_remake.domain import (
    WARN_ALIGN_NEEDS_REVIEW,
    ConfigV2,
    CropRegion,
    EngineError,
    ErrorCode,
    OutputFormat,
    PageBusinessStatus,
    PageId,
    PageOutcome,
    PageRef,
    PairDecision,
    PipelineStage,
    StageReport,
    VersionGuard,
)
from manga_remake.pipeline import (
    BoundedMemoryCache,
    CancelToken,
    FakeMatchStage,
    NoopCache,
    PipelineGraph,
    SerialPipelineRunner,
    StageCacheKey,
    StageContext,
    StageSpec,
    VersionedCommitSink,
    align_params_fingerprint,
    build_fake_page_graph,
    export_params_fingerprint,
    mask_params_fingerprint,
    match_params_fingerprint,
)


class _DummyStage:
    def __init__(self, spec: StageSpec) -> None:
        self.spec = spec

    def run(self, inputs: dict[str, Any], ctx: StageContext) -> dict[str, Any]:
        return {k: f"val:{k}" for k in self.spec.outputs}


def _make_synthetic_pair() -> tuple[PageRef, PageRef, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(12345)
    base = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    top = base.copy()
    top[4:10, 4:10, :] = 255
    raw_ref = PageRef("raw", "001.png", "001.png", "fp_raw_001", CropRegion.FULL)
    top_ref = PageRef("top", "001.png", "001.png", "fp_top_001", CropRegion.FULL)
    return raw_ref, top_ref, base, top


def test_stage_graph_validation_rules() -> None:
    s_a = _DummyStage(StageSpec("a", "1", PipelineStage.ALIGN, ("x",), ("y",)))
    s_b = _DummyStage(StageSpec("b", "1", PipelineStage.SEGMENT, ("y",), ("z",)))
    g = PipelineGraph([s_b, s_a], initial_inputs=frozenset({"x"}))
    assert [s.stage_id for s in g.ordered_specs] == ["a", "b"]

    # Missing dependency
    with pytest.raises(EngineError) as exc:
        PipelineGraph([s_b], initial_inputs=frozenset({"x"}))
    assert exc.value.code == ErrorCode.INVALID_CONFIG

    # Cycle
    c1 = _DummyStage(StageSpec("c1", "1", PipelineStage.ALIGN, ("b_out",), ("a_out",)))
    c2 = _DummyStage(StageSpec("c2", "1", PipelineStage.SEGMENT, ("a_out",), ("b_out",)))
    with pytest.raises(EngineError):
        PipelineGraph([c1, c2])

    # Duplicate producer
    d1 = _DummyStage(StageSpec("d1", "1", PipelineStage.ALIGN, ("x",), ("dup",)))
    d2 = _DummyStage(StageSpec("d2", "1", PipelineStage.SEGMENT, ("x",), ("dup",)))
    with pytest.raises(EngineError):
        PipelineGraph([d1, d2], initial_inputs=frozenset({"x"}))

    # Disabled required stage
    req_off = _DummyStage(StageSpec("req", "1", PipelineStage.ALIGN, ("x",), ("y",), enabled=False))
    with pytest.raises(EngineError):
        PipelineGraph([req_off], initial_inputs=frozenset({"x"}))

    # Disabled optional stage without passthrough
    opt_no_pass = _DummyStage(
        StageSpec("opt1", "1", PipelineStage.ENHANCE, ("x",), ("y",), optional=True, has_passthrough=False, enabled=False)
    )
    with pytest.raises(EngineError):
        PipelineGraph([opt_no_pass], initial_inputs=frozenset({"x"}))

    # Disabled optional stage WITH passthrough is allowed
    opt_ok = _DummyStage(
        StageSpec("opt2", "1", PipelineStage.ENHANCE, ("x",), ("y",), optional=True, has_passthrough=True, enabled=False, passthrough=(("y", "x"),))
    )
    g_ok = PipelineGraph([opt_ok], initial_inputs=frozenset({"x"}))
    assert len(g_ok.ordered_specs) == 1


def test_cache_backends_and_fingerprint_isolation() -> None:
    noop = NoopCache()
    k1 = StageCacheKey("s", "1", ("fp1",), "full", "base_aligned", "m", "p")
    noop.put(k1, b"abc")
    assert noop.get(k1) is None

    lru = BoundedMemoryCache(max_entries=2, max_bytes=10)
    k2 = StageCacheKey("s", "1", ("fp2",), "full", "base_aligned", "m", "p")
    k3 = StageCacheKey("s", "1", ("fp3",), "full", "base_aligned", "m", "p")
    lru.put(k1, b"1234")
    lru.put(k2, b"5678")
    assert lru.get(k1) == b"1234"
    lru.put(k3, b"9999")
    assert lru.get(k2) is None
    assert lru.stats()["evictions"] == 1

    # Fingerprint isolation guarantees
    base_cfg = ConfigV2()
    export_changed = replace(
        base_cfg,
        output=replace(base_cfg.output, output_format=OutputFormat.JPG, jpeg_quality=80, png_compress_level=9),
    )
    assert match_params_fingerprint(base_cfg) == match_params_fingerprint(export_changed)
    assert align_params_fingerprint(base_cfg) == align_params_fingerprint(export_changed)
    assert mask_params_fingerprint(base_cfg) == mask_params_fingerprint(export_changed)
    assert export_params_fingerprint(base_cfg) != export_params_fingerprint(export_changed)

    expand_changed = replace(
        base_cfg,
        mask=replace(base_cfg.mask, mask_expand_px=4),
    )
    assert match_params_fingerprint(base_cfg) == match_params_fingerprint(expand_changed)
    assert align_params_fingerprint(base_cfg) == align_params_fingerprint(expand_changed)
    assert mask_params_fingerprint(base_cfg) != mask_params_fingerprint(expand_changed)


def test_version_guard_and_cancellation() -> None:
    sink = VersionedCommitSink()
    pid = PageId("raw", "001.png")
    active = VersionGuard("job-2", page_version=3, edit_version=1)
    sink.register(pid, active)

    assert not sink.commit(PageOutcome(pid, PageBusinessStatus.COMPLETED, VersionGuard("job-1", 3, 1)))
    assert not sink.commit(PageOutcome(pid, PageBusinessStatus.COMPLETED, VersionGuard("job-2", 2, 1)))
    assert not sink.commit(PageOutcome(pid, PageBusinessStatus.COMPLETED, VersionGuard("job-2", 3, 0)))
    assert sink.stale_rejected == 3
    assert sink.commit(PageOutcome(pid, PageBusinessStatus.COMPLETED, active))

    # Cancellation attributed to stage
    raw_ref, top_ref, base, top = _make_synthetic_pair()
    runner = SerialPipelineRunner(ConfigV2(), simulated=True)
    graph = build_fake_page_graph()
    token = CancelToken()
    token.cancel()
    outcome = runner.run_page(
        graph,
        raw_ref,
        PairDecision.manual(raw_ref.page_id, top_ref.page_id),
        {"base_rgb": base, "top_rgb": top},
        active,
        cancel_token=token,
    )
    assert outcome.status == PageBusinessStatus.CANCELLED
    assert outcome.error is not None
    assert outcome.error.code == ErrorCode.CANCELLED
    assert outcome.error.stage == PipelineStage.ALIGN


def test_synthetic_pipeline_replay_determinism_and_cache_hits() -> None:
    raw_ref, top_ref, base, top = _make_synthetic_pair()
    cache = BoundedMemoryCache(max_entries=16, max_bytes=10 * 1024 * 1024)
    runner = SerialPipelineRunner(ConfigV2(), cache=cache, simulated=True)
    decisions, match_report = runner.run_batch_match([raw_ref], [top_ref], FakeMatchStage())
    assert match_report.simulated is True
    assert not match_report.cache_hit

    # Changing export format must NOT invalidate match cache
    runner_jpg = SerialPipelineRunner(
        replace(ConfigV2(), output=replace(ConfigV2().output, output_format=OutputFormat.JPG)),
        cache=cache,
        simulated=True,
    )
    _, match_report_jpg = runner_jpg.run_batch_match([raw_ref], [top_ref], FakeMatchStage())
    assert match_report_jpg.cache_hit is True

    graph = build_fake_page_graph()
    g1 = VersionGuard("job-a", 1, 0)
    g2 = VersionGuard("job-b", 1, 0)
    out1 = runner.run_page(graph, raw_ref, decisions[0], {"base_rgb": base, "top_rgb": top}, g1)
    out2 = runner.run_page(graph, raw_ref, decisions[0], {"base_rgb": base, "top_rgb": top}, g2)

    assert out1.status == PageBusinessStatus.COMPLETED
    assert out2.status == PageBusinessStatus.COMPLETED
    assert out1.layers is not None and out2.layers is not None
    assert out1.layers.flattened is not None and out2.layers.flattened is not None
    assert np.array_equal(out1.layers.flattened, out2.layers.flattened)
    assert all(r.simulated for r in out1.reports)
    assert all(r.cache_hit for r in out2.reports)

    # Verify excluded / unpaired / reused / needs_review status branches
    unpaired_out = runner.run_page(graph, raw_ref, PairDecision.auto(raw_ref.page_id, None, None), {}, g1)
    excluded_out = runner.run_page(
        graph,
        raw_ref,
        replace(PairDecision.manual(raw_ref.page_id, top_ref.page_id), excluded=True),
        {},
        g1,
    )
    reused_out = runner.run_page(graph, raw_ref, decisions[0], {}, g1, reused=True)
    assert unpaired_out.status == PageBusinessStatus.UNPAIRED
    assert excluded_out.status == PageBusinessStatus.EXCLUDED
    assert reused_out.status == PageBusinessStatus.REUSED

    class _WarnStage:
        spec = StageSpec("warn.align", "1", PipelineStage.ALIGN, ("base_rgb",), ("align_result",), nullable=("align_result",))

        def run(self, inputs: dict[str, Any], ctx: StageContext) -> dict[str, Any]:
            return {
                "align_result": None,
                "report": StageReport(None, PipelineStage.ALIGN, "a", "a", "cpu", 0.0, (WARN_ALIGN_NEEDS_REVIEW,), simulated=True),
            }

    warn_graph = PipelineGraph([_WarnStage()], initial_inputs=frozenset({"base_rgb"}))
    warn_out = runner.run_page(warn_graph, raw_ref, decisions[0], {"base_rgb": base}, g1)
    assert warn_out.status == PageBusinessStatus.NEEDS_REVIEW
    summary = runner.summarize([out1, unpaired_out, excluded_out, reused_out, warn_out])
    assert summary.is_balanced()


def test_repairing_or_top_fingerprint_change_invalidates_page_cache() -> None:
    raw_ref, top_a, base, top_a_img = _make_synthetic_pair()
    top_b = PageRef("top", "002.png", "002.png", "fp_top_002", CropRegion.FULL)
    top_b_img = np.zeros_like(top_a_img)
    top_a_v2 = PageRef("top", "001.png", "001.png", "fp_top_001_v2", CropRegion.FULL)

    cache = BoundedMemoryCache(max_entries=32, max_bytes=10 * 1024 * 1024)
    runner = SerialPipelineRunner(ConfigV2(), cache=cache, simulated=True)
    graph = build_fake_page_graph()
    g = VersionGuard("j-cache", 1, 0)

    dec_a = PairDecision.manual(raw_ref.page_id, top_a.page_id)
    dec_b = PairDecision.manual(raw_ref.page_id, top_b.page_id)

    out_a1 = runner.run_page(graph, raw_ref, dec_a, {"base_rgb": base, "top_rgb": top_a_img}, g, matched_ref=top_a)
    assert all(not r.cache_hit for r in out_a1.reports)

    # Same base + same top_a + same fingerprint -> HIT
    out_a2 = runner.run_page(graph, raw_ref, dec_a, {"base_rgb": base, "top_rgb": top_a_img}, g, matched_ref=top_a)
    assert all(r.cache_hit for r in out_a2.reports)

    # Same base re-paired with top_b -> MISS on every stage
    out_b = runner.run_page(graph, raw_ref, dec_b, {"base_rgb": base, "top_rgb": top_b_img}, g, matched_ref=top_b)
    assert all(not r.cache_hit for r in out_b.reports)

    # Same base + same top_a ID, changed content_fingerprint -> MISS on every stage
    out_a_v2 = runner.run_page(graph, raw_ref, dec_a, {"base_rgb": base, "top_rgb": top_a_img}, g, matched_ref=top_a_v2)
    assert all(not r.cache_hit for r in out_a_v2.reports)


def test_noop_cache_skips_stage_key_digest_and_keeps_validation(monkeypatch) -> None:
    raw_ref, top_ref, base, top = _make_synthetic_pair()
    graph = build_fake_page_graph()
    guard = VersionGuard("j-noop", 1, 0)
    dec = PairDecision.manual(raw_ref.page_id, top_ref.page_id)

    cached_runner = SerialPipelineRunner(ConfigV2(), cache=BoundedMemoryCache(), simulated=True)
    expected = cached_runner.run_page(graph, raw_ref, dec, {"base_rgb": base, "top_rgb": top}, guard, matched_ref=top_ref)

    noop_runner = SerialPipelineRunner(ConfigV2(), cache=NoopCache(), simulated=True)
    monkeypatch.setattr(noop_runner, "_stage_key", lambda *a, **kw: pytest.fail("_stage_key called with NoopCache"))
    monkeypatch.setattr(StageCacheKey, "digest", lambda *a, **kw: pytest.fail("digest called with NoopCache"))

    actual = noop_runner.run_page(graph, raw_ref, dec, {"base_rgb": base, "top_rgb": top}, guard, matched_ref=top_ref)
    assert actual.status == PageBusinessStatus.COMPLETED
    assert np.array_equal(actual.layers.flattened, expected.layers.flattened)

    wrong_top = PageRef("top", "other.png", "other.png", "fp_other", CropRegion.FULL)
    bad = noop_runner.run_page(graph, raw_ref, dec, {"base_rgb": base, "top_rgb": top}, guard, matched_ref=wrong_top)
    assert bad.status == PageBusinessStatus.FAILED
    assert bad.error is not None and bad.error.code == ErrorCode.INPUT_CHANGED


def test_batch_stage_cache_in_flow_and_execute(tmp_path) -> None:
    from PIL import Image
    from manga_remake.application import batch
    from manga_remake.application.flow import Flow
    from manga_remake.application.workflow import Workspace
    from manga_remake.domain.types import PageLayers

    raw_dir, top_dir = tmp_path / "raw", tmp_path / "top"
    raw_dir.mkdir()
    top_dir.mkdir()
    for name in ("01.png", "02.png"):
        Image.new("RGB", (16, 16), (30, 40, 50)).save(raw_dir / name)
        Image.new("RGB", (16, 16), (180, 190, 200)).save(top_dir / name)

    work = Workspace(ConfigV2(), tmp_path)
    try:
        orig_cache = work.runner.cache
        assert isinstance(orig_cache, BoundedMemoryCache)
        pairs, _ = work.match(raw_dir, top_dir, "name")
        base = np.full((16, 16, 3), 30, np.uint8)
        mask = np.full((16, 16), 255, np.uint8)
        layers = PageLayers(base, base, mask, None, base)
        seen_caches: list[type] = []

        def fake_render(pair, token):
            seen_caches.append(type(work.runner.cache))
            return PageOutcome(pair.raw.page_id, PageBusinessStatus.COMPLETED, VersionGuard("r", 1, 0), layers=layers)

        work.render = fake_render
        work.render_inputs = lambda pair, token, inputs: fake_render(pair, token)

        # 1-page batch.execute keeps BoundedMemoryCache.
        jobs_one = batch.preflight(work, pairs[:1], tmp_path / "out_one")
        assert batch.execute(work, jobs_one)["ok"]
        assert seen_caches == [BoundedMemoryCache]
        assert work.runner.cache is orig_cache

        # 2-page batch.execute uses NoopCache and restores orig_cache even on failure.
        seen_caches.clear()
        jobs_two = batch.preflight(work, pairs, tmp_path / "out_two")
        assert batch.execute(work, jobs_two)["ok"]
        assert seen_caches == [NoopCache, NoopCache]
        assert work.runner.cache is orig_cache

        # 2-page Flow.run uses NoopCache and restores orig_cache even when a page fails.
        seen_caches.clear()
        jobs_flow = batch.preflight(work, pairs, tmp_path / "out_flow")
        for j in jobs_flow:
            j.renderer = lambda pair, token: (
                seen_caches.append(type(work.runner.cache)),
                (_ for _ in ()).throw(ValueError("boom")),
            )[1]
        res = Flow().run(work, jobs_flow, "fail", CancelToken(), lambda *_: None)
        assert not res["ok"]
        assert seen_caches == [NoopCache, NoopCache]
        assert work.runner.cache is orig_cache

        # 1-page Flow.run preserves BoundedMemoryCache.
        seen_caches.clear()
        jobs_flow_one = batch.preflight(work, pairs[:1], tmp_path / "out_flow_one")
        res_one = Flow().run(work, jobs_flow_one, "fail", CancelToken(), lambda *_: None)
        assert res_one["ok"]
        assert seen_caches == [BoundedMemoryCache]
        assert work.runner.cache is orig_cache
    finally:
        work.close()


def test_plugins_manifest_validation_and_symlink_rejection(tmp_path) -> None:
    import json
    from pathlib import Path
    from manga_remake.pipeline import plugins

    def write_plugin(folder: Path, manifest: dict[str, Any], code: str = "def run(v, p):\n    return v\n") -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
        (folder / "plugin.py").write_text(code, encoding="utf-8")
        return folder

    valid_manifest = {
        "api": 1,
        "id": "local.demo_filter",
        "version": "1.0.0",
        "slot": "top.sharpen",
        "ports": ["rgb8.base", "rgb8.base"],
        "entry": "plugin.py:run",
        "params": {"strength": 2},
        "models": [],
        "sample": {"strength": 2},
    }

    good = write_plugin(tmp_path / "good", valid_manifest)
    assert plugins.inspect_manifest(good)["id"] == "local.demo_filter"

    bad_cases = [
        {**valid_manifest, "api": 2},
        {**valid_manifest, "api": True},
        {**valid_manifest, "id": "remote.bad"},
        {**valid_manifest, "version": "1.0"},
        {**valid_manifest, "slot": "unknown.slot"},
        {**valid_manifest, "ports": ["wrong"]},
        {**valid_manifest, "entry": "plugin.py:other"},
        {**valid_manifest, "params": {"strength": 1.5}},
        {**valid_manifest, "sample": {}},
    ]
    for idx, bad in enumerate(bad_cases):
        bad_dir = write_plugin(tmp_path / f"bad_{idx}", bad)
        with pytest.raises(ValueError):
            plugins.inspect_manifest(bad_dir)

    with pytest.raises(ValueError):
        plugins._local(r"\\server\share\plugin")

    # Symlink / path-escape rejection (skip only if OS denies symlink creation)
    outside = tmp_path / "outside.py"
    outside.write_text("def run(v, p):\n    return v\n", encoding="utf-8")
    escaped = write_plugin(tmp_path / "escaped", valid_manifest)
    (escaped / "plugin.py").unlink()
    try:
        (escaped / "plugin.py").symlink_to(outside)
    except OSError:
        pass
    else:
        with pytest.raises(ValueError):
            plugins.Extension(escaped)

    scan_root = tmp_path / "scan_root"
    scan_root.mkdir()
    write_plugin(scan_root / "ok", valid_manifest)
    try:
        (scan_root / "link_dir").symlink_to(good, target_is_directory=True)
    except OSError:
        pass
    scanned = plugins.scan(scan_root)
    assert [entry["id"] for entry in scanned] == ["local.demo_filter"]
