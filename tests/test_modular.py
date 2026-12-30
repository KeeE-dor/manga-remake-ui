"""Execution-level tests for optional nodes and reusable page plans."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from manga_remake.domain import (ConfigV2, EngineError, PageLayers, PageRef, PairDecision,
                                 PipelineStage as PS, VersionGuard)
from manga_remake.pipeline import PipelineGraph, StageSpec, SerialPipelineRunner


def node(name, inputs, dst, func, **kw):
    spec = StageSpec(name, "1", PS.ENHANCE, inputs, (dst,), **kw)
    return SimpleNamespace(spec=spec, run=lambda data, ctx: {dst: func(data)})


def render(nodes, runner=None, **kw):
    a, b = (PageRef(i, "1", "1", i) for i in ("a", "b"))
    graph = PipelineGraph(nodes, frozenset({"base_rgb", "top_rgb"}))
    image = np.ones((4, 6, 3), dtype=np.uint8)
    inputs = dict(base_rgb=image, top_rgb=image)
    return (runner or SerialPipelineRunner(ConfigV2())).run_page(
        graph, a, PairDecision.auto(a.page_id, b.page_id, 1.), inputs,
        VersionGuard("test", 1, 0), matched_ref=b, **kw)


def finish(src):
    def blend(data):
        img = data[src]
        return PageLayers(img, img, None, flattened=img)
    return node("finish", (src,), "layers", blend)


def test_disabled_output_reaches_consumer():
    stage = node("sharp", ("top_rgb",), "processed_top", lambda _: pytest.fail("ran"),
                 optional=True, enabled=False, has_passthrough=True, passthrough=(("processed_top", "top_rgb"),))
    result = render([stage, finish("processed_top")])
    assert result.error is None and result.layers.flattened.all(), result.error


def bypass(src, dst):
    return node(dst, (src,), dst, lambda _: pytest.fail("ran"),
                optional=True, enabled=False, has_passthrough=True, passthrough=((dst, src),))


def test_chained_bypass_is_readonly_and_prevalidated():
    first, second = bypass("top_rgb", "a"), bypass("a", "b")
    def check(data):
        assert not data["b"].flags.writeable
        return data["b"]
    assert render([first, second, node("check", ("b",), "c", check), finish("c")]).layers
    for mapping in [(), (("a", "bad"),), (("b", "top_rgb"),), (("a", "top_rgb"),)*2]:
        first.spec = replace(first.spec, passthrough=mapping)
        with pytest.raises(EngineError):
            render([first, second])


def test_missing_or_invalid_target_and_cancel():
    from manga_remake.pipeline import CancelToken
    producer = node("producer", ("top_rgb",), "x", lambda _: None)
    for value in ({"x": None}, {}, None):
        producer.run = lambda data, ctx: value
        assert "producer" in str(render([producer, finish("x")]).error)
    assert "layers" in str(render([node("bad", (), "layers", lambda _: 123)]).error)
    token = CancelToken()
    token.cancel()
    assert render([bypass("top_rgb", "x"), finish("x")], cancel_token=token).status.value == "cancelled"


def test_branch_refresh_and_export_only():
    runner = SerialPipelineRunner(ConfigV2())
    nodes = [node(name, ("top_rgb",), name, lambda data: data["top_rgb"]) for name in ("left", "right")]
    nodes += [node("both", ("left", "right"), "joined", lambda d: d["right"]), finish("joined")]
    assert render(nodes, runner).layers
    runner.recompute = "left"
    assert [r.cache_hit for r in render(nodes, runner).reports] == [False, True, False, False]
    runner.recompute = None
    runner.config = replace(runner.config, output=replace(runner.config.output, png_compress_level=1))
    assert all(r.cache_hit for r in render(nodes, runner).reports)


def test_disabled_sharpen_preserves_cleaning(monkeypatch):
    from manga_remake.engines.mask.engine import SelectTop, Sharpen, CleanBounds
    from manga_remake.layout import enhance
    monkeypatch.setattr(enhance, "_apply_top_sharpen", lambda *_: pytest.fail("called sharpen"))
    img = np.zeros((4, 6, 3), np.uint8)
    alpha = np.zeros(img.shape[:2], np.uint8)
    alpha[0, 0] = 255
    aligned = SimpleNamespace(aligned_top=img, valid_mask=np.zeros_like(alpha, bool), route="auto")
    mask = SimpleNamespace(source="auto", coverage_mask=alpha, text_mask=alpha)
    source = node("align", (), "align_result", lambda _: aligned)
    nodes = [source, node("mask", (), "mask_result", lambda _: mask),
             node("failure", (), "detection_failure", lambda _: False),
             SelectTop(), Sharpen(False), CleanBounds(), finish("processed_top")]
    output = render(nodes)
    assert output.layers.top[0, :2, 0].tolist() == [255, 1]
    assert not img.any()
    aligned.aligned_top = np.zeros((4, 6), np.uint8)
    assert render(nodes).error.code.value == "invalid_shape"


def test_desktop_migration_and_persist(tmp_path):
    import json
    from manga_remake.storage.files import config_dict, settings
    from manga_remake.domain.config import load_config_dict, AlgorithmId
    obj = dict(config=dict(similar_threshold=.65, align_mode="Homography", top_tone_match="Auto",
                           top_sharpen="Medium", mask_coverage="PlainBubble"), theme="dark")
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(obj), encoding="utf8")
    cfg, original = settings(path)
    assert original == obj and cfg.matching.similar_threshold == .65
    assert cfg.align.algorithm_id == AlgorithmId.ALIGN_XFEAT_HOMOGRAPHY
    assert (cfg.align.top_tone_match, cfg.align.top_sharpen, cfg.mask.mask_coverage) == (1, 2, 1)
    assert load_config_dict(config_dict(cfg, original)).align == cfg.align
    with pytest.raises(EngineError, match="similar_threshold"):
        load_config_dict(dict(obj, similar_threshold=.25))


def test_preset_and_cli_without_models(tmp_path):
    from pathlib import Path
    from manga_remake.__main__ import parser, run, configured
    from manga_remake.storage.files import settings
    root = Path(__file__).resolve().parents[1]
    def cli(name):
        return run(parser().parse_args(["validate-preset", "--settings", str(tmp_path/"empty"),
                                        "--preset", str(root/"presets"/(name+".json"))]))
    a, b = cli("text"), cli("bubble")
    assert a["digest"] != b["digest"]
    assert [s["slot"] for s in b["stages"] if not s["enabled"]] == ["enhance.sharpen"]
    cfg = settings(root/"presets"/"bubble.json")[0]
    assert cfg.mask.mask_coverage == 1
    assert configured(cfg, "text", None).mask.mask_coverage == 0


def test_registry_and_invalid_presets():
    from manga_remake.pipeline.plan import Registry, Module, apply_preset, TEMPLATE
    registry = Registry()
    item = Module("test", "demo", dict)
    registry.register(item)
    for bad in (item, replace(item, implementation="new", api=2)):
        with pytest.raises(ValueError):
            registry.register(bad)
    row = dict(slot="mask.coverage", implementation="builtin.text_only", version="1")
    for rows in ([row, row], [dict(row, version="0")], [dict(row, implementation="unknown")],
                 [{"slot": "align.geometry", "enabled": False}], [dict(row, code="invalid")]):
        with pytest.raises(ValueError):
            apply_preset(ConfigV2(), dict(schema_version=1, template=TEMPLATE, overrides=rows))


def test_plan_replacement_and_typed_ports():
    from manga_remake.pipeline.plan import BUILTINS, Module, TEMPLATE, apply_preset, compile_plan
    from manga_remake.engines.mask import MaskEngine
    from manga_remake.engines.mask.engine import Sharpen
    from unittest.mock import patch
    class ExampleMask(MaskEngine):
        pass
    def build(manager, layout, config):
        return ExampleMask()
    with patch.dict(BUILTINS._items):
        BUILTINS.register(Module("mask.coverage", "example.mask", build, "2"))
        cfg = apply_preset(ConfigV2(), dict(schema_version=1, template=TEMPLATE, overrides=[
            dict(slot="mask.coverage", implementation="example.mask", version="2")]))
        plan = compile_plan(cfg)
        graph = plan.build(None, SimpleNamespace(requested_device="cpu"), cfg)
        assert isinstance(graph.stages["mask.coverage"], ExampleMask)
        assert plan.digest != compile_plan(ConfigV2()).digest
        assert not graph.stages["enhance.sharpen"].spec.enabled
    stage = Sharpen(False)
    stage.spec = replace(stage.spec, passthrough=(("sharp_top", "enhance_active"),))
    with pytest.raises(EngineError, match="Incompatible"):
        stage.spec.validate_ports()


def test_changed_plan_blocks_old_preflight(tmp_path):
    from manga_remake.application.workflow import Workspace
    from manga_remake.application.batch import execute, preflight
    from tools.reference.cli_checks import fixture
    from manga_remake.__main__ import configured
    work = Workspace(ConfigV2(), tmp_path)
    pairs, _ = work.match(*fixture(tmp_path), "order")
    jobs = preflight(work, pairs, tmp_path/"out")
    work.runner.config = configured(work.runner.config, "bubble", None)
    assert jobs[0].key != preflight(work, pairs, tmp_path/"out")[0].key
    assert execute(work, jobs)["counts"] == {"failed": 1}
    assert work.layout is None


def test_render_identity_ignores_encoding():
    from manga_remake.__main__ import configured
    from manga_remake.pipeline.plan import compile_plan
    cfg = ConfigV2()
    assert compile_plan(cfg) == compile_plan(configured(cfg, None, "jpg"))
    assert compile_plan(cfg) != compile_plan(configured(cfg, "bubble", None))
