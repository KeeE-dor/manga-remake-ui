"""P12 operation contracts, default deltas and state isolation."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from PIL import Image

from manga_remake.domain.config import AlgorithmId as Id, ConfigV2, MaskConfig, load_config_json
from manga_remake.domain.errors import EngineError, ErrorCode
from manga_remake.domain.types import MaskResult, PageRef, PairDecision, PageLayers, VersionGuard
from manga_remake.engines.align.coarse import Coarse, coarse_align
from manga_remake.engines.blend import BlendEngine, apply_manual_mask
from manga_remake.engines.mask import build_page_graph
from manga_remake.engines.match import MatchEngine
from manga_remake.export import encode
from manga_remake.inference.layout_service import _post_align_top
from manga_remake.layout import enhance, mask
from manga_remake.pipeline import BoundedMemoryCache, CancelToken, SerialPipelineRunner, StageContext
from manga_remake.pipeline.operations import Steps
from manga_remake.pipeline.plan import BUILTINS, Module, compile_plan
from manga_remake.storage.files import config_dict, image_bytes, json_bytes
from tools.reference.component_checks import override, strong_only
from tools.reference.synthetic_gen import build_synthetic_scenarios


@pytest.fixture(autouse=True)
def registry():
    with patch.dict(BUILTINS._items):
        yield


def change(cfg, slot, fn):
    BUILTINS.register(Module(slot, "example", fn))
    return override(cfg, slot, "example")


def test_feature_score_assignment_and_lock():
    raw, top = [[PageRef(side, str(i), str(i), side+str(i)) for i in range(2)] for side in ("r", "t")]
    pages = dict(raw_pages=raw, top_pages=top)
    features = Mock(return_value=np.tile(np.eye(2, dtype=np.float32), (2, 1)))
    cfg = change(ConfigV2(), "match.features", features)
    engine = MatchEngine(None)
    assert engine.run(pages, StageContext(cfg))["decisions"][0].matched_page == top[0].page_id
    cfg = change(cfg, "match.score", lambda a, b: a @ b[::-1].T)
    assert engine.run(pages, StageContext(cfg))["decisions"][0].matched_page == top[1].page_id
    engine.manual.pair(raw[0].page_id, top[0].page_id)
    pinned = engine.run(pages, StageContext(cfg))["decisions"][0]
    assert pinned.locked and pinned.matched_page == top[0].page_id
    assert engine.matrix_hit and features.call_count == 1
    for strategy in ("name", "order"):
        match = MatchEngine(None, strategy=strategy).run(pages, StageContext(cfg))
        assert match["decisions"][0].matched_page == top[0].page_id
    features.assert_called_once()


def test_coarse_and_prior_replacements():
    base = np.zeros((32, 32, 3), np.uint8)
    native = np.full((48, 48, 3), 42, np.uint8)
    cfg = ConfigV2(mask=MaskConfig(model_id=Id.MASK_FULL_TOP))
    cfg = change(cfg, "align.coarse", lambda *_: Coarse(native[:32, :32], "crop"))
    result = coarse_align(base, native, None, StageContext(cfg))
    assert result.route == "crop" and result.metrics["mae_after"] == 42
    cfg = change(cfg, "align.tone", lambda a, b, valid, mode: (b, "identity"))
    cfg = change(cfg, "align.prior", lambda a, b: b)
    valid = np.ones(base.shape[:2], bool)
    valid[:8] = False
    prior = np.full(valid.shape, 12, np.uint8)
    args = (enhance, base, result.image, valid, {}, {"tone_match": False}, prior, prior + 10)
    top, bounds, status, merged = _post_align_top(*args, steps=Steps(cfg))
    assert top is result.image and status == "identity" and bounds.any()
    np.testing.assert_array_equal(merged, np.where(bounds, 22, 0))


def test_dynamic_graph_replaces_only_pruning():
    sample = build_synthetic_scenarios()["text_shift"]
    detector = SimpleNamespace(device="cpu", detect=Mock(side_effect=[sample.raw_objs, sample.top_objs]))
    prepare = Mock(return_value=(sample.top, sample.valid_bounds, {"mode": "identity"}, 0, "off", sample.prior))
    layout = SimpleNamespace(requested_device="cpu", actual_device="cpu", allow_cpu_fallback=True,
                             get_detector=lambda: detector, prepare_alignment=prepare)
    graph = build_page_graph(None, layout)
    a, b = [PageRef(k, "1", "1", k) for k in ("raw", "top")]
    prior = Mock(return_value=sample.prior)
    cfg = change(change(ConfigV2(), "ctd.base", prior), "ctd.top", prior)
    runner = SerialPipelineRunner(cfg, cache=BoundedMemoryCache())

    def run(active):
        runner.config = active
        outcome = runner.run_page(graph, a, PairDecision.manual(a.page_id, b.page_id),
                                  dict(base_rgb=sample.base, top_rgb=sample.top),
                                  VersionGuard("p12", 1, 0), matched_ref=b)
        assert not outcome.error, outcome.error
        return outcome

    before = run(cfg)
    custom = change(cfg, "mask.prune", strong_only)
    assert load_config_json(json_bytes(config_dict(custom)).decode()).operations == custom.operations
    assert compile_plan(cfg).digest != compile_plan(custom).digest
    after = run(custom)
    assert [r.cache_hit for r in after.reports[:3]] == [True, True, False]
    assert after.reports[2].details["operations"][-1]["implementation"] == "example"
    assert not np.array_equal(before.layers.mask, after.layers.mask)
    again = run(override(custom, "mask.prune", "builtin"))
    np.testing.assert_array_equal(before.layers.flattened, again.layers.flattened)
    assert again.reports[-1].cache_hit and prepare.call_count == 1
    assert prior.call_count == detector.detect.call_count == 2


def test_page_stats_cancel_retry_and_thread_isolation():
    samples = build_synthetic_scenarios()
    def compose(key, steps=None):
        x = samples[key]
        return mask.compose_result(x.base, x.top, x.raw_objs, x.top_objs, x.prior, x.valid_bounds, steps=steps)

    token = CancelToken()
    def cancel(*args):
        token.cancel()
        return mask._rooms(*args)

    steps = Steps(change(ConfigV2(), "mask.rooms", cancel), token)
    with pytest.raises(EngineError) as exc:
        compose("text_shift", steps)
    assert exc.value.code == ErrorCode.CANCELLED
    keys = ["text_shift", "multi_panel"] * 3
    refs = {key: compose(key) for key in set(keys)}
    assert refs["text_shift"][2] != refs["multi_panel"][2]
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(compose, keys))
    assert len({id(r[2]) for r in results}) == len(keys)
    for result, key in zip(results, keys):
        assert result[2] == refs[key][2]
        np.testing.assert_array_equal(result[0], refs[key][0])
        np.testing.assert_array_equal(result[1], refs[key][1])
    assert not hasattr(mask, "_LAST_COMPOSE_STATS")


def test_manual_alpha_and_encoder_delta():
    alpha = np.arange(256, dtype=np.uint8).reshape(16, 16)
    base = np.full((16, 16, 3), 17, np.uint8)
    top = np.full_like(base, 208)
    edited = apply_manual_mask(PageLayers(base, top, None, flattened=top), alpha)
    expected = (17 * 255 + alpha.astype(int) * 191 + 127) // 255
    np.testing.assert_array_equal(edited.flattened[..., 0], expected)
    out = ConfigV2().output
    for fmt in ("webp", "png"):
        with Image.open(BytesIO(encode(edited.flattened, fmt, out))) as decoded:
            np.testing.assert_array_equal(np.asarray(decoded), edited.flattened)
    jpeg = image_bytes(edited.flattened, "JPEG", quality=out.jpeg_quality, subsampling=0)
    assert encode(edited.flattened, "jpg", out) == jpeg
    assert not edited.flattened.flags.writeable


@pytest.mark.parametrize("source,slot", [
    (Id.MASK_BLANK_PROJECT, "blend.blank"),
    (Id.MASK_FULL_TOP, "blend.full"),
    ("koharu_highres+hybrid", "blend.binary"),
])
def test_blend_implementation_switch(source, slot):
    base = np.zeros((2, 2, 3), np.uint8)
    top = np.full_like(base, 71)
    alpha = None if slot == "blend.full" else np.zeros((2, 2), np.uint8)
    if slot == "blend.binary":
        alpha[0, 0] = 255
    result = MaskResult(alpha, None, None, source, (2, 2))
    data = dict(base_rgb=base, processed_top=top, mask_result=result)
    stage = BlendEngine()
    normal = stage.run(data, StageContext(ConfigV2()))
    expected = top if alpha is None else np.where(alpha[..., None] != 0, top, base)
    np.testing.assert_array_equal(normal["layers"].flattened, expected)
    cfg = change(ConfigV2(), slot, lambda a, b, m: 255 - b)
    alternate = stage.run(data, StageContext(cfg))
    assert alternate["report"].details["operations"][0]["slot"] == slot
    np.testing.assert_array_equal(alternate["layers"].flattened, 255 - top)


def test_bad_replacement_fails_at_its_boundary():
    cfg = change(ConfigV2(), "mask.rooms", Mock(side_effect=RuntimeError("test fault")))
    steps = Steps(cfg)
    with pytest.raises(EngineError) as exc:
        steps.run("mask.rooms", mask._rooms)
    assert "mask.rooms" in str(exc.value)
    assert steps.records[0]["status"] == "failed"
    with pytest.raises(ValueError, match="Unknown module/version"):
        compile_plan(replace(cfg, operations=(("mask.rooms", "example", "2"),)))
    with pytest.raises(EngineError):
        replace(cfg, operations=cfg.operations * 2)
