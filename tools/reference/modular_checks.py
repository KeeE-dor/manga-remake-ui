"""P10/P11: verified pairs, uncached dual mode and cached replay. Never save images."""
from dataclasses import replace
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import json

import numpy as np

from manga_remake.application.workflow import Pair, Workspace
from manga_remake.domain import ConfigV2, PageRef, PairDecision
from manga_remake.domain.config import TopSharpenLevel
from manga_remake.engines.mask import MaskEngine
from manga_remake.layout import enhance, align
from manga_remake.pipeline import BoundedMemoryCache, CancelToken, NoopCache
from manga_remake.pipeline.plan import apply_preset
from .mask_checks import _samples, _diff, _legacy_scripts_path, blend_soft_alpha_exact

ROOT = Path(__file__).resolve().parents[2]


def _run(work, pair, inputs, mode, level):
    preset = json.loads((ROOT / "presets" / (mode + ".json")).read_text(encoding="utf8"))
    cfg = apply_preset(ConfigV2(), preset)
    work.runner.config = replace(cfg, align=replace(cfg.align, top_sharpen=level))
    return work.render_inputs(pair, CancelToken(), inputs)


def _compare(legacy, work, pair, inputs, mode, level):
    observed = {}
    original = MaskEngine.run

    def capture(stage, data, ctx):
        output = original(stage, data, ctx)
        observed.update(data, **output)
        return output

    with patch.object(MaskEngine, "run", capture), patch.object(
            enhance, "_apply_top_sharpen", wraps=enhance._apply_top_sharpen) as sharp:
        out = _run(work, pair, inputs, mode, level)
        assert sharp.call_count == int(bool(level))
    assert not any(r.cache_hit or r.fallback_reason for r in out.reports[1:])
    cfg, aligned = work.runner.config, observed["align_result"]
    base, top = inputs["base_rgb"], aligned.aligned_top
    mask, text = legacy.compose(base, top, observed["raw_layout"], observed["translated"],
                                aligned.warped_prior, valid_bounds=aligned.valid_mask,
                                mask_expand=cfg.mask.mask_expand, mask_coverage=cfg.mask.mask_coverage)
    processed = legacy._clean_oob_pixels(base, legacy._apply_top_sharpen(top, level), aligned.valid_mask, mask)
    alpha = np.where(mask >= 128, np.uint8(255), np.uint8(0))
    expected = blend_soft_alpha_exact(base, processed, alpha)
    diffs = [_diff(alpha, out.layers.mask), _diff(text, observed["mask_result"].text_mask),
             _diff(processed, out.layers.top), _diff(expected, out.layers.flattened)]
    changed = _diff(base, expected)
    assert not any(diffs) and changed and pair.decision.locked
    return dict(mode=mode, level=int(level), diff_px=diffs, changed=changed,
                device=out.reports[0].device, sharp_calls=sharp.call_count)


def _replay(work, pair, inputs):
    work.runner.cache = BoundedMemoryCache(max_bytes=512 << 20)
    detector = work.layout.get_detector()
    with patch.object(align, "_run_roma_match", wraps=align._run_roma_match) as roma, patch.object(
            detector, "detect", wraps=detector.detect) as detect:
        first, other, again = [_run(work, pair, inputs, mode, TopSharpenLevel.OFF)
                               for mode in ("text", "bubble", "text")]
    assert (roma.call_count, detect.call_count) == (1, 2)
    assert other.reports[0].cache_hit and other.reports[1].cache_hit and again.reports[-1].cache_hit
    assert _diff(first.layers.mask, other.layers.mask) > 0
    assert _diff(first.layers.flattened, again.layers.flattened) == 0
    return dict(roma=roma.call_count, detections=detect.call_count, cache=work.runner.cache.stats())


def verify(root, manifest_root=ROOT):
    start = monotonic()
    private = json.loads((manifest_root / ".local/p5-samples.json").read_text(encoding="utf8"))
    samples = _samples(Path(private["raw_dir"]), Path(private["top_dir"]),
                       manifest_root / "docs/migration/baseline.json")
    with _legacy_scripts_path(root):
        import koharu_layout as legacy
    work = Workspace(ConfigV2(), root / "models")
    rows = {}
    try:
        for key, base, top in samples:
            a, b = [PageRef(side, key, key, side) for side in ("raw", "top")]
            pair = Pair(a, b, PairDecision.manual(a.page_id, b.page_id))
            inputs = dict(base_rgb=base, top_rgb=top)
            work.runner.cache = NoopCache()
            cases = [_compare(legacy, work, pair, inputs, mode, level) for mode in ("text", "bubble")
                     for level in (TopSharpenLevel.OFF, TopSharpenLevel.MEDIUM)]
            rows[key] = dict(cases=cases, replay=_replay(work, pair, inputs))
            if len(rows) == 2:
                break
        assert set(rows) == {"005", "006"}
        return dict(rows=rows, elapsed_s=round(monotonic()-start, 2))
    finally:
        work.close()
