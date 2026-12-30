"""P12 real-page replacement example. Return counters only, never write pixels."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from manga_remake.application.workflow import Pair, Workspace
from manga_remake.domain import ConfigV2, PageRef, PairDecision
from manga_remake.inference.layout_service import LayoutInferenceService
from manga_remake.layout import align
from manga_remake.pipeline import BoundedMemoryCache, CancelToken
from manga_remake.pipeline.plan import BUILTINS, TEMPLATE, Module, apply_preset
from .mask_checks import _samples, _diff


def strong_only(cover, plain, strong):
    """Deliberately strict diagnostic policy, not a production preset."""
    return cover & (plain | strong)


def override(cfg, slot, name):
    row = dict(slot=slot, implementation=name, version="1")
    return apply_preset(cfg, dict(schema_version=1, template=TEMPLATE, overrides=[row]))


def _switch(work, pair, inputs):
    work.runner.cache = BoundedMemoryCache(max_bytes=512 << 20)
    detector = work.layout.get_detector()
    with patch.dict(BUILTINS._items), patch.object(align, "_run_roma_match", wraps=align._run_roma_match) as roma, \
            patch.object(detector, "detect", wraps=detector.detect) as detect:
        BUILTINS.register(Module("mask.prune", "example.strong_only", strong_only))
        before = work.render_inputs(pair, CancelToken(), inputs)
        work.runner.config = override(work.runner.config, "mask.prune", "example.strong_only")
        changed = work.render_inputs(pair, CancelToken(), inputs)
        work.runner.config = override(work.runner.config, "mask.prune", "builtin")
        restored = work.render_inputs(pair, CancelToken(), inputs)
    assert (roma.call_count, detect.call_count) == (1, 2)
    assert [r.cache_hit for r in changed.reports[:3]] == [True, True, False]
    assert restored.reports[-1].cache_hit
    assert _diff(before.layers.flattened, restored.layers.flattened) == 0
    delta = _diff(before.layers.mask, changed.layers.mask)
    assert delta > 0
    return dict(roma=roma.call_count, detections=detect.call_count, changed_mask_px=delta, restored_diff=0)


def verify(root, manifest_root):
    private = json.loads((manifest_root / ".local/p5-samples.json").read_text(encoding="utf8"))
    samples = _samples(Path(private["raw_dir"]), Path(private["top_dir"]),
                       manifest_root / "docs/migration/baseline.json")
    key, base, top = next(iter(samples))
    a, b = [PageRef(side, key, key, side) for side in ("raw", "top")]
    pair = Pair(a, b, PairDecision.manual(a.page_id, b.page_id))
    work = Workspace(ConfigV2(), root / "models")
    try:
        # Bind the same lazy service before instrumenting its first detection.
        work.layout = LayoutInferenceService(work.models, **work.options)
        return {key: _switch(work, pair, dict(base_rgb=base, top_rgb=top))}
    finally:
        work.close()
