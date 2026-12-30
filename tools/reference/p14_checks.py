"""Portable synthetic contract checks. Does not load models or modify shipped code."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def source_digest(root):
    h = sha256()
    for path in sorted(root.rglob("*.py")):
        h.update(path.relative_to(root).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def compare(cfg):
    import numpy as np
    from manga_remake.domain.types import AlignResult
    from manga_remake.engines.mask import MaskEngine
    from manga_remake.engines.blend import BlendEngine
    from manga_remake.pipeline import StageContext
    base = np.zeros((24, 24, 3), np.uint8)
    top = np.full_like(base, 20)
    prior = np.zeros(base.shape[:2], np.uint8)
    aligned = AlignResult(top, prior == 0, "base_to_top_sampling", "ctd_direct", warped_prior=prior)
    inputs = dict(base_rgb=base, align_result=aligned, detection_failure=None, processed_top=top)
    ctx = StageContext(cfg)
    inputs.update(MaskEngine().run(inputs, ctx))
    return BlendEngine().run(inputs, ctx)["layers"], inputs["report"]


def filters(cfg):
    import numpy as np
    from manga_remake.pipeline.runner import _invoke_stage
    from manga_remake.pipeline.plan import compile_plan
    from manga_remake.pipeline import StageContext
    graph = compile_plan(cfg).build(None, SimpleNamespace(requested_device="cpu"), cfg)
    state = dict(selected_top=np.full((3, 4, 3), 20, np.uint8), enhance_active=True)
    for spec in graph.ordered_specs:
        if spec.reorder_group:
            state.update(_invoke_stage(graph.stages[spec.stage_id], state, StageContext(cfg)))
    return int(state["sharp_top"][0, 0, 0])


def verify(samples):
    import numpy as np
    from manga_remake.domain.config import ConfigV2, TopSharpenLevel
    from manga_remake.pipeline.manager import apply_reorder
    from manga_remake.pipeline.plugins import bind, enable, scan
    from manga_remake.pipeline.plan import BUILTINS, apply_preset, export_preset, compile_plan
    cfg = ConfigV2()
    baseline, _ = compare(cfg)
    assert len(scan(samples)) == 4
    ids = ("stats", "rectangle", "add", "multiply")
    extensions = enable([samples / name for name in ids])
    try:
        stats, report = compare(bind(cfg, extensions[:1]))
        assert np.array_equal(stats.flattened, baseline.flattened)
        assert report.details["operations"][-1]["statistics"]["ratio"] == 0
        rect = bind(cfg, extensions[:2])
        saved = export_preset(rect, include_params=True)
        layer, report = compare(apply_preset(cfg, saved))
        expected = np.zeros((24, 24), bool)
        expected[5:14, 3:10] = True
        assert np.array_equal(layer.mask > 0, expected)
        assert np.array_equal((layer.flattened != baseline.flattened).any(axis=2), expected)
        assert report.details["operations"][-1]["statistics"]["covered"] == 63
        start = bind(replace(cfg, align=replace(cfg.align, top_sharpen=TopSharpenLevel.MEDIUM)), extensions[2:])
        reverse = apply_reorder(start, "enhance.filter", 4)
        assert (filters(start), filters(reverse)) == (60, 50)
        assert compile_plan(start).digest != compile_plan(reverse).digest
    finally:
        for ext in extensions:
            BUILTINS._items.pop((ext.slot, ext.name))
    try:
        apply_preset(cfg, saved)
    except ValueError as exc:
        assert "local." in str(exc)
    else:
        raise AssertionError("Missing implementation accepted")
    assert np.array_equal(compare(cfg)[0].flattened, baseline.flattened)
    return dict(stats_diff=0, rect_pixels=63, order=[60, 50], restored_diff=0, missing_blocked=True)


if __name__ == "__main__":
    root, samples = map(Path, sys.argv[1:])
    sys.path.insert(0, str(root / "src"))
    src = root / "src/manga_remake"
    before = source_digest(src)
    results = verify(samples)
    assert source_digest(src) == before
    print(json.dumps(dict(core_sha256=before, **results)))
