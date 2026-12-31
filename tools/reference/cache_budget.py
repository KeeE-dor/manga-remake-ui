"""A4 real-page replay. Run once per source revision and budget in a fresh process."""
import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import time
from unittest.mock import patch

from manga_remake.application.workflow import Pair, Workspace
from manga_remake.domain.config import ConfigV2, MaskCoverageMode, TopSharpenLevel
from manga_remake.engines.match import pages
from manga_remake.layout import align, runtime
from manga_remake.pipeline import runner, BoundedMemoryCache
from tools.reference import perf_algorithm as perf


def _pairs(args):
    samples, _ = perf._load_baseline_real_samples(args.raw, args.top, args.baseline)
    pairs = {s.meta["target_id"]: Pair(s.raw_ref, s.top_ref, s.decision) for s in samples}
    return {key: pairs[key] for key in ("005", "006", "045")}


class ProbeCache(BoundedMemoryCache):
    """Log lookups independently of the report, including genuine eviction misses."""

    def __init__(self, budget):
        super().__init__(max_bytes=budget * 2**20)
        self.lookups = {}

    def get(self, key):
        value = super().get(key)
        self.lookups[key.stage_id] = value is not None
        return value


def _plan(graph):
    return [dict(id=s.stage_id, enabled=s.enabled, inputs=list(s.inputs), outputs=list(s.outputs))
            for s in graph.ordered_specs]


def _expected_hits(row):
    dirty = set()
    expected = []
    lookups = row["lookups"]
    plan = row["plan"]
    ids = [s["id"] for s in plan]
    if not perf._matches_plan(ids, ids) or (row["force"] and row["force"] not in ids):
        raise ValueError("Invalid render plan")
    for spec in plan:
        key = spec["id"]
        forced = key == row["force"] or bool(dirty.intersection(spec["inputs"]))
        if forced:
            dirty.update(spec["outputs"])
        if (key in lookups) != (spec["enabled"] and not forced):
            raise ValueError("Unexpected lookup for " + key)
        hit = lookups.get(key, False)
        if key == "enhance.top" and "enhance.clean_oob" in ids and hit:
            raise ValueError("Cached a transient source view")
        expected.append(hit)
    return expected


def _instrument(stack, work, counts):
    def timed(obj, name, label):
        fn = getattr(obj, name)

        def wrapped(*args, **kwargs):
            key = label or current[0]
            counts[key] += 1
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                counts[key + "_ms"] += (time.perf_counter() - start) * 1000

        stack.enter_context(patch.object(obj, name, wrapped))

    current = [None]
    work.runner.progress = lambda stage: current.__setitem__(0, stage)
    timed(runtime.Detector, "detect", None)
    timed(align, "_invoke_roma_on_device", "roma")
    timed(pages, "sha256", "file_hash")
    timed(runner, "sha256", "pixel_hash")


def _render(work, pair, counts, label):
    counts.clear()
    cache = work.runner.cache
    cache.lookups.clear()
    with perf.capture_render(work.runner) as evidence:
        start = time.perf_counter()
        out = work.render(pair)
        ms = (time.perf_counter() - start) * 1000
    if out.error:
        raise ValueError(f"{label}: render failed ({out.error.code})")
    raw, _ = evidence
    bundle = perf._build_enriched_bundle(out, align_result=raw["align_result"],
                                         mask_result=raw["mask_result"], locked=pair.decision.locked)
    digest = perf.digest_render_result(bundle, graph=work.graph)
    return dict(label=label, ms=ms, calls=dict(counts), hits=[r.cache_hit for r in out.reports],
                plan=_plan(work.graph), force=work.runner.recompute, lookups=dict(cache.lookups),
                devices=[r.device for r in out.reports], cache=cache.stats(),
                stages=cache.stage_stats() if hasattr(cache, "stage_stats") else {},
                arrays=digest["arrays"], status=out.status.value, warnings=list(out.warnings),
                algorithms=[r.actual_algorithm for r in out.reports], route=bundle["refine_route"])


def _switches(work, pair, counts):
    cfg = work.runner.config
    rows = []
    for mode in (MaskCoverageMode.TEXT_ONLY, MaskCoverageMode.PLAIN_BUBBLE, MaskCoverageMode.TEXT_ONLY):
        work.runner.config = replace(cfg, mask=replace(cfg.mask, mask_coverage=mode))
        rows.append(_render(work, pair, counts, mode.name))
    work.runner.config = replace(cfg, align=replace(cfg.align, top_sharpen=TopSharpenLevel.LIGHT))
    rows.append(_render(work, pair, counts, "sharpen"))
    for stage in ("blend.soft_alpha", "mask.coverage", "align.geometry"):
        work.runner.recompute = stage
        rows.append(_render(work, pair, counts, stage))
    return rows


def run(args):
    pairs = _pairs(args)
    work = Workspace(ConfigV2(), models=args.models)
    counts = Counter()
    trials = []
    with ExitStack() as stack:
        stack.callback(work.close)
        _instrument(stack, work, counts)
        work.runner.cache = ProbeCache(args.budget)
        warm = _render(work, pairs["005"], counts, "warmup")
        switches = _switches(work, pairs["005"], counts)
        work.runner.config = ConfigV2()
        work.runner.recompute = None
        for _ in range(args.rounds):
            work.runner.cache = ProbeCache(args.budget)
            trial = [_render(work, pairs[k], counts, k) for k in ("005", "006", "045", "005")]
            trials.append(trial)
        return dict(budget=args.budget, warmup=warm, trials=trials, switches=switches,
                    returns=perf.compute_stats([t[-1]["ms"] for t in trials]),
                    peak_rss=perf._peak_rss_bytes(), gpu=perf._gpu_vram_stats(),
                    detector_loads=work.layout.detector_load_count, roma_loads=work.layout.roma_load_count)


def _validate_row(row, budget):
    if row["cache"]["bytes"] > budget * 2**20:
        raise ValueError("Cache budget exceeded")
    if len(row["arrays"]) != 7 or not all(row["arrays"].values()):
        raise ValueError("Incomplete automatic render")
    if row["hits"] != _expected_hits(row):
        raise ValueError("Reported hits disagree with lookups")
    hits = dict(zip((s["id"] for s in row["plan"]), row["hits"], strict=True))
    for name in ("roma", "align.geometry", "mask.detect_top"):
        if row["calls"].get(name, 0) != int(not hits["align.geometry" if name == "roma" else name]):
            raise ValueError(f"{row['label']} inconsistent {name} call count")


def _validate_switches(rows, budget):
    # Check the workload independently of cache counters. Eviction can explain a miss, never a stale hit.
    for i, row in enumerate(rows):
        hits = dict(zip((s["id"] for s in row["plan"]), row["hits"], strict=True))
        if not budget and any(hits.values()):
            raise ValueError("Hit with a zero budget")
        if i == 2 and hits["mask.coverage"]:
            raise ValueError("Mode change reused coverage")
        if i == 4 and (hits.get("enhance.sharpen") or hits["blend.soft_alpha"]):
            raise ValueError("Sharpen change reused processed pixels")
        if not budget or row["cache"]["evictions"] or any(
                s.get("oversize") or s.get("protected") for s in row["stages"].values()):
            continue
        split = "enhance.clean_oob" in hits
        for spec in row["plan"]:
            key = spec["id"]
            transient = split and key == "enhance.top"
            wanted = (i in (1, 3, 5) or (i in (2, 4, 6) and key in ("align.geometry", "mask.detect_top"))
                      or (i == 4 and key == "mask.coverage"))
            if i == 5 and key == "blend.soft_alpha":
                wanted = False
            if hits[key] != (wanted and spec["enabled"] and not transient):
                raise ValueError(f"Unexpected reuse on {row['label']}: {key}")


def _validate(report, reference=None):
    switches = report["switches"]
    rows = [report["warmup"], *switches]
    if [r["label"] for r in switches] != [
        "TEXT_ONLY", "PLAIN_BUBBLE", "TEXT_ONLY", "sharpen", "blend.soft_alpha", "mask.coverage", "align.geometry"
    ]:
        raise ValueError("Incomplete cache replay")
    if [r["force"] for r in switches] != [None] * 4 + [r["label"] for r in switches[4:]]:
        raise ValueError("Wrong forced refresh stage")
    _validate_switches(rows, report["budget"])
    for i, j in ((0, 1), (0, 3), (4, 5), (4, 6), (4, 7)):
        if rows[i]["arrays"] != rows[j]["arrays"]:
            raise ValueError(f"Different output on {rows[j]['label']}")
    for trial in report["trials"]:
        if trial[0]["arrays"] != trial[-1]["arrays"]:
            raise ValueError("Different output on page return")
        rows.extend(trial)
    for row in rows:
        _validate_row(row, report["budget"])
    if reference is None:
        return rows
    if reference["budget"] != report["budget"]:
        raise ValueError("Budget mismatch")
    for old, new in zip(_validate(reference), rows, strict=True):
        for key in ("label", "arrays", "status", "warnings", "devices", "route", "algorithms"):
            if old[key] != new[key]:
                raise ValueError(f"{new['label']} changed {key}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "top", "baseline", "models", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=(0, 256, 512, 1024), required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--reference", type=Path, help="Compare each render against a baseline report")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None
    report = run(args)
    _validate(report, reference)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
