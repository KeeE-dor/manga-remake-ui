"""Check the six auxiliary 005 configurations in a fresh process per source tree."""
import argparse
import gc
import json
import os
from pathlib import Path


def _run_case(p, sample, models, name, config):
    work = p.Workspace(config, models=models)
    try:
        work.runner.cache = p.BoundedMemoryCache(max_bytes=256 * 2**20)
        pair = p.Pair(sample.raw_ref, sample.top_ref, sample.decision)
        inputs = {"base_rgb": sample.base_rgb, "top_rgb": sample.top_rgb}
        with p.capture_render(work.runner) as evidence:
            out = p.force_recompute_render(work, pair, inputs)
        bundle = p.captured_bundle(out, evidence, locked=pair.decision.locked)
        digest = p.digest_render_result(bundle, graph=work.graph)
        validation = p.validate_effective_render(
            bundle, expected_mode=config.mask.mask_coverage, expect_all_miss=True,
            allow_full_top=name in ("manual_blank", "full_top"),
        )
        devices = dict(zip(bundle["planned_ids"], (r.device for r in out.reports), strict=True))
        if not p._valid_trial(digest, validation):
            raise ValueError((name, validation["reasons"], p.missing_evidence(digest)))
        if name == "force_cpu" and set(devices.values()) != {"cpu"}:
            raise ValueError((name, devices))
        if name == "no_cpu_fallback" and any(
                devices[key] != "cuda" for key in ("align.geometry", "mask.detect_top")):
            raise ValueError((name, devices))
        return digest
    finally:
        work.close()


def check_reference(reference, source, cases):
    if not reference.get("source_sha256") or reference["source_sha256"] == source:
        raise ValueError("Expected a distinct, identified reference source")
    if set(reference.get("cases", {})) != set(cases):
        raise ValueError("Incomplete reference matrix")


def main(argv=None):
    project_root = Path(__file__).resolve().parents[2]
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--src", type=Path, required=True)
    cli.add_argument("--project-root", type=Path, default=project_root)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--reference", type=Path)
    args = cli.parse_args(argv)
    os.environ["MANGA_BENCH_SRC"] = str(args.src.resolve())
    from tools.reference import perf_algorithm as p

    source = p.verified_source_digest(args.src)
    cases = p._secondary_matrix_configs()
    if args.reference:
        if args.reference.resolve() == args.out.resolve():
            raise ValueError("Cannot overwrite the reference")
        reference = json.loads(args.reference.read_text(encoding="utf8"))
        check_reference(reference, source, cases)
    sample = p._select_cold_sample(project_root=args.project_root, raw_dir=None, top_dir=None,
                                   page_id="target_005", synthetic_only=False)
    if sample.meta.get("target_id") != "005":
        raise ValueError("Missing verified 005 pair")
    rows = {}
    for name, config in cases.items():
        digest = _run_case(p, sample, args.project_root / "models", name, config)
        if args.reference:
            result = p.compare_digests(reference["cases"][name], digest, page_id="005")
            if not result["passed"]:
                raise ValueError((name, [m["field"] for m in result["mismatches"]]))
        rows[name] = digest
        print(name, digest["actual_algorithm"], digest["refine_route"], digest["inliers_digest"], flush=True)
        gc.collect()
    if p.verified_source_digest(args.src) != source:
        raise RuntimeError("Source changed during matrix verification")
    p._write_report({"source_sha256": source, "cases": rows, "vram": p._gpu_vram_stats(),
                     "rss": p._peak_rss_bytes()}, args.out)


if __name__ == "__main__":
    main()
