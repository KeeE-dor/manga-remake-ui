"""Run production stages against the frozen Rust decisions, using anonymous IDs only."""
import json
from pathlib import Path
import time

import numpy as np

from dataclasses import replace
from manga_remake.domain.config import AlgorithmId, ConfigV2, MatchingConfig
from manga_remake.engines.match import MatchEngine, scan_pages
from manga_remake.inference.onnx_service import OnnxSessionManager
from manga_remake.pipeline.stage import StageContext
from .khl_capture import _count_threshold_and_review_crossings, _git_head_sha


def inventory(root, raw_dir, top_dir, baseline_path):
    baseline = json.loads(baseline_path.read_text(encoding="utf8"))["real_dual_mode"]
    rust = baseline["rust_reference"]
    if not rust["pages"] or _git_head_sha(root) != rust["rs_git_head"]:
        raise ValueError("Rust version or fixture manifest mismatch")
    def ordered(directory, side):
        pages = scan_pages(directory, side, split_spreads=False)
        index = {p.content_fingerprint:p for p in pages}
        if len(index) != len(pages):
            raise ValueError("Duplicate input fingerprints need explicit disambiguation")
        if any(r[side+"_sha256"] not in index for r in rust["pages"]):
            raise FileNotFoundError("missing frozen " + side + " page")
        return [index[r[side+"_sha256"]] for r in rust["pages"]]
    return baseline, ordered(raw_dir, "raw"), ordered(top_dir, "top")


def compare_decisions(ref, decisions, tops):
    indices = {p.page_id:i for i,p in enumerate(tops)}
    rows = []
    for i,(d,expected) in enumerate(zip(decisions,ref,strict=True)):
        chosen = indices.get(d.matched_page)
        status = d.status.value.replace("_","").lower()
        rows.append(dict(raw_idx=i, chosen=chosen, source=d.source.value, locked=d.locked,
                         score=d.score, gap=d.second_best_gap, status=d.status.value, reason=d.reason,
                         candidates=[indices[c.page_id] for c in d.candidates],
                         rust_candidates=[c["cand_idx"] for c in expected["top3"]],
                         passed=bool(i == expected["raw_idx"] and expected["matched_idx"] == chosen
                                     and status == expected["status"].lower())))
    return rows


def check_model(engine, raw, tops, ref, model):
    cfg = MatchingConfig(matcher_id=model,similar_threshold=ref["threshold"])
    ctx = StageContext(ConfigV2(matching=cfg))
    sim = engine.similarity(raw,tops,model)
    before = engine.extracted
    ctx.config = replace(ctx.config, matching=replace(cfg,similar_threshold=1.0))
    engine.run({"raw_pages":raw,"top_pages":tops},ctx)
    ctx.config = replace(ctx.config, matching=cfg)
    result = engine.run({"raw_pages":raw,"top_pages":tops},ctx)
    rows = compare_decisions(ref["decisions"],result["decisions"],tops)
    crossings = _count_threshold_and_review_crossings(sim,ref["sim_matrix"],ref["threshold"])
    rust = np.array(ref["sim_matrix"])
    max_diff = float(np.abs(sim-rust).max())
    top1 = np.array_equal(sim.argmax(1),rust.argmax(1))
    passed = (bool(rows) and all(d["passed"] for d in rows) and max_diff <= .02
              and top1 and crossings == (0,0) and engine.matrix_hit and before == engine.extracted)
    return dict(passed=passed,max_difference=max_diff,top1=top1,crossings=crossings,rows=rows,
                cache_hit=engine.matrix_hit,device=engine.device)


def check_matching(rs_root, raw_dir, top_dir, baseline_path):
    baseline,raw,tops = inventory(rs_root,raw_dir,top_dir,baseline_path)
    rust = baseline["rust_reference"]
    sessions = OnnxSessionManager(models_dir=rs_root/"models")
    engine = MatchEngine(sessions)
    results = {}
    try:
        for key, model in (("suite1_dinov2", AlgorithmId.MATCHER_DINOV2),
                           ("suite2_resnet50", AlgorithmId.MATCHER_RESNET50)):
            results[key] = check_model(engine,raw,tops,rust[key],model)
    finally:
        sessions.release_all()
    return dict(passed=all(x["passed"] for x in results.values()),pages=len(raw),models=results)


def verify_engine(args, run_dir, tests, real_check):
    from tools.verify import _run_pytest_files, _resolve_fixture_dirs, _write_outputs
    from manga_remake.domain.errors import EngineError, ErrorCode
    start = time.monotonic()
    fast = _run_pytest_files(tests)
    root = Path(args.rs_root)
    code = 0 if fast["passed"] else 1
    report = dict(phase=args.phase,profile=args.profile,tests=fast,executed_test_count=fast["executed"])
    if not code and args.profile == "full":
        try:
            if not root.is_dir():
                raise FileNotFoundError("Missing Rust reference")
            baseline = Path(__file__).resolve().parents[2]/"docs/migration/baseline.json"
            live = real_check(root,*_resolve_fixture_dirs(args,root),baseline)
            code = 0 if live["passed"] else 1
            report.update(live=live,reference=_git_head_sha(root))
        except (FileNotFoundError, EngineError, ValueError) as exc:
            missing = isinstance(exc,FileNotFoundError) or getattr(exc,"code",None)==ErrorCode.MISSING_MODEL
            code = 2 if missing else 1
            report.update(error=type(exc).__name__, reason=str(exc)[:200])
    report.update(exit_code=code,elapsed_seconds=round(time.monotonic()-start,3))
    _write_outputs(run_dir,report)
    return code, report
