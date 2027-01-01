"""Application services shared by the CLI and Qt."""
import os
from functools import partial
from inspect import signature
from dataclasses import dataclass, replace
from pathlib import Path

from ..domain.errors import EngineError, ErrorCode, PipelineStage
from ..domain.types import CropRegion, MatchStatus, PairDecision, PageRef, VersionGuard
from ..engines.match import load_rgb, scan_pages
from ..engines.match.pages import fingerprint_pages
from ..engines.match.feature_cache import FeatureCache
from ..pipeline.plan import BUILTINS, compile_plan, verify_extensions
from ..pipeline.operations import Steps
from ..inference.manifest import resolve_models_dir
from ..pipeline import BoundedMemoryCache, CancelToken, SerialPipelineRunner
from ..storage.files import atomic, digest, json_bytes, read_json, log

REGIONS = {CropRegion.FULL: "Full"}


def _match_progress(callback):
    if callback is None:
        return None
    try:
        signature(callback).bind('match', 1, 1)
    except (TypeError, ValueError):
        # Legacy pipeline listeners accept only a stage ID.
        return None

    def report(stage, current, total, page):
        path = page.path if isinstance(page, PageRef) else page
        filename = path.name if path else page.display_name
        callback(f'match:{stage}:{filename}', current, total)

    return report


@dataclass(frozen=True)
class Pair:
    raw: PageRef
    top: PageRef | None
    decision: PairDecision
    manual_choice: bool = False

    @property
    def explicit_lock(self):
        return self.top is not None and self.decision.locked and not self.manual_choice


def match_state(pairs, raw_dir, top_dir, previous=None):
    state = dict(previous or {})
    items, excluded = [], []
    old = {(r["raw_relative_path"], r["raw_region"]): r for r in state.get("items", [])}
    for pair in pairs:
        a, b, d = pair.raw, pair.top, pair.decision
        row = dict(old.get((a.relative_path, REGIONS[a.region]), {}))
        row.update(raw_relative_path=a.relative_path, raw_region=REGIONS[a.region],
                   matched_relative_path=b.relative_path if b else None,
                   matched_region=REGIONS[b.region] if b else None,
                   source=d.source.name.title().replace("_", ""), similarity=d.score,
                   locked=d.locked, status=d.status.value, raw_sha=a.content_fingerprint,
                   top_sha=b.content_fingerprint if b else None)
        items.append(row)
        if d.excluded:
            excluded.append(dict(relative_path=a.relative_path, region=REGIONS[a.region]))
    state.update(version=1, raw_dir=str(Path(raw_dir).resolve()), candidate_dir=str(Path(top_dir).resolve()),
                 items=items, excluded=excluded)
    return state


def _lookup(pages, path, region, fingerprint):
    if not path:
        return None
    key = (Path(path).as_posix(), region or "Full")
    page = pages.get(key)
    if not page or fingerprint and fingerprint != page.content_fingerprint:
        raise EngineError(PipelineStage.SCAN, ErrorCode.INPUT_CHANGED, f"输入已变化 {path}")
    return page


@dataclass(frozen=True)
class PlanFailure:
    relative_path: str
    error: EngineError
    roots: tuple[Path, Path]


def _plan_pair(row, raws, candidates, excluded):
    a = _lookup(raws, row["raw_relative_path"], row["raw_region"], row.get("raw_sha"))
    b = _lookup(candidates, row.get("matched_relative_path"), row.get("matched_region"), row.get("top_sha"))
    if a is None:
        raise ValueError("Missing raw page")
    target = b.page_id if b else None
    status = MatchStatus(row["status"]) if row.get("status") else (MatchStatus.CONFIRMED if b else MatchStatus.UNMATCHED)
    if row.get("locked") or row.get("source") == "Manual":
        decision = PairDecision.manual(a.page_id, target, status)
    elif row.get("source") == "ByOrder":
        decision = replace(PairDecision.by_order(a.page_id, target), status=status)
    else:
        decision = PairDecision.auto(a.page_id, target, row.get("similarity"), status=status)
    skip = (a.relative_path, REGIONS[a.region]) in excluded
    return Pair(a, b, replace(decision, excluded=skip))


def read_plan(path, *, isolate=False):
    path = Path(path).resolve()
    state = read_json(path)
    regions = [r.get(k) for r in state["items"] for k in ("raw_region", "matched_region")]
    regions.extend(e["region"] for e in state.get("excluded", []))
    if any(region not in (None, "Full") for region in regions):
        raise ValueError("匹配方案包含非整页记录，请重新匹配")
    raw = Path(state.get("raw_dir", path.parent.parent))
    tops = Path(state["candidate_dir"])
    def index(root, side):
        pages = scan_pages(root, side, recursive=True, skip_unreadable=isolate)
        return {(p.relative_path, "Full"): p for p in pages}
    raws, candidates = index(raw, "raw"), index(tops, "top")
    excluded = {(Path(e["relative_path"]).as_posix(), e["region"]) for e in state.get("excluded", [])}
    pairs = []
    for row in state["items"]:
        try:
            pairs.append(_plan_pair(row, raws, candidates, excluded))
        except EngineError as exc:
            if not isolate or exc.code != ErrorCode.INPUT_CHANGED:
                raise
            pairs.append(PlanFailure(row["raw_relative_path"], exc, (raw, tops)))
            log("error", "plan_page_failed", stage=exc.stage.value, code=exc.code.value)
    if not pairs:
        raise ValueError("Empty match plan")
    return pairs


def save_state(path, obj, overwrite=False):
    path = Path(path)
    atomic(path, json_bytes(obj), digest(path) if overwrite and path.exists() else None)


class Workspace:
    def __init__(self, config, models=None):
        self.models = resolve_models_dir(models)
        self.runner = SerialPipelineRunner(config)
        self.plan_digest = None
        self.manager = self.layout = self.graph = None
        self.match_cache = BoundedMemoryCache(max_entries=4096)
        force_cpu = os.environ.get("MANGA_LAYOUT_FORCE_CPU") == "1"
        if force_cpu:
            log("info", "workspace_forced_cpu")
        self.options = dict(requested_device="auto" if config.resource.use_gpu_directml and not force_cpu else "cpu",
                            allow_cpu_fallback=config.resource.allow_cpu_fallback)

    def sessions(self):
        if not self.manager:
            from ..inference.onnx_service import OnnxSessionManager
            self.manager = OnnxSessionManager(self.models, **self.options)
        return self.manager

    def close(self):
        if isinstance(self.match_cache, FeatureCache):
            self.match_cache.close()
        if self.layout:
            self.layout.release_all()
        if self.manager:
            self.manager.release_all()
        self.manager = self.layout = self.graph = None
        self.match_cache = BoundedMemoryCache(max_entries=4096)

    def match(self, raw, top, strategy, *, manual=None, token=None, outputs=(),
              excluded_raw=(), preview=None, feature_folder=None, with_matrix=False):
        m = self.runner.config.matching
        opts = dict(output_dirs=outputs, cancel_token=token)
        steps = Steps(self.runner.config, token, PipelineStage.SCAN)
        report = _match_progress(self.runner.progress)
        early = (preview is not None and strategy in ("name", "order")
                 and not {"match.scan", "match.simple"}.intersection(steps.bound))
        scan = partial(scan_pages, progress=report)
        if early:
            scan = partial(scan, metadata_only=True)
        pages = steps.run("match.scan", scan, raw, "raw", recursive=m.raw_recursive, **opts)
        candidates = steps.run("match.scan", scan, top, "top", recursive=m.top_recursive, **opts)
        if not pages or not candidates:
            raise ValueError("目录中未找到可用图像")
        if excluded_raw:
            pages = tuple(page for page in pages if (page.path, page.region) not in excluded_raw)
            if not pages:
                empty = ([], () if early else candidates)
                return (*empty, None) if with_matrix else empty
        if strategy == "model" and feature_folder is not None and not isinstance(self.match_cache, FeatureCache):
            self.match_cache = FeatureCache(feature_folder)
        algorithm = m.matcher_id if strategy == "model" else strategy
        factory = BUILTINS.resolve("match.pages", algorithm).factory
        engine = factory(self.sessions() if strategy == "model" else None, strategy=strategy,
                         manual=manual, cache=self.match_cache, progress=report)
        decisions, _ = self.runner.run_batch_match(pages, candidates, engine, token)
        if early:
            labels = {page.page_id: page.display_name for page in candidates}
            preview(tuple((page.display_name, labels.get(d.matched_page, ""))
                          for page, d in zip(pages, decisions, strict=True)))
            pages, candidates = fingerprint_pages(pages, candidates, token)
        lookup = {p.page_id: p for p in candidates}
        pairs = [Pair(a, lookup.get(d.matched_page), d) for a, d in zip(pages, decisions, strict=True)]
        if with_matrix:
            return pairs, candidates, engine.last_matrix
        return pairs, candidates

    def render(self, pair, token=None):
        token = token or CancelToken()
        token.check_cancelled(PipelineStage.ALIGN)
        inputs = dict(base_rgb=load_rgb(pair.raw), top_rgb=load_rgb(pair.top))
        return self.render_inputs(pair,token,inputs)

    def _model_time(self):
        return sum(getattr(service, "model_load_sec", 0.0) for service in (self.manager, self.layout))

    def render_inputs(self,pair,token,inputs):
        load_before = self._model_time()
        token.check_cancelled(PipelineStage.ALIGN)
        verify_extensions(self.runner.config)
        plan = compile_plan(self.runner.config)
        if self.layout is None:
            from ..inference.layout_service import LayoutInferenceService
            self.layout = LayoutInferenceService(self.models, **self.options)
        if hasattr(self.layout, "configure_koharu"):
            self.layout.configure_koharu(self.runner.config.resource.effective_koharu_percent)
        if self.graph is None or self.plan_digest != plan.digest:
            self.graph = plan.build(self.sessions(), self.layout, self.runner.config)
            self.plan_digest = plan.digest
            log("info", "page_plan_compiled", digest=plan.digest, stages=len(plan.modules))
        out = self.runner.run_page(self.graph, pair.raw, pair.decision, inputs,
                                   VersionGuard("render", 1, 0), token, matched_ref=pair.top)
        if out.error:
            raise out.error
        if out.layers is None:
            raise ValueError("No renderable layers")
        loaded = max(0.0, self._model_time() - load_before)
        log("info", "page_rendered", status=out.status.value, model_load_sec=loaded)
        return replace(out, model_load_sec=loaded)
