"""Deterministic serial pipeline runner with stale-commit protection."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import time
from typing import Any

import numpy as np

from ..domain.config import ConfigV2
from ..inference.device import emit_inference_log
from ..domain.errors import EngineError, ErrorCode, PipelineStage, warning_requires_review
from ..domain.types import (
    BatchSummary,
    CropRegion,
    PageBusinessStatus,
    PageLayers,
    PageOutcome,
    PageRef,
    PairDecision,
    StageReport,
    VersionGuard,
)
from .cache import (
    BoundedMemoryCache,
    CacheBackend,
    NoopCache,
    StageCacheKey,
    align_params_fingerprint,
    export_params_fingerprint,
    mask_params_fingerprint,
    match_params_fingerprint,
)
from .stage import CancelToken, PipelineGraph, StageContext, StageSpec


class VersionedCommitSink:
    """Commits page outcomes only when the active `VersionGuard` matches exactly."""

    def __init__(self) -> None:
        self._active: dict[Any, VersionGuard] = {}
        self.committed: dict[Any, PageOutcome] = {}
        self.stale_rejected: int = 0

    def register(self, page_id: Any, guard: VersionGuard) -> None:
        self._active[page_id] = guard

    def commit(self, outcome: PageOutcome) -> bool:
        expected = self._active.get(outcome.page_id)
        if expected is None or not expected.matches(outcome.guard):
            self.stale_rejected += 1
            return False
        self.committed[outcome.page_id] = outcome
        return True


def _params_hash_for_stage(stage: PipelineStage, config: ConfigV2) -> str:
    if stage == PipelineStage.MATCH:
        return match_params_fingerprint(config)
    if stage == PipelineStage.ALIGN:
        return align_params_fingerprint(config)
    if stage == PipelineStage.SEGMENT:
        return mask_params_fingerprint(config)
    if stage == PipelineStage.BLEND:
        return config.output.blend_id
    if stage == PipelineStage.ENHANCE:
        return f"{int(config.align.top_sharpen)}:{int(config.align.top_denoise)}"
    return export_params_fingerprint(config)


def _page_input_fingerprints(page_ref, decision, matched_ref, inputs, ctx):
    """Bind references to actual decoded pixels, even with missing or stale file metadata."""
    mp = decision.matched_page
    if page_ref.page_id != decision.raw_page or (matched_ref is not None and matched_ref.page_id != mp):
        raise EngineError(PipelineStage.MATCH, ErrorCode.INPUT_CHANGED, "Pair and supplied page IDs differ")
    raw = page_ref.page_id
    guard = ctx.version_guard
    fps = [raw.source_root_id, raw.relative_path, raw.region.value, str(page_ref.path), page_ref.content_fingerprint,
           mp.source_root_id, mp.relative_path, mp.region.value,
           f"gpu={ctx.config.resource.use_gpu_directml}"]
    if guard is not None:
        fps.append(f"revision={guard.page_version}:{guard.edit_version}")
    if matched_ref is not None:
        fps.extend((str(matched_ref.path), matched_ref.content_fingerprint))
    if isinstance(ctx.cache, NoopCache):
        return tuple(fps)
    for key in ("base_rgb", "top_rgb"):
        image = inputs.get(key)
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or not image.size:
            ctx.cache = NoopCache()
            return ()
        pixels = np.ascontiguousarray(image)
        fps.append(f"{key}:{pixels.shape}:{sha256(pixels).hexdigest()}")
    return tuple(fps)


def _readonly(value):
    if isinstance(value, np.ndarray):
        value = value.view()
        value.flags.writeable = False
    return value


def _check_outputs(spec, result):
    if not isinstance(result, dict):
        raise EngineError(spec.pipeline_stage, ErrorCode.INVALID_SHAPE, f"{spec.stage_id}: expected mapping")
    for name in spec.outputs:
        if name not in result or (result[name] is None and name not in spec.nullable):
            raise EngineError(spec.pipeline_stage, ErrorCode.INVALID_SHAPE, f"{spec.stage_id}: missing output {name}")
        if name == "layers" and (not isinstance(result[name], PageLayers) or result[name].flattened is None):
            raise EngineError(spec.pipeline_stage, ErrorCode.INVALID_SHAPE, f"{spec.stage_id}: incomplete layers")


def _invoke_stage(stage, state, ctx):
    spec = stage.spec
    inputs = {name: state[name] for name in spec.inputs}
    if not spec.enabled:
        emit_inference_log("info", "stage_bypassed", stage=spec.stage_id)
        return {out: _readonly(inputs[src]) for out, src in spec.passthrough}
    try:
        return stage.run(inputs, ctx)
    except EngineError:
        raise
    except Exception as exc:
        # Third-party providers use multiple exception hierarchies. Keep the failure on this page.
        ctx.cancel_token.check_cancelled(spec.pipeline_stage)
        code = ErrorCode.EXTERNAL_TOOL_FAILED if isinstance(exc, RuntimeError) else ErrorCode.OTHER
        raise EngineError(spec.pipeline_stage, code, f"{spec.stage_id} failed",
                          source_chain=(f"{type(exc).__name__}: {exc}",)) from exc


class SerialPipelineRunner:
    """Runs batch matching and per-page stage graphs deterministically on one thread."""

    def __init__(
        self,
        config: ConfigV2,
        cache: CacheBackend | None = None,
        simulated: bool = False,
    ) -> None:
        self.config = config
        self.cache: CacheBackend = cache if cache is not None else BoundedMemoryCache()
        self.simulated = simulated
        self.progress = None
        self.recompute = None

    def run_batch_match(
        self,
        raw_pages: list[PageRef],
        top_pages: list[PageRef],
        match_stage: Any,
        cancel_token: CancelToken | None = None,
    ) -> tuple[list[PairDecision], StageReport]:
        token = cancel_token or CancelToken()
        token.check_cancelled(PipelineStage.MATCH)
        ctx = StageContext(
            config=self.config,
            cancel_token=token,
            cache=self.cache,
            simulated=self.simulated,
        )
        key = StageCacheKey(
            stage_id=match_stage.spec.stage_id,
            stage_version=match_stage.spec.version,
            input_fingerprints=(
                *(f"raw:{p.page_id}:{p.content_fingerprint}" for p in raw_pages),
                "|",
                *(f"top:{p.page_id}:{p.content_fingerprint}" for p in top_pages),
            ),
            crop_region=CropRegion.FULL.value,
            coord_space="batch",
            model_digest=self.config.matching.matcher_id,
            params_hash=match_params_fingerprint(self.config),
            device_key="cpu",
        )
        cache_decisions = getattr(match_stage, "cache_decisions", True)
        cached = self.cache.get(key) if cache_decisions else None
        if cached is not None:
            decisions, cached_report = cached
            return decisions, StageReport(
                page_id=None,
                stage=PipelineStage.MATCH,
                requested_algorithm=cached_report.requested_algorithm,
                actual_algorithm=cached_report.actual_algorithm,
                device=cached_report.device,
                elapsed_ms=0.0,
                warning_codes=cached_report.warning_codes,
                cache_hit=True,
                simulated=self.simulated,
                details=dict(cached_report.details),
            )
        t0 = time.perf_counter()
        out = match_stage.run({"raw_pages": raw_pages, "top_pages": top_pages}, ctx)
        elapsed = (time.perf_counter() - t0) * 1000.0
        decisions: list[PairDecision] = out["decisions"]
        report = out.get("report") or StageReport(
            page_id=None,
            stage=PipelineStage.MATCH,
            requested_algorithm=self.config.matching.matcher_id,
            actual_algorithm=self.config.matching.matcher_id,
            device="cpu",
            elapsed_ms=elapsed,
            cache_hit=False,
            simulated=self.simulated,
        )
        if cache_decisions:
            self.cache.put(key, (decisions, report))
        return decisions, report

    def run_page(
        self,
        graph: PipelineGraph,
        page_ref: PageRef,
        decision: PairDecision,
        initial_inputs: dict[str, Any],
        guard: VersionGuard,
        cancel_token: CancelToken | None = None,
        reused: bool = False,
        sink: VersionedCommitSink | None = None,
        matched_ref: PageRef | None = None,
    ) -> PageOutcome:
        page_id = page_ref.page_id
        if decision.excluded:
            return self._finish(PageOutcome(page_id, PageBusinessStatus.EXCLUDED, guard), sink)
        if decision.matched_page is None:
            return self._finish(PageOutcome(page_id, PageBusinessStatus.UNPAIRED, guard), sink)
        if reused:
            return self._finish(PageOutcome(page_id, PageBusinessStatus.REUSED, guard), sink)

        token = cancel_token or CancelToken()
        ctx = StageContext(self.config, token, self.cache, version_guard=guard, simulated=self.simulated)
        return self._execute_page(graph, page_ref, decision, initial_inputs, matched_ref, ctx, sink)

    def _execute_page(self, graph, page_ref, decision, initial_inputs, matched_ref, ctx, sink):
        page_id, guard, token = page_ref.page_id, ctx.version_guard, ctx.cancel_token
        state = dict(initial_inputs)
        reports: list[StageReport] = []
        warnings: list[str] = []
        producers = {}
        dirty = set()

        try:
            token.check_cancelled(PipelineStage.ALIGN, page_id=page_id)
            input_fps = _page_input_fingerprints(page_ref, decision, matched_ref, state, ctx)
            for spec in graph.ordered_specs:
                refresh = (
                    self.recompute in (True, "*")
                    or spec.stage_id == self.recompute
                    or bool(dirty.intersection(spec.inputs))
                )
                if refresh:
                    dirty.update(spec.outputs)
                token.check_cancelled(spec.pipeline_stage, page_id=page_id)
                parents = (
                    ()
                    if isinstance(ctx.cache, NoopCache)
                    else tuple(f"{name}:{producers.get(name, 'input')}" for name in spec.inputs)
                )
                if self.progress:
                    self.progress(spec.stage_id)
                outputs, report, key_digest = self._run_stage(
                    graph, spec, state, page_ref, input_fps, ctx, parents, refresh
                )
                state.update(outputs)
                reports.append(report)
                warnings.extend(report.warning_codes)
                producers.update(dict.fromkeys(spec.outputs, key_digest))
        except EngineError as exc:
            status = PageBusinessStatus.CANCELLED if exc.code == ErrorCode.CANCELLED else PageBusinessStatus.FAILED
            error = exc.with_page_id(page_id) if exc.page_id is None else exc
            emit_inference_log("warning", "page_interrupted", stage=error.stage.value, code=error.code.value,
                               page_fp=sha256(page_ref.content_fingerprint.encode()).hexdigest()[:12], status=status.value)
            return self._finish(
                PageOutcome(page_id, status, guard, tuple(reports), error=error, warnings=tuple(warnings)),
                sink,
            )

        layers = state.get("layers")
        layers = replace(layers, reports=tuple(reports)) if isinstance(layers, PageLayers) else None
        needs_review = any(warning_requires_review(w) for w in warnings)
        status = PageBusinessStatus.NEEDS_REVIEW if needs_review else PageBusinessStatus.COMPLETED
        return self._finish(
            PageOutcome(page_id, status, guard, tuple(reports), layers=layers, warnings=tuple(warnings)),
            sink,
        )

    def _stage_key(self, stage, page_ref, input_fingerprints, upstream_keys):
        spec = stage.spec
        fingerprint = getattr(stage, "params_fingerprint", None)
        return StageCacheKey(
            stage_id=spec.stage_id,
            stage_version=repr((spec.version, spec.enabled, spec.passthrough, spec.outputs, spec.nullable, spec.port_types)),
            input_fingerprints=input_fingerprints,
            crop_region=page_ref.region.value,
            coord_space="base_aligned",
            model_digest=spec.stage_id,
            params_hash=fingerprint(self.config) if fingerprint else _params_hash_for_stage(spec.pipeline_stage, self.config),
            upstream_keys=upstream_keys,
            device_key=spec.device_requirement,
        )

    def _run_stage(
        self,
        graph: PipelineGraph,
        spec: StageSpec,
        state: dict[str, Any],
        page_ref: PageRef,
        input_fingerprints: tuple[str, ...],
        ctx: StageContext,
        upstream_keys: tuple[str, ...],
        refresh=False,
    ) -> tuple[dict[str, Any], StageReport, str]:
        if not set(spec.inputs).issubset(state):
            raise EngineError(spec.pipeline_stage, ErrorCode.INVALID_SHAPE, f"{spec.stage_id}: missing inputs")
        stage = graph.stages[spec.stage_id]
        use_cache = not isinstance(ctx.cache, NoopCache)
        key = self._stage_key(stage, page_ref, input_fingerprints, upstream_keys) if use_cache else None
        key_digest = key.digest() if key is not None else ""
        cached = None if not use_cache or refresh or not spec.enabled else ctx.cache.get(key)
        if cached is not None:
            outputs, report = cached
            _check_outputs(spec, outputs)
            ctx.cache_hits += 1
            hit_report = replace(report, page_id=page_ref.page_id, elapsed_ms=0.0, cache_hit=True,
                                 simulated=self.simulated, details=dict(report.details))
            return outputs, hit_report, key_digest

        t0 = time.perf_counter()
        ctx.refresh = refresh
        raw_out = _invoke_stage(stage, state, ctx)
        ctx.cancel_token.check_cancelled(spec.pipeline_stage, page_ref.page_id)
        elapsed = (time.perf_counter() - t0) * 1000.0
        _check_outputs(spec, raw_out)
        report = raw_out.get("report")
        if report is None:
            report = StageReport(page_ref.page_id, spec.pipeline_stage, spec.stage_id,
                                 spec.stage_id if spec.enabled else "passthrough", spec.device_requirement, elapsed, simulated=self.simulated)
        elif report.page_id is None:
            report = replace(report, page_id=page_ref.page_id)
        filtered = {k: raw_out[k] for k in spec.outputs if k in raw_out}
        if not raw_out.get("cacheable", True) or report.fallback_reason:
            # All downstream keys describe the healthy path, never a transient fallback.
            ctx.cache = NoopCache()
        elif use_cache and spec.enabled and not raw_out.get("transient_view"):
            ctx.cache.put(key, (filtered, report))
        return filtered, report, key_digest

    @staticmethod
    def _finish(outcome: PageOutcome, sink: VersionedCommitSink | None) -> PageOutcome:
        if sink is not None:
            sink.commit(outcome)
        return outcome

    @staticmethod
    def summarize(outcomes: list[PageOutcome] | tuple[PageOutcome, ...]) -> BatchSummary:
        summary = BatchSummary.from_outcomes(outcomes)
        summary.validate()
        return summary
