"""P4 boundary: coarse diagnostics plus the exact input to the P5 detector."""
from dataclasses import dataclass
from hashlib import sha256
import time

import numpy as np

from ...domain.config import AlgorithmId as Id, encode_khl1_options
from ...domain.errors import EngineError, ErrorCode, PipelineStage, WARN_ALIGN_FALLBACK, WARN_ALIGN_NEEDS_REVIEW
from ...domain.types import AlignResult, StageReport, _require_rgb_u8
from ...inference.ctd import predict_prob_map
from ...inference.manifest import load_models_manifest
from ...inference.device import check_provider_policy, emit_inference_log, inference_failure, provider_key
from ...layout import protocol
from ...pipeline.stage import StageSpec
from ...pipeline.operations import Steps
from .coarse import coarse_align

STAGE = PipelineStage.ALIGN


@dataclass
class Prepared:
    image: np.ndarray
    valid: np.ndarray
    prior: np.ndarray | None
    raw: list
    details: dict
    device: str
    failure: str | None = None
    backup: tuple | None = None


def _ctd(manager, rgb, cfg, token):
    token.check_cancelled(STAGE)
    try:
        session = manager.get_session("ctd.onnx")
        return predict_prob_map(session.session, rgb, tiled_inference=cfg.tiled_inference,
                                tile_size=cfg.tile_size, tile_overlap=cfg.tile_overlap)
    except EngineError:
        raise
    except Exception as exc:
        token.check_cancelled(STAGE)
        raise inference_failure(STAGE, "CTD inference failed", exc) from exc


def _flags(base, top, split, manual, roma):
    flags = protocol.FLAG_ALIGN_OPTIONS
    if roma:
        flags |= protocol.FLAG_ROMA
    if manual:
        flags |= protocol.FLAG_ALIGN_ONLY
    if base.shape != top.shape:
        flags |= protocol.FLAG_NATIVE_TOP
    if split:
        flags |= protocol.FLAG_NATIVE_TOP_PRIOR
    return flags


def _local(image, prior, mode, failure=None):
    valid = np.ones(image.shape[:2], bool)
    return Prepared(image, valid, prior, [], dict(mode=mode, flags=0, in_bounds_pct=100.), "cpu", failure)


def _report(coarse, prepared, config, elapsed, coarse_ms, page):
    m = coarse.metrics
    review = m["mae_after"] > m["review_threshold"]
    poor = m["mae_after"] > 32
    reason = prepared.failure or coarse.reason
    warnings = [WARN_ALIGN_FALLBACK] if reason else []
    if review or poor or reason:
        warnings.append(WARN_ALIGN_NEEDS_REVIEW)
    grade = "poor" if poor else "warning" if warnings else "good"
    valid_px = int(np.count_nonzero(prepared.valid))
    total_px = int(prepared.valid.size)
    detail = dict(
        coarse=m, coarse_ms=coarse_ms, coarse_reason=coarse.reason,
        grade=grade, refinement=prepared.details,
        raw_objs=int(sum(map(len, prepared.raw or ()))),
        prior_used=prepared.prior is not None,
        prior_px=int(np.count_nonzero(prepared.prior >= 128)) if prepared.prior is not None else 0,
        valid_px=valid_px, total_px=total_px,
        in_bounds_pct=round(100.0 * valid_px / max(1, total_px), 2),
    )
    return StageReport(page, STAGE, config.align.algorithm_id, coarse.route, prepared.device,
                       elapsed, tuple(warnings), reason, details=detail)


class AlignmentEngine:
    def __init__(self, manager, layout, *, model_digest=None):
        self.manager = manager
        self.layout = layout
        if model_digest is None:
            manifest = load_models_manifest()
            hashes = "".join(v.sha256 for k, v in manifest.items() if k.startswith(("ctd.", "xfeat_", "roma.", "koharu.")))
            model_digest = sha256(hashes.encode()).hexdigest()
        version = f"3:{model_digest}:{provider_key(manager)}:{provider_key(layout)}"
        self.spec = StageSpec("align.geometry", version, STAGE, ("base_rgb", "top_rgb"),
                              ("align_result", "raw_layout", "ctd_backup"), device_requirement=layout.requested_device,
                              nullable=("raw_layout", "ctd_backup"),
                              lock_reason="必需的几何对齐阶段，为后续分割和合成提供底图坐标系输入")

    def _refine(self, base, selected, prior, native_prior, manual, ctx, steps):
        cfg, token = ctx.config, ctx.cancel_token
        opts = protocol._parse_align_options(encode_khl1_options(cfg.align, cfg.mask))
        roma = cfg.mask.roma_refine
        flags = _flags(base, selected, native_prior is not None, manual, roma)
        token.check_cancelled(STAGE)
        start = time.monotonic()
        raw = steps.run("layout.base", lambda image: self.layout.get_detector().detect(image), base)
        raw_ms = round((time.monotonic() - start) * 1000)
        token.check_cancelled(STAGE)
        args = (base, selected, raw, opts, prior, native_prior, roma, token)
        if hasattr(self.layout, "prepare_components"):
            output = self.layout.prepare_components(*args, steps=steps)
        else:
            output = self.layout.prepare_alignment(*args)
        image, valid, details, ms, tone, merged = output
        details.update(raw_ms=raw_ms, roma_ms=ms, tone_status=tone, flags=flags)
        return Prepared(image, valid, merged, raw, details, self.layout.actual_device)

    def _prepare(self, base, top, processed, ctx, steps):
        cfg, token = ctx.config.mask, ctx.cancel_token
        manual = cfg.manual_mode or cfg.model_id == Id.MASK_BLANK_PROJECT
        roma = cfg.koharu_layout and cfg.roma_refine
        if cfg.model_id == Id.MASK_FULL_TOP and not manual:
            return _local(processed, None, "full_top")
        if manual and not roma:
            return _local(processed, None, "align_only")
        if not manual:
            check_provider_policy(self.manager, ctx.config, STAGE)
        if cfg.koharu_layout:
            check_provider_policy(self.layout, ctx.config, STAGE)
        prior = (np.zeros(base.shape[:2], np.uint8) if manual
                 else steps.run("ctd.base", _ctd, self.manager, base, cfg, token))
        selected = top if roma else processed
        second = None if manual else steps.run("ctd.top", _ctd, self.manager, selected, cfg, token)
        if not roma:
            prior, second = steps.run("align.prior", np.maximum, prior, second), None
        if not cfg.koharu_layout:
            return _local(processed, prior, "ctd_direct")
        try:
            prepared = self._refine(base, selected, prior, second, manual, ctx, steps)
            if not manual:
                prepared.backup = (processed, prior)
            return prepared
        except (EngineError, RuntimeError, FileNotFoundError) as error:
            if isinstance(error, EngineError) and error.code != ErrorCode.EXTERNAL_TOOL_FAILED:
                raise
            token.check_cancelled(STAGE)
            if not ctx.config.resource.allow_cpu_fallback or not self.layout.allow_cpu_fallback:
                if isinstance(error, EngineError):
                    raise
                raise inference_failure(STAGE, "Layout alignment failed", error) from error
            if second is not None:
                dual = steps.run("ctd.top", _ctd, self.manager, processed, cfg, token)
                prior = steps.run("align.prior", np.maximum, prior, dual)
            reason = type(error).__name__
            emit_inference_log("warning", "alignment_layout_failed", error=reason, manual=manual)
            return _local(processed, prior, "align_only" if manual else "ctd_fallback", reason)

    def run(self, inputs, ctx):
        start = time.monotonic()
        ctx.cancel_token.check_cancelled(STAGE)
        base, top = (_require_rgb_u8(inputs[key], key, STAGE) for key in self.spec.inputs)
        if not base.size or not top.size:
            raise EngineError(STAGE, ErrorCode.INVALID_SHAPE, "Empty alignment image")
        if ctx.config.align.algorithm_id != Id.ALIGN_DIRECT_RESIZE:
            check_provider_policy(self.manager, ctx.config, STAGE)
        steps = Steps(ctx.config, ctx.cancel_token, STAGE)
        coarse = coarse_align(base, top, self.manager, ctx, steps=steps)
        coarse_ms = round((time.monotonic()-start)*1000)
        ctx.cancel_token.check_cancelled(STAGE)
        prepared = self._prepare(base, top, coarse.image, ctx, steps)
        ctx.cancel_token.check_cancelled(STAGE)
        elapsed = round((time.monotonic()-start)*1000)
        report = _report(coarse, prepared, ctx.config, elapsed, coarse_ms, inputs.get("page_id"))
        report.details["operations"] = steps.records
        route = prepared.details["mode"]
        metrics = {k: v for k, v in prepared.details.items() if isinstance(v, (int, float))}
        result = AlignResult(prepared.image, prepared.valid, "base_to_top_sampling", route,
                             warped_prior=prepared.prior, metrics=metrics, report=report)
        emit_inference_log("info", "alignment_complete", coarse=coarse.route, route=route,
                           elapsed_ms=elapsed, warning_codes=report.warning_codes)
        return dict(align_result=result, raw_layout=prepared.raw, ctd_backup=prepared.backup, report=report,
                    cacheable=prepared.failure is None)
