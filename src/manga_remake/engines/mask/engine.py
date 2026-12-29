"""P5 stages. All inputs use base coordinates, including the already merged prior."""
import time

import cv2
import numpy as np

from ...domain.config import AlgorithmId as Id
from ...domain.errors import EngineError, ErrorCode, PipelineStage
from ...domain.types import MaskResult, StageReport, _require_rgb_u8, as_readonly_view
from ...inference.device import check_provider_policy, emit_inference_log, inference_failure
from ...inference.ctd import predict_prob_map
from ...layout import enhance, mask
from ...pipeline.cache import align_params_fingerprint
from ...pipeline.stage import StageSpec

SEG = PipelineStage.SEGMENT
ENH = PipelineStage.ENHANCE
CTD_ROUTES = ("ctd_direct", "ctd_fallback")


def _mode(cfg):
    return Id.MASK_BLANK_PROJECT if cfg.manual_mode else cfg.model_id


def _report(ctx, stage, start, actual, *, device="cpu", warnings=(), reason=None, **details):
    ctx.cancel_token.check_cancelled(stage)
    ms = round((time.monotonic() - start) * 1000)
    emit_inference_log("warning" if warnings or reason else "info", "mask_stage_complete", algorithm=actual,
                       device=device, elapsed_ms=ms, reason=reason, warning_codes=warnings, **details)
    requested = _mode(ctx.config.mask) if stage == SEG else "enhance.top"
    return StageReport(None, stage, requested, actual, device, ms, warnings, reason, details=details)


class DetectionStage:
    """Detect once before sharpening. On worker failure use the original coarse CTD path."""
    params_fingerprint = staticmethod(align_params_fingerprint)

    def __init__(self, manager, layout):
        self.manager, self.layout = manager, layout
        self.spec = StageSpec("mask.detect_top", "1", SEG, ("align_result", "ctd_backup"),
                              ("translated", "detection_failure"), device_requirement=layout.requested_device)

    def _fallback(self, inputs, ctx, error):
        if isinstance(error, EngineError) and error.code != ErrorCode.EXTERNAL_TOOL_FAILED:
            raise error
        ctx.cancel_token.check_cancelled(SEG)
        if not ctx.config.resource.allow_cpu_fallback or not self.layout.allow_cpu_fallback:
            if isinstance(error, EngineError):
                raise error
            raise inference_failure(SEG, "Top detection failed", error) from error
        coarse, prior = inputs["ctd_backup"]
        cfg = ctx.config.mask
        if cfg.roma_refine:
            check_provider_policy(self.manager, ctx.config, SEG)
            session = self.manager.get_session("ctd.onnx").session
            dual = predict_prob_map(session, coarse, tiled_inference=cfg.tiled_inference,
                                    tile_size=cfg.tile_size, tile_overlap=cfg.tile_overlap)
            prior = np.maximum(prior, dual)
        return coarse, prior, type(error).__name__

    def run(self, inputs, ctx):
        start = time.monotonic()
        ctx.cancel_token.check_cancelled(SEG)
        aligned = inputs["align_result"]
        failure, translated, device = None, None, "cpu"
        if _mode(ctx.config.mask) == Id.MASK_HYBRID_TEXT_BUBBLE and aligned.route not in CTD_ROUTES:
            check_provider_policy(self.layout, ctx.config, SEG)
            try:
                detector = self.layout.get_detector()
                translated = detector.detect(aligned.aligned_top)
                device = str(detector.device)
            except (EngineError, RuntimeError, FileNotFoundError, cv2.error) as error:
                failure = self._fallback(inputs, ctx, error)
            else:
                from ...layout.runtime import _trim_cuda_cache
                _trim_cuda_cache(detector)
        report = _report(ctx, SEG, start, "detect_top" if translated is not None else "skip_top",
                         device=device, reason=failure[2] if failure else None,
                         top_objs=sum(map(len, translated or [])))
        return dict(translated=translated, detection_failure=failure, report=report, cacheable=not failure)


def _coverage(inputs, ctx, aligned, shape):
    cfg = ctx.config.mask
    mode = _mode(cfg)
    if mode == Id.MASK_FULL_TOP:
        return None, None, mode, (), None
    if mode == Id.MASK_BLANK_PROJECT:
        return np.zeros(shape, np.uint8), None, mode, (), None
    if mode != Id.MASK_HYBRID_TEXT_BUBBLE:
        raise EngineError(SEG, ErrorCode.INVALID_CONFIG, "Unknown mask mode")
    failure = inputs["detection_failure"]
    prior = failure[1] if failure else aligned.warped_prior
    if prior is None:
        raise EngineError(SEG, ErrorCode.MISSING_MODEL, "Missing automatic CTD prior")
    if failure or aligned.route in CTD_ROUTES:
        dilated = cv2.dilate(prior, np.ones((11, 11), np.uint8))
        if failure or aligned.route == "ctd_fallback":
            reason = failure[2] if failure else getattr(aligned.report, "fallback_reason", None)
            return dilated, None, "ctd_fallback", ("segment.koharu_fallback_ctd",), reason
        return dilated, None, "ctd_dual", (), None
    raw, translated = inputs["raw_layout"], inputs["translated"]
    if not raw or not translated:
        raise EngineError(SEG, ErrorCode.INVALID_SHAPE, "Missing layout groups")
    cover, text = mask.compose(inputs["base_rgb"], aligned.aligned_top, raw, translated, prior,
                               valid_bounds=aligned.valid_mask, mask_expand=cfg.mask_expand,
                               mask_coverage=cfg.mask_coverage)
    warnings = () if any(map(len, raw)) and any(map(len, translated)) else ("overlay.no_layout",)
    return cover, text, "koharu_highres+hybrid", warnings, None


class MaskEngine:
    spec = StageSpec("mask.coverage", "1", SEG,
                     ("base_rgb", "align_result", "raw_layout", "translated", "detection_failure"),
                     ("mask_result",))

    def run(self, inputs, ctx):
        start = time.monotonic()
        ctx.cancel_token.check_cancelled(SEG)
        aligned = inputs["align_result"]
        base = _require_rgb_u8(inputs["base_rgb"], "base", SEG)
        if base.shape != aligned.aligned_top.shape:
            raise EngineError(SEG, ErrorCode.INVALID_SHAPE, "Unaligned mask inputs")
        shape = base.shape[:2]
        cover, text, source, warnings, reason = _coverage(inputs, ctx, aligned, shape)
        oob = None
        if cover is not None and source != Id.MASK_BLANK_PROJECT:
            cover = cv2.threshold(cover, 127, 255, cv2.THRESH_BINARY)[1]
            if text is not None:
                oob = np.where(aligned.valid_mask, np.uint8(0), cover)
        report = _report(ctx, SEG, start, source, warnings=warnings, reason=reason,
                         coverage=int(ctx.config.mask.mask_coverage), expand=int(ctx.config.mask.mask_expand),
                         mask_px=int(np.count_nonzero(cover)), oob_px=int(np.count_nonzero(oob)))
        result = MaskResult(cover, text, oob, source, shape, report)
        return dict(mask_result=result, report=report, cacheable=source != "ctd_fallback")


class EnhancementStage:
    spec = StageSpec("enhance.top", "1", ENH,
                     ("base_rgb", "align_result", "mask_result", "detection_failure"), ("processed_top",))

    def run(self, inputs, ctx):
        start = time.monotonic()
        ctx.cancel_token.check_cancelled(ENH)
        aligned, result = inputs["align_result"], inputs["mask_result"]
        failure = inputs["detection_failure"]
        top = failure[0] if failure else aligned.aligned_top
        manual_worker = result.source == Id.MASK_BLANK_PROJECT and aligned.route != "align_only"
        level = ctx.config.align.top_sharpen
        active = result.text_mask is not None or manual_worker
        if active:
            sharp = enhance._apply_top_sharpen(top, level)
            top = enhance._clean_oob_pixels(inputs["base_rgb"], sharp, aligned.valid_mask, result.coverage_mask)
        report = _report(ctx, ENH, start, "sharpen_clean_oob" if active else "passthrough",
                         sharpen=int(level) if active else 0)
        return dict(processed_top=as_readonly_view(top), report=report)
