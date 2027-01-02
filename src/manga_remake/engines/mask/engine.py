"""P5 stages. All inputs use base coordinates, including the already merged prior."""
import time
from types import MappingProxyType

import cv2
import numpy as np

from ...domain.config import AlgorithmId as Id
from ...domain.errors import EngineError, ErrorCode, PipelineStage
from ...domain.types import MaskResult, StageReport, _require_rgb_u8, as_readonly_view
from ..align.coarse import coarse_align
from ..align.engine import DeferredCoarse
from ...inference.device import check_provider_policy, emit_inference_log, inference_failure
from ...inference.ctd import predict_prob_map
from ...layout import apex_mask, enhance, mask
from ...pipeline.cache import align_params_fingerprint
from ...pipeline.stage import StageSpec
from ...pipeline.operations import Steps

SEG = PipelineStage.SEGMENT
ENH = PipelineStage.ENHANCE
CTD_ROUTES = ("ctd_direct", "ctd_fallback")


def _mode(cfg):
    return Id.MASK_BLANK_PROJECT if cfg.manual_mode else cfg.model_id


def _obj_count(objs) -> int:
    if objs is None:
        return 0
    if hasattr(objs, "obj_count"):
        return int(objs.obj_count)
    return int(sum(map(len, objs)))


def _report(ctx, stage, start, actual, *, device="cpu", warnings=(), reason=None, **details):
    ctx.cancel_token.check_cancelled(stage)
    ms = round((time.monotonic() - start) * 1000)
    emit_inference_log("warning" if warnings or reason else "info", "mask_stage_complete", algorithm=actual,
                       device=device, elapsed_ms=ms, reason=reason, warning_codes=warnings, **details)
    requested = _mode(ctx.config.mask) if stage == SEG else "enhance.top"
    return StageReport(None, stage, requested, actual, device, ms, warnings, reason, details=details)


def _backup_ctd(manager, coarse, cfg, token):
    token.check_cancelled(SEG)
    session = manager.get_session("ctd.onnx").session
    return predict_prob_map(session, coarse, small_text_enhancement=cfg.small_text_enhancement,
                            tiled_inference=cfg.tiled_inference,
                            tile_size=cfg.tile_size, tile_overlap=cfg.tile_overlap)


class DetectionStage:
    """Detect once before sharpening. On worker failure use the original coarse CTD path."""
    params_fingerprint = staticmethod(align_params_fingerprint)

    def __init__(self, manager, layout):
        self.manager, self.layout = manager, layout
        self.spec = StageSpec("mask.detect_top", "1", SEG, ("align_result", "ctd_backup"),
                              ("translated", "detection_failure"), device_requirement=layout.requested_device,
                              nullable=("translated", "detection_failure"),
                              lock_reason="必需的译图版面检测阶段，为蒙版生成提供对齐后文本/气泡证据")

    def _fallback(self, inputs, ctx, error, steps):
        if isinstance(error, EngineError) and error.code != ErrorCode.EXTERNAL_TOOL_FAILED:
            raise error
        ctx.cancel_token.check_cancelled(SEG)
        if not ctx.config.resource.allow_cpu_fallback or not self.layout.allow_cpu_fallback:
            if isinstance(error, EngineError):
                raise error
            raise inference_failure(SEG, "Top detection failed", error) from error
        coarse, prior = inputs["ctd_backup"]
        cfg = ctx.config.mask
        if isinstance(coarse, DeferredCoarse):
            if ctx.config.align.algorithm_id != Id.ALIGN_DIRECT_RESIZE:
                check_provider_policy(self.manager, ctx.config, SEG)
            coarse = coarse_align(coarse.base_rgb, coarse.top_rgb, self.manager, ctx, steps=steps).image
        if cfg.roma_refine:
            check_provider_policy(self.manager, ctx.config, SEG)
            dual = steps.run("ctd.top", _backup_ctd, self.manager, coarse, cfg, ctx.cancel_token)
            prior = steps.run("align.prior", np.maximum, prior, dual)
        return coarse, prior, type(error).__name__

    def run(self, inputs, ctx):
        start = time.monotonic()
        ctx.cancel_token.check_cancelled(SEG)
        aligned = inputs["align_result"]
        steps = Steps(ctx.config, ctx.cancel_token, SEG)
        failure, translated, device = None, None, "cpu"
        mode = _mode(ctx.config.mask)
        if mode == Id.MASK_APEX_D1 and aligned.route not in CTD_ROUTES:
            check_provider_policy(self.layout, ctx.config, SEG)
            detector = None if "layout.top" in steps.bound else self.layout.get_apex_detector()
            translated = steps.run("layout.top", detector.detect_detail if detector else None, aligned.aligned_top)
            device = str(detector.device) if detector else "custom"
            from ...layout.runtime import _trim_cuda_cache
            if detector is not None:
                _trim_cuda_cache(detector)
        elif mode == Id.MASK_HYBRID_TEXT_BUBBLE and aligned.route not in CTD_ROUTES:
            check_provider_policy(self.layout, ctx.config, SEG)
            try:
                detector = None if "layout.top" in steps.bound else self.layout.get_detector()
                translated = steps.run("layout.top", detector.detect if detector else None, aligned.aligned_top)
                device = str(detector.device) if detector else "custom"
            except (EngineError, RuntimeError, FileNotFoundError, cv2.error) as error:
                failure = self._fallback(inputs, ctx, error, steps)
            else:
                from ...layout.runtime import _trim_cuda_cache
                if detector is not None:
                    _trim_cuda_cache(detector)
        report = _report(ctx, SEG, start, "detect_top" if translated is not None else "skip_top",
                         device=device, reason=failure[2] if failure else None,
                         top_objs=_obj_count(translated), operations=steps.records)
        return dict(translated=translated, detection_failure=failure, report=report, cacheable=not failure)


def _coverage(inputs, ctx, aligned, shape, steps, stats, *, layout=None):
    cfg = ctx.config.mask
    mode = _mode(cfg)
    if mode == Id.MASK_FULL_TOP:
        return None, None, mode, (), None
    if mode == Id.MASK_BLANK_PROJECT:
        return np.zeros(shape, np.uint8), None, mode, (), None
    if mode == Id.MASK_APEX_D1:
        raw, translated = inputs["raw_layout"], inputs["translated"]
        if raw is None or translated is None:
            raise EngineError(SEG, ErrorCode.INVALID_SHAPE, "Missing apexD1 detections")
        zoom_predictor = None
        if cfg.apex_zoom_recheck and layout is not None:
            zoom_predictor = layout.get_apex_detector().predict_crop_detail
        cover, text, counters = apex_mask.compose_apex_result(
            inputs["base_rgb"], aligned.aligned_top, raw, translated,
            valid_bounds=aligned.valid_mask, zoom_recheck=cfg.apex_zoom_recheck,
            zoom_predictor=zoom_predictor, mask_expand_px=cfg.mask_expand_px,
        )
        stats.update(counters)
        source = "apex_d1+zoom" if cfg.apex_zoom_recheck else "apex_d1"
        warnings = () if raw.obj_count and translated.obj_count else ("overlay.no_layout",)
        return cover, text, source, warnings, None
    if mode != Id.MASK_HYBRID_TEXT_BUBBLE:
        raise EngineError(SEG, ErrorCode.INVALID_CONFIG, "Unknown mask mode")
    failure = inputs["detection_failure"]
    prior = failure[1] if failure else aligned.warped_prior
    if prior is None:
        raise EngineError(SEG, ErrorCode.MISSING_MODEL, "Missing automatic CTD prior")
    if failure or aligned.route in CTD_ROUTES:
        dilated = cv2.dilate(prior, np.ones((11, 11), np.uint8))
        dilated = mask.adjust_mask_pixels(dilated, cfg.mask_expand_px, aligned.valid_mask)
        if failure or aligned.route == "ctd_fallback":
            reason = failure[2] if failure else getattr(aligned.report, "fallback_reason", None)
            return dilated, None, "ctd_fallback", ("segment.koharu_fallback_ctd",), reason
        return dilated, None, "ctd_dual", (), None
    raw, translated = inputs["raw_layout"], inputs["translated"]
    if not raw or not translated:
        raise EngineError(SEG, ErrorCode.INVALID_SHAPE, "Missing layout groups")
    cover, text, counters = mask.compose_result(inputs["base_rgb"], aligned.aligned_top, raw, translated, prior,
                               valid_bounds=aligned.valid_mask, mask_expand=cfg.mask_expand,
                               mask_coverage=cfg.mask_coverage, steps=steps, mask_expand_px=cfg.mask_expand_px)
    stats.update(counters)
    warnings = () if any(map(len, raw)) and any(map(len, translated)) else ("overlay.no_layout",)
    return cover, text, "koharu_highres+hybrid", warnings, None


def _count_objs_in_valid(raw_layout, translated, valid_mask) -> int:
    from ...layout.geometry import _as_roi
    h, w = valid_mask.shape[:2]
    count = 0
    for groups in (raw_layout, translated):
        if hasattr(groups, "norm_mask"):
            if np.any(groups.norm_mask & valid_mask):
                count += max(1, int(groups.obj_count))
            continue
        for items in groups or ():
            for item in items or ():
                roi = _as_roi(item)
                if roi is None:
                    continue
                sub, (y0, y1, x0, x1) = roi
                iy0, iy1 = max(0, y0), min(h, y1)
                ix0, ix1 = max(0, x0), min(w, x1)
                if iy0 < iy1 and ix0 < ix1:
                    crop = sub[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
                    if np.any((crop > 0) & valid_mask[iy0:iy1, ix0:ix1]):
                        count += 1
    return count


class MaskEngine:
    spec = StageSpec("mask.coverage", "1", SEG,
                     ("base_rgb", "align_result", "raw_layout", "translated", "detection_failure"),
                     ("mask_result",),
                     lock_reason="必需的蒙版生成阶段，决定替换区域与保留底图边界")

    def __init__(self, layout=None):
        self.layout = layout

    def run(self, inputs, ctx):
        start = time.monotonic()
        ctx.cancel_token.check_cancelled(SEG)
        aligned = inputs["align_result"]
        base = _require_rgb_u8(inputs["base_rgb"], "base", SEG)
        if base.shape != aligned.aligned_top.shape:
            raise EngineError(SEG, ErrorCode.INVALID_SHAPE, "Unaligned mask inputs")
        shape = base.shape[:2]
        steps, stats = Steps(ctx.config, ctx.cancel_token, SEG), {}
        cover, text, source, warnings, reason = _coverage(inputs, ctx, aligned, shape, steps, stats, layout=self.layout)
        oob = None
        if cover is not None and source != Id.MASK_BLANK_PROJECT:
            cover = cv2.threshold(cover, 127, 255, cv2.THRESH_BINARY)[1]
            if "mask.modify" in steps.bound:
                modified = steps.run("mask.modify", None, as_readonly_view(cover))
                cover = cv2.threshold(modified, 127, 255, cv2.THRESH_BINARY)[1]
            if text is not None:
                oob = np.where(aligned.valid_mask, np.uint8(0), cover)
        failure = inputs["detection_failure"]
        prior = failure[1] if failure else aligned.warped_prior
        valid_px = int(np.count_nonzero(aligned.valid_mask))
        total_px = int(aligned.valid_mask.size)
        mask_px = int(np.count_nonzero(cover)) if cover is not None else 0
        oob_px = int(np.count_nonzero(oob)) if oob is not None else 0
        prior_used = prior is not None
        diag = dict(
            route=aligned.route,
            raw_objs=_obj_count(inputs.get("raw_layout")),
            top_objs=_obj_count(inputs.get("translated")),
            prior_used=prior_used,
            prior_px=int(np.count_nonzero(prior >= 128)) if prior_used else 0,
            prior_in_valid_px=int(np.count_nonzero((prior >= 128) & aligned.valid_mask)) if prior_used else 0,
            valid_px=valid_px,
            total_px=total_px,
            in_bounds_pct=round(100.0 * valid_px / max(1, total_px), 2),
        )
        if "mask.observe" in steps.bound:
            counts = MappingProxyType(dict(mask_px=mask_px, total_px=total_px, oob_px=oob_px,
                                           valid_px=valid_px, full_top=cover is None))
            observed = steps.run("mask.observe", None, counts)
            steps.records[-1]["statistics"] = dict(observed)
        if mask_px == 0:
            diag["objs_in_valid"] = _count_objs_in_valid(
                inputs.get("raw_layout"), inputs.get("translated"), aligned.valid_mask
            )
        report = _report(ctx, SEG, start, source, warnings=warnings, reason=reason,
                          coverage=int(ctx.config.mask.mask_coverage), expand=int(ctx.config.mask.mask_expand),
                          expand_px=ctx.config.mask.mask_expand_px,
                         mask_px=mask_px, oob_px=oob_px,
                         operations=steps.records, **stats, **diag)
        result = MaskResult(cover, text, oob, source, shape, report)
        return dict(mask_result=result, report=report, cacheable=source != "ctd_fallback")


def _validate_top(top, aligned):
    _require_rgb_u8(top, "enhancement input", ENH)
    if top.shape != aligned.aligned_top.shape:
        raise EngineError(ENH, ErrorCode.INVALID_SHAPE, "Enhancement requires base coordinates")


class SelectTop:
    spec = StageSpec("enhance.top", "2", ENH, ("align_result", "mask_result", "detection_failure"),
                     ("selected_top", "enhance_active"),
                     lock_reason="必需的顶图源选择阶段，统一正常与回退路径的增强输入")

    def run(self, inputs, ctx):
        aligned, result = inputs["align_result"], inputs["mask_result"]
        failure = inputs["detection_failure"]
        top = failure[0] if failure else aligned.aligned_top
        _validate_top(top, aligned)
        manual = result.source == Id.MASK_BLANK_PROJECT and aligned.route != "align_only"
        return dict(selected_top=as_readonly_view(top), enhance_active=result.text_mask is not None or manual,
                    transient_view=True)


class Sharpen:
    def __init__(self, enabled=True):
        self.spec = StageSpec("enhance.sharpen", "1", ENH, ("selected_top", "enhance_active"),
                              ("sharp_top",), optional=True, has_passthrough=True, enabled=enabled,
                              passthrough=(("sharp_top", "selected_top"),),
                              port_types=(("selected_top", "rgb8.base"), ("sharp_top", "rgb8.base"),
                                          ("enhance_active", "bool")),
                              coord_space="base_aligned", reorder_group="enhance.top_rgb",
                              serial_port=("selected_top", "sharp_top"))

    def run(self, inputs, ctx):
        level = ctx.config.align.top_sharpen if inputs["enhance_active"] else 0
        top = inputs["selected_top"]
        if not (level or ctx.config.align.top_denoise):
            return dict(sharp_top=top, transient_view=True)
        start = time.monotonic()
        steps = Steps(ctx.config, ctx.cancel_token, ENH)
        sharp = enhance._apply_top_denoise(top, ctx.config.align.top_denoise)
        if level:
            sharp = steps.run("top.sharpen", enhance._apply_top_sharpen, sharp, level)
        report = _report(ctx, ENH, start, "sharpen" if level else "denoise", operations=steps.records)
        return dict(sharp_top=as_readonly_view(sharp), report=report)


def contrast(image):
    """Increase contrast by 10% around middle gray, with saturation."""
    lut = np.clip(np.rint((np.arange(256) - 128) * 1.1 + 128), 0, 255).astype(np.uint8)
    return cv2.LUT(image, lut)


class SerialFilter:
    spec = StageSpec("enhance.filter", "1", ENH, ("selected_top",), ("filtered",),
                     optional=True, has_passthrough=True, passthrough=(("filtered", "selected_top"),),
                     port_types=(("selected_top", "rgb8.base"), ("filtered", "rgb8.base")),
                     coord_space="base_aligned", reorder_group="enhance.top_rgb",
                     serial_port=("selected_top", "filtered"))

    def __init__(self, fn):
        self.fn = fn

    def run(self, inputs, ctx):
        ctx.cancel_token.check_cancelled(ENH)
        top = inputs["selected_top"]
        result = _require_rgb_u8(self.fn(as_readonly_view(top)), "filter", ENH)
        if result.shape != top.shape:
            raise EngineError(ENH, ErrorCode.INVALID_SHAPE, "Filter changed geometry")
        return {"filtered": as_readonly_view(result)}


class CleanBounds:
    spec = StageSpec("enhance.clean_oob", "1", ENH,
                     ("base_rgb", "align_result", "mask_result", "sharp_top", "enhance_active"),
                     ("processed_top",),
                     lock_reason="必需的越界像素清理阶段，防止对齐越界区域出现异常边缘")

    def run(self, inputs, ctx):
        start = time.monotonic()
        ctx.cancel_token.check_cancelled(ENH)
        aligned, result = inputs["align_result"], inputs["mask_result"]
        top = inputs["sharp_top"]
        _validate_top(top, aligned)
        active = inputs["enhance_active"]
        steps = Steps(ctx.config, ctx.cancel_token, ENH)
        if active:
            top = steps.run("top.bounds", enhance._clean_oob_pixels, inputs["base_rgb"], top, aligned.valid_mask, result.coverage_mask)
        report = _report(ctx, ENH, start, "clean_oob" if active else "passthrough",
                         denoise=int(ctx.config.align.top_denoise),
                         sharpen=int(ctx.config.align.top_sharpen) if active else 0, operations=steps.records)
        return dict(processed_top=as_readonly_view(top), report=report)


class EnhancementStage:
    """Legacy direct-call interface for fixed-input comparisons."""
    spec = StageSpec("enhance.top", "2", ENH,
                     ("base_rgb", "align_result", "mask_result", "detection_failure"), ("processed_top",))

    def run(self, inputs, ctx):
        data = dict(inputs)
        data.update(SelectTop().run(data, ctx))
        data.update(Sharpen().run(data, ctx))
        return CleanBounds().run(data, ctx)
