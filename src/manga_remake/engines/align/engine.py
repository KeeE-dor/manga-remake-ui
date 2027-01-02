"""P4 boundary: coarse diagnostics plus apexD1 layout & RoMa geometric refinement."""
from dataclasses import dataclass
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import threading
import time

import numpy as np

from ...domain.config import AlgorithmId as Id, encode_khl1_options
from ...domain.errors import EngineError, ErrorCode, PipelineStage, WARN_ALIGN_FALLBACK, WARN_ALIGN_NEEDS_REVIEW
from ...domain.types import AlignResult, StageReport, _require_rgb_u8
from ...inference.manifest import load_models_manifest
from ...inference.device import check_provider_policy, emit_inference_log, inference_failure, provider_key
from ...layout import protocol
from ...pipeline.stage import StageSpec
from ...pipeline.operations import ImageSteps, Steps
from .coarse import Coarse, coarse_align

STAGE = PipelineStage.ALIGN

_COARSE_POOL: ThreadPoolExecutor | None = None
_COARSE_POOL_LOCK = threading.Lock()


def _get_coarse_pool() -> ThreadPoolExecutor:
    global _COARSE_POOL
    if _COARSE_POOL is None:
        with _COARSE_POOL_LOCK:
            if _COARSE_POOL is None:
                _COARSE_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="align-coarse")
    return _COARSE_POOL


def _run_coarse_timed(base, top, manager, ctx, steps):
    start = time.monotonic()
    coarse = coarse_align(base, top, manager, ctx, steps=steps)
    return coarse, round((time.monotonic() - start) * 1000)


def _is_non_cpu_device(service) -> bool:
    if service is None or getattr(service, "requested_device", "cpu") == "cpu":
        return False
    if getattr(service, "detector_load_count", 1) == 0:
        return True
    return getattr(service, "actual_device", None) != "cpu"


@dataclass
class Prepared:
    image: np.ndarray
    valid: np.ndarray
    prior: np.ndarray | None
    raw: object
    details: dict
    device: str
    failure: str | None = None


def _flags(base, top, manual, roma):
    flags = protocol.FLAG_ALIGN_OPTIONS
    if roma:
        flags |= protocol.FLAG_ROMA
    if manual:
        flags |= protocol.FLAG_ALIGN_ONLY
    if base.shape != top.shape:
        flags |= protocol.FLAG_NATIVE_TOP
    return flags


def _local(image, mode, failure=None):
    valid = np.ones(image.shape[:2], bool)
    return Prepared(image, valid, None, None, dict(mode=mode, flags=0, in_bounds_pct=100.0), "cpu", failure)


def _valid_mae(base: np.ndarray, image: np.ndarray, valid: np.ndarray | None) -> float:
    bg = base[..., 1].reshape(-1)
    tg = image[..., 1].reshape(-1)
    if valid is not None:
        mask = np.asarray(valid, dtype=bool).reshape(-1)
        if mask.shape == bg.shape and np.any(mask):
            bg = bg[mask]
            tg = tg[mask]
    bg = bg[::13].astype(np.int16)
    tg = tg[::13].astype(np.int16)
    return float(np.float32(np.abs(bg - tg).mean())) if bg.size else 0.0


def _raw_obj_count(raw) -> int:
    if raw is None:
        return 0
    if hasattr(raw, "obj_count"):
        return int(raw.obj_count)
    return int(sum(map(len, raw)))


def _report(base, coarse, prepared, config, elapsed, coarse_ms, page):
    m = dict(coarse.metrics)
    if "mae_after" in m and not m.get("deferred"):
        m["coarse_mae_after"] = m["mae_after"]
    mae_after = _valid_mae(base, prepared.image, prepared.valid)
    threshold = float(config.align.align_review_mae_threshold)
    m["mae_after"] = mae_after
    m["review_threshold"] = threshold
    review = mae_after > threshold
    poor = review and mae_after > threshold * 1.35
    reason = prepared.failure or coarse.reason
    warnings = [WARN_ALIGN_FALLBACK] if reason else []
    if review or reason:
        warnings.append(WARN_ALIGN_NEEDS_REVIEW)
    grade = "poor" if poor else "warning" if warnings else "good"
    valid_px = int(np.count_nonzero(prepared.valid))
    total_px = int(prepared.valid.size)
    detail = dict(
        coarse=m,
        coarse_ms=coarse_ms,
        coarse_reason=coarse.reason,
        mae_after=mae_after,
        review_threshold=threshold,
        grade=grade,
        refinement=prepared.details,
        raw_objs=_raw_obj_count(prepared.raw),
        prior_used=False,
        prior_px=0,
        valid_px=valid_px,
        total_px=total_px,
        in_bounds_pct=round(100.0 * valid_px / max(1, total_px), 2),
    )
    return StageReport(
        page,
        STAGE,
        config.align.algorithm_id,
        coarse.route,
        prepared.device,
        elapsed,
        tuple(warnings),
        reason,
        details=detail,
    )


class AlignmentEngine:
    def __init__(self, manager, layout, *, model_digest=None, overlap_coarse: bool | None = None):
        self.manager = manager
        self.layout = layout
        self._overlap_coarse = overlap_coarse
        if model_digest is None:
            manifest = load_models_manifest()
            hashes = "".join(
                v.sha256 for k, v in sorted(manifest.items()) if k.startswith(("apexD1.", "xfeat_", "roma."))
            )
            model_digest = sha256(hashes.encode()).hexdigest()
        version = f"4:{model_digest}:{provider_key(manager)}:{provider_key(layout)}"
        self.spec = StageSpec(
            "align.geometry",
            version,
            STAGE,
            ("base_rgb", "top_rgb"),
            ("align_result", "raw_layout"),
            device_requirement=layout.requested_device,
            nullable=("raw_layout",),
            lock_reason="必需的几何对齐阶段，为后续分割和合成提供底图坐标系输入",
        )

    def _refine(self, base, selected, manual, ctx, steps):
        cfg, token = ctx.config, ctx.cancel_token
        opts = protocol._parse_align_options(encode_khl1_options(cfg.align, cfg.mask))
        roma = cfg.mask.roma_refine
        flags = _flags(base, selected, manual, roma)
        token.check_cancelled(STAGE)
        start = time.monotonic()
        apex_det = self.layout.get_apex_detector()
        raw = steps.run_image("layout.base", base, "apex_d1", apex_det.detect_detail, base)
        roma_raw = raw.to_roma_groups() if hasattr(raw, "to_roma_groups") else raw
        raw_ms = round((time.monotonic() - start) * 1000)
        token.check_cancelled(STAGE)
        args = (base, selected, roma_raw, opts, None, None, roma, token)
        if hasattr(self.layout, "prepare_components"):
            output = self.layout.prepare_components(*args, steps=steps, detector=apex_det)
        else:
            output = self.layout.prepare_alignment(*args)
        image, valid, details, ms, tone, merged = output
        details.update(raw_ms=raw_ms, roma_ms=ms, tone_status=tone, flags=flags)
        return Prepared(image, valid, merged, raw, details, self.layout.actual_device)

    def _should_overlap_coarse(self, ctx, manual, roma) -> bool:
        if self._overlap_coarse is False:
            return False
        cfg = ctx.config.mask
        full_top = cfg.model_id == Id.MASK_FULL_TOP and not manual
        if ctx.config.align.algorithm_id != Id.ALIGN_DIRECT_RESIZE or not roma or full_top:
            return False
        if self._overlap_coarse is True:
            return True
        if not ctx.config.resource.use_gpu_directml:
            return False
        return _is_non_cpu_device(self.layout)

    def _run_overlapped(self, base, top, manual, ctx, steps):
        check_provider_policy(self.layout, ctx.config, STAGE)
        coarse_steps = Steps(ctx.config, ctx.cancel_token, STAGE)
        future = _get_coarse_pool().submit(_run_coarse_timed, base, top, self.manager, ctx, coarse_steps)
        try:
            prepared = self._prepare(base, top, None, ctx, steps, join_coarse=future.result)
        finally:
            coarse, coarse_ms = future.result()
        steps.records[:0] = coarse_steps.records
        return coarse, coarse_ms, prepared

    def _run_serial(self, base, top, start, ctx, steps):
        result_coarse = coarse_align(base, top, self.manager, ctx, steps=steps)
        elapsed_coarse = round((time.monotonic() - start) * 1000)
        ctx.cancel_token.check_cancelled(STAGE)
        prep = self._prepare(base, top, result_coarse.image, ctx, steps)
        return result_coarse, elapsed_coarse, prep

    def _should_defer_coarse(self, ctx, manual, roma, steps) -> bool:
        if self._overlap_coarse is not None:
            return False
        cfg = ctx.config.mask
        full_top = cfg.model_id == Id.MASK_FULL_TOP and not manual
        if not roma or full_top:
            return False
        return not {"align.coarse", "align.patch"}.intersection(steps.bound)

    def _run_lazy_coarse(self, base, top, ctx, steps):
        coarse_box = []

        def run_coarse_once():
            if not coarse_box:
                coarse_box.append(_run_coarse_timed(base, top, self.manager, ctx, steps))
            return coarse_box[0]

        prepared = self._prepare(base, top, None, ctx, steps, join_coarse=run_coarse_once)
        if coarse_box:
            coarse, coarse_ms = coarse_box[0]
        else:
            coarse = Coarse(
                None,
                "roma_direct",
                None,
                dict(
                    mae_initial=0.0,
                    mae_after=0.0,
                    review_threshold=ctx.config.align.align_review_mae_threshold,
                    deferred=True,
                ),
            )
            coarse_ms = 0
        return coarse, coarse_ms, prepared

    def _execute_align(self, base, top, start, ctx, steps):
        cfg = ctx.config.mask
        manual = cfg.manual_mode or cfg.model_id == Id.MASK_BLANK_PROJECT
        roma = cfg.roma_refine
        if self._should_defer_coarse(ctx, manual, roma, steps):
            return self._run_lazy_coarse(base, top, ctx, steps)
        if self._should_overlap_coarse(ctx, manual, roma):
            return self._run_overlapped(base, top, manual, ctx, steps)
        return self._run_serial(base, top, start, ctx, steps)

    def _prepare(self, base, top, processed, ctx, steps, *, join_coarse=None):
        cfg, token = ctx.config.mask, ctx.cancel_token
        manual = cfg.manual_mode or cfg.model_id == Id.MASK_BLANK_PROJECT
        roma = cfg.roma_refine
        if cfg.model_id == Id.MASK_FULL_TOP and not manual:
            return _local(processed, "full_top")
        if manual and not roma:
            return _local(processed, "align_only")
        check_provider_policy(self.layout, ctx.config, STAGE)
        selected = top if roma else processed
        try:
            return self._refine(base, selected, manual, ctx, steps)
        except (EngineError, RuntimeError, FileNotFoundError) as error:
            if manual and not (isinstance(error, EngineError) and error.code != ErrorCode.EXTERNAL_TOOL_FAILED):
                token.check_cancelled(STAGE)
                if ctx.config.resource.allow_cpu_fallback and self.layout.allow_cpu_fallback:
                    if join_coarse is not None:
                        processed = join_coarse()[0].image
                    reason = type(error).__name__
                    emit_inference_log("warning", "alignment_layout_failed", error=reason, manual=True)
                    return _local(processed, "align_only", reason)
            if isinstance(error, EngineError):
                raise
            if isinstance(error, FileNotFoundError):
                raise EngineError(STAGE, ErrorCode.MISSING_MODEL, str(error)) from error
            raise inference_failure(STAGE, "apexD1 alignment failed", error) from error

    def run(self, inputs, ctx):
        start = time.monotonic()
        ctx.cancel_token.check_cancelled(STAGE)
        base, top = (_require_rgb_u8(inputs[key], key, STAGE) for key in self.spec.inputs)
        if not base.size or not top.size:
            raise EngineError(STAGE, ErrorCode.INVALID_SHAPE, "Empty alignment image")
        if ctx.config.align.algorithm_id != Id.ALIGN_DIRECT_RESIZE:
            check_provider_policy(self.manager, ctx.config, STAGE)
        steps = ImageSteps(ctx, self.spec)
        coarse, coarse_ms, prepared = self._execute_align(base, top, start, ctx, steps)
        ctx.cancel_token.check_cancelled(STAGE)
        elapsed = round((time.monotonic() - start) * 1000)
        report = _report(base, coarse, prepared, ctx.config, elapsed, coarse_ms, inputs.get("page_id"))
        report.details["operations"] = steps.records
        route = prepared.details["mode"]
        metrics = {k: v for k, v in prepared.details.items() if isinstance(v, (int, float))}
        result = AlignResult(
            prepared.image,
            prepared.valid,
            "base_to_top_sampling",
            route,
            warped_prior=None,
            metrics=metrics,
            report=report,
        )
        if not prepared.failure and not report.fallback_reason:
            steps.commit()
        emit_inference_log(
            "info",
            "alignment_complete",
            coarse=coarse.route,
            route=route,
            elapsed_ms=elapsed,
            mae_after=round(report.details["mae_after"], 2),
            warning_codes=report.warning_codes,
        )
        return dict(
            align_result=result,
            raw_layout=prepared.raw,
            report=report,
            cacheable=prepared.failure is None,
        )
