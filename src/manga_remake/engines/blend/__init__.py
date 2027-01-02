"""Exact, bounded-memory RGB compositing and layer assembly."""
from dataclasses import replace
import time

import numpy as np

from ...domain.config import AlgorithmId as Id
from ...domain.errors import EngineError, ErrorCode, PipelineStage, WARN_MASK_EMPTY
from ...domain.types import PageLayers, StageReport, _require_mask_u8, _require_rgb_u8
from ...inference.device import emit_inference_log
from ...pipeline.stage import StageSpec
from ...pipeline.operations import Steps

STAGE = PipelineStage.BLEND


def blend_soft_alpha(base, top, mask):
    """None means opaque top. Outside either supplied layer preserve the base."""
    base = _require_rgb_u8(base, "base", STAGE)
    top = _require_rgb_u8(top, "top", STAGE)
    h, w = map(min, base.shape[:2], top.shape[:2])
    out = base.copy()
    if mask is None:
        out[:h, :w] = top[:h, :w]
        return out
    mask = _require_mask_u8(mask, "mask", mask.shape, STAGE)
    h, w = min(h, mask.shape[0]), min(w, mask.shape[1])
    # Automatic masks are binary. A single partial brush pixel requires exact soft blending.
    alpha = mask[:h, :w]
    opaque = alpha == 255
    if not ((alpha != 0) & ~opaque).any():
        for channel in range(3):
            np.copyto(out[:h, :w, channel], top[:h, :w, channel], where=opaque)
        return out
    # The weighted sum plus the rounding bias never exceeds 65152.
    for start in range(0, h, 256):
        roi = np.s_[start:min(h, start + 256), :w]
        alpha = mask[roi][..., None].astype(np.uint16)
        out[roi] = (base[roi] * (255 - alpha) + top[roi] * alpha + 127) // 255
    return out


def apply_manual_mask(layers, mask):
    """Recompose edited alpha without thresholding it or writing to cached layers."""
    mask = _require_mask_u8(mask, "manual_mask", layers.base.shape[:2], STAGE)
    flattened = blend_soft_alpha(layers.base, layers.top, mask)
    emit_inference_log("info", "manual_mask_applied", edit_version=layers.edit_version + 1)
    return replace(layers, mask=mask, flattened=flattened, edit_version=layers.edit_version + 1)


class BlendEngine:
    spec = StageSpec("blend.soft_alpha", "1", STAGE,
                     ("base_rgb", "processed_top", "mask_result"), ("layers",),
                     lock_reason="必需的图层合成阶段，负责生成最终拼合结果与可编辑图层")

    def run(self, inputs, ctx):
        start = time.monotonic()
        ctx.cancel_token.check_cancelled(STAGE)
        base, top = inputs["base_rgb"], inputs["processed_top"]
        result = inputs["mask_result"]
        mask = result.coverage_mask
        if (mask is None) != (result.source == Id.MASK_FULL_TOP):
            raise EngineError(STAGE, ErrorCode.INVALID_SHAPE, "Only full-top mode permits an absent mask")
        special = result.source in (Id.MASK_BLANK_PROJECT, Id.MASK_FULL_TOP)
        actual = result.source if special else Id.BLEND_SOFT_ALPHA
        warnings = (WARN_MASK_EMPTY,) if not special and mask is not None and not mask.any() else ()
        steps = Steps(ctx.config, ctx.cancel_token, STAGE)
        slot = {Id.MASK_FULL_TOP: "blend.full", Id.MASK_BLANK_PROJECT: "blend.blank"}.get(result.source, "blend.binary")
        flattened = steps.run(slot, blend_soft_alpha, base, top, mask)
        ctx.cancel_token.check_cancelled(STAGE)
        ms = round((time.monotonic() - start) * 1000)
        report = StageReport(None, STAGE, ctx.config.output.blend_id, actual, "cpu", ms, warnings,
                             details={"operations": steps.records})
        layers = PageLayers(base, top, mask, flattened=flattened)
        emit_inference_log("warning" if warnings else "info", "blend_complete",
                           algorithm=actual, elapsed_ms=ms, warning_codes=warnings)
        return dict(layers=layers, report=report)
