"""Deterministic no-model fake stages for P1 contract and replay verification."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..domain.errors import PipelineStage
from ..domain.types import (
    AlignResult,
    CoordinateSpace,
    MaskResult,
    MatchStatus,
    PageLayers,
    PageRef,
    PairDecision,
    StageReport,
)
from .stage import PipelineGraph, StageContext, StageSpec


def _exact_soft_alpha_blend(
    base: np.ndarray,
    top: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Exact integer soft-alpha blend: `(base * (255 - a) + top * a + 127) // 255`."""
    b = base.astype(np.uint32)
    t = top.astype(np.uint32)
    a = mask[:, :, None].astype(np.uint32)
    out = (b * (255 - a) + t * a + 127) // 255
    return out.astype(np.uint8)


class FakeMatchStage:
    spec = StageSpec(
        stage_id="fake.match",
        version="1.0",
        pipeline_stage=PipelineStage.MATCH,
        inputs=("raw_pages", "top_pages"),
        outputs=("decisions",),
    )

    def run(self, inputs: dict[str, Any], ctx: StageContext) -> dict[str, Any]:
        raw_pages: list[PageRef] = inputs["raw_pages"]
        top_pages: list[PageRef] = inputs["top_pages"]
        decisions: list[PairDecision] = []
        for idx, raw in enumerate(raw_pages):
            if idx < len(top_pages):
                decisions.append(
                    PairDecision.auto(
                        raw_page=raw.page_id,
                        matched_page=top_pages[idx].page_id,
                        score=0.95,
                        status=MatchStatus.CONFIRMED,
                    )
                )
            else:
                decisions.append(
                    PairDecision.auto(
                        raw_page=raw.page_id,
                        matched_page=None,
                        score=None,
                        status=MatchStatus.UNMATCHED,
                    )
                )
        report = StageReport(
            page_id=None,
            stage=PipelineStage.MATCH,
            requested_algorithm=ctx.config.matching.matcher_id,
            actual_algorithm="fake.match",
            device="cpu",
            elapsed_ms=0.0,
            simulated=True,
        )
        return {"decisions": decisions, "report": report}


class FakeAlignStage:
    spec = StageSpec(
        stage_id="fake.align",
        version="1.0",
        pipeline_stage=PipelineStage.ALIGN,
        inputs=("base_rgb", "top_rgb"),
        outputs=("align_result",),
    )

    def run(self, inputs: dict[str, Any], ctx: StageContext) -> dict[str, Any]:
        base_rgb: np.ndarray = inputs["base_rgb"]
        top_rgb: np.ndarray = inputs["top_rgb"]
        h, w = base_rgb.shape[:2]
        aligned = top_rgb.copy()
        valid = np.ones((h, w), dtype=np.bool_)
        report = StageReport(
            page_id=None,
            stage=PipelineStage.ALIGN,
            requested_algorithm=ctx.config.align.algorithm_id,
            actual_algorithm="fake.align",
            device="cpu",
            elapsed_ms=0.0,
            simulated=True,
        )
        result = AlignResult(
            aligned_top=aligned,
            valid_mask=valid,
            transform_direction="top_to_base",
            route="fake.identity",
            coord_space=CoordinateSpace.BASE_ALIGNED,
            metrics={"mae": float(np.mean(np.abs(base_rgb.astype(np.float32) - aligned.astype(np.float32))))},
            report=report,
        )
        return {"align_result": result, "report": report}


class FakeMaskStage:
    spec = StageSpec(
        stage_id="fake.mask",
        version="1.0",
        pipeline_stage=PipelineStage.SEGMENT,
        inputs=("base_rgb", "align_result"),
        outputs=("mask_result",),
    )

    def run(self, inputs: dict[str, Any], ctx: StageContext) -> dict[str, Any]:
        base_rgb: np.ndarray = inputs["base_rgb"]
        align_result: AlignResult = inputs["align_result"]
        h, w = base_rgb.shape[:2]
        diff = np.abs(base_rgb.astype(np.int16) - align_result.aligned_top.astype(np.int16)).max(axis=2)
        coverage = np.where(diff > 10, np.uint8(255), np.uint8(0))
        report = StageReport(
            page_id=None,
            stage=PipelineStage.SEGMENT,
            requested_algorithm=ctx.config.mask.model_id,
            actual_algorithm="fake.mask",
            device="cpu",
            elapsed_ms=0.0,
            simulated=True,
        )
        result = MaskResult(
            coverage_mask=coverage,
            text_mask=None,
            oob_mask=np.zeros((h, w), dtype=np.uint8),
            source="auto",
            expected_shape=(h, w),
            report=report,
        )
        return {"mask_result": result, "report": report}


class FakeBlendStage:
    spec = StageSpec(
        stage_id="fake.blend",
        version="1.0",
        pipeline_stage=PipelineStage.BLEND,
        inputs=("base_rgb", "align_result", "mask_result"),
        outputs=("layers",),
    )

    def run(self, inputs: dict[str, Any], ctx: StageContext) -> dict[str, Any]:
        base_rgb: np.ndarray = inputs["base_rgb"]
        align_result: AlignResult = inputs["align_result"]
        mask_result: MaskResult = inputs["mask_result"]
        mask = mask_result.coverage_mask
        flattened = _exact_soft_alpha_blend(base_rgb, align_result.aligned_top, mask) if mask is not None else base_rgb.copy()
        report = StageReport(
            page_id=None,
            stage=PipelineStage.BLEND,
            requested_algorithm=ctx.config.output.blend_id,
            actual_algorithm="fake.blend",
            device="cpu",
            elapsed_ms=0.0,
            simulated=True,
        )
        layers = PageLayers(
            base=base_rgb,
            top=align_result.aligned_top,
            mask=mask,
            flattened=flattened,
            reports=(report,),
        )
        return {"layers": layers, "report": report}


class FakeExportStage:
    spec = StageSpec(
        stage_id="fake.export",
        version="1.0",
        pipeline_stage=PipelineStage.EXPORT,
        inputs=("layers",),
        outputs=("export_summary",),
    )

    def run(self, inputs: dict[str, Any], ctx: StageContext) -> dict[str, Any]:
        layers: PageLayers = inputs["layers"]
        report = StageReport(
            page_id=None,
            stage=PipelineStage.EXPORT,
            requested_algorithm=ctx.config.output.exporter_id,
            actual_algorithm="fake.export",
            device="cpu",
            elapsed_ms=0.0,
            simulated=True,
            details={"format": ctx.config.output.output_format.value, "bytes": int(layers.flattened.nbytes) if layers.flattened is not None else 0},
        )
        return {"export_summary": report.details, "report": report}


def build_fake_page_graph() -> PipelineGraph:
    """Build the default deterministic P1 fake page pipeline graph."""
    return PipelineGraph(
        stages=[
            FakeAlignStage(),
            FakeMaskStage(),
            FakeBlendStage(),
            FakeExportStage(),
        ],
        initial_inputs=frozenset({"base_rgb", "top_rgb"}),
    )
