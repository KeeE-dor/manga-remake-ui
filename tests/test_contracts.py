"""Contract tests for P1 domain types, config migrations, and import isolation."""

from __future__ import annotations

import json
import struct
import subprocess
import sys

import numpy as np
import pytest

from manga_remake import (
    app_root_dir_from_exe,
    is_inside_macos_app_bundle,
    portable_config_dir,
    portable_log_dir,
    portable_models_dir,
)
from manga_remake.domain import (
    WARN_ALIGN_FALLBACK,
    WARN_ALIGN_NEEDS_REVIEW,
    WARN_MASK_EMPTY,
    WARN_MASK_EXCESSIVE_DIFF,
    AlgorithmId,
    AlignConfig,
    AlignResampleFilter,
    AlignResult,
    BatchSummary,
    ConfigV2,
    CoordinateSpace,
    CropRegion,
    EngineError,
    ErrorCode,
    LayoutClass,
    LayoutEvidence,
    LayoutObject,
    MaskConfig,
    MaskCoverageMode,
    MaskExpandLevel,
    MaskResult,
    MatchSource,
    MatchStatus,
    NonRigidStrength,
    PageBusinessStatus,
    PageId,
    PageLayers,
    PageOutcome,
    PairDecision,
    PipelineStage,
    RoiBox,
    RomaWarpMode,
    TopSharpenLevel,
    TopToneMatchMode,
    VersionGuard,
    as_readonly_view,
    encode_khl1_options,
    load_config_dict,
    load_config_json,
    warning_requires_review,
)
from pathlib import Path


def test_core_import_isolation_no_qt_or_gpu() -> None:
    import os

    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_dir
    code = (
        "import sys; "
        "import manga_remake, manga_remake.domain, manga_remake.pipeline; "
        "bad = [m for m in ('PyQt6','PySide6','torch','onnxruntime') if m in sys.modules]; "
        "assert not bad, f'forbidden imports loaded: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_portable_paths_and_macos_bundle() -> None:
    assert is_inside_macos_app_bundle(Path("/Applications/MangaRemake.app/Contents/MacOS"))
    assert not is_inside_macos_app_bundle(Path("/usr/local/bin"))
    root = app_root_dir_from_exe(Path("/Applications/MangaRemake.app/Contents/MacOS/manga-remake"))
    assert root == Path("/Applications")
    assert portable_config_dir(root) == root / "config"
    assert portable_log_dir(root) == root / "logs"
    assert portable_models_dir(root) == root / "models"


def test_readonly_view_and_geometry_validation() -> None:
    arr = np.zeros((8, 6, 3), dtype=np.uint8)
    ro = as_readonly_view(arr)
    assert not ro.flags.writeable
    with pytest.raises(ValueError):
        ro[0, 0, 0] = 1

    valid = np.ones((8, 6), dtype=np.bool_)
    ar = AlignResult(aligned_top=arr, valid_mask=valid, transform_direction="top_to_base", route="test")
    assert not ar.aligned_top.flags.writeable
    assert not ar.valid_mask.flags.writeable

    with pytest.raises(EngineError) as exc_info:
        AlignResult(
            aligned_top=arr,
            valid_mask=valid,
            transform_direction="top_to_base",
            route="test",
            coord_space=CoordinateSpace.NATIVE_TOP,
        )
    assert exc_info.value.code == ErrorCode.INVALID_SHAPE

    with pytest.raises(EngineError):
        PageLayers(base=arr, top=np.zeros((4, 6, 3), dtype=np.uint8), mask=None)

    with pytest.raises(EngineError):
        PageLayers(base=arr, top=arr, mask=np.zeros((8, 6), dtype=np.float32))

    # review_text must be uint8[H, W] matching base dimensions
    rt_ok = np.zeros((8, 6), dtype=np.uint8)
    layers_ok = PageLayers(base=arr, top=arr, mask=None, review_text=rt_ok)
    assert layers_ok.review_text is not None and not layers_ok.review_text.flags.writeable
    with pytest.raises(EngineError) as rt_bad_shape:
        PageLayers(base=arr, top=arr, mask=None, review_text=np.zeros((4, 6), dtype=np.uint8))
    assert rt_bad_shape.value.stage == PipelineStage.SEGMENT
    assert rt_bad_shape.value.code == ErrorCode.INVALID_SHAPE
    with pytest.raises(EngineError) as rt_bad_dtype:
        PageLayers(base=arr, top=arr, mask=None, review_text=np.zeros((8, 6), dtype=np.float32))
    assert rt_bad_dtype.value.stage == PipelineStage.SEGMENT
    assert rt_bad_dtype.value.code == ErrorCode.INVALID_SHAPE


def test_mask_none_vs_zero_and_soft_manual_mask() -> None:
    none_res = MaskResult(None, None, None, source="manual", expected_shape=(4, 5))
    assert none_res.coverage_mask is None
    zero_mask = np.zeros((4, 5), dtype=np.uint8)
    zero_res = MaskResult(zero_mask, None, None, source="auto", expected_shape=(4, 5))
    assert zero_res.coverage_mask is not None
    assert int(zero_res.coverage_mask.sum()) == 0

    soft = np.arange(20, dtype=np.uint8).reshape(4, 5) * 12
    soft_res = MaskResult(soft, None, None, source="manual", expected_shape=(4, 5))
    assert soft_res.coverage_mask is not None
    assert int(soft_res.coverage_mask.max()) == 228


def test_roi_and_layout_evidence_bounds() -> None:
    roi = RoiBox.from_xywh(x=1, y=2, w=3, h=4)
    assert (roi.y0, roi.y1, roi.x0, roi.x1) == (2, 6, 1, 4)
    ys, xs = roi.to_slices()
    assert (ys, xs) == (slice(2, 6), slice(1, 4))

    local = np.zeros((4, 3), dtype=np.uint8)
    ev = LayoutEvidence(
        target="top",
        coord_space=CoordinateSpace.NATIVE_TOP,
        image_shape=(10, 10),
        objects=(LayoutObject(LayoutClass.TEXT, roi, local),),
        input_fingerprint="fp1",
    )
    assert ev.objects[0].roi == roi

    with pytest.raises(EngineError):
        LayoutEvidence(
            target="top",
            coord_space=CoordinateSpace.NATIVE_TOP,
            image_shape=(5, 10),
            objects=(LayoutObject(LayoutClass.TEXT, roi, local),),
            input_fingerprint="fp1",
        )


def test_pair_decision_invariants_and_errors() -> None:
    raw = PageId("raw", "001.png", CropRegion.FULL)
    top = PageId("top", "001.png", CropRegion.FULL)
    m = PairDecision.manual(raw, top)
    assert m.source == MatchSource.MANUAL and m.score is None and m.locked is True
    o = PairDecision.by_order(raw, top)
    assert o.source == MatchSource.BY_ORDER and o.score is None and o.locked is False

    with pytest.raises(EngineError):
        PairDecision(raw, top, MatchSource.MANUAL, MatchStatus.CONFIRMED, score=0.9, locked=True)

    err = EngineError(PipelineStage.ALIGN, ErrorCode.MISSING_MODEL, "missing").with_page_id(raw)
    assert "[align:missing_model]" in str(err)
    assert err.is_fatal_batch_error()
    for code in (WARN_ALIGN_NEEDS_REVIEW, WARN_ALIGN_FALLBACK, WARN_MASK_EMPTY, WARN_MASK_EXCESSIVE_DIFF):
        assert warning_requires_review(code)


def test_config_v1_v2_aliases_and_strict_rejection() -> None:
    v1 = load_config_dict({"matcher_model": "Dinov2", "segment_model": "ResNetUNet", "output_mode": "PhotoshopCompat"})
    assert v1.matching.matcher_id == AlgorithmId.MATCHER_DINOV2
    assert v1.mask.model_id == AlgorithmId.MASK_APEX_D1
    assert v1.output.exporter_id == AlgorithmId.EXPORT_NATIVE_PSD
    assert any("deprecated alias" in w for w in v1.warnings)

    v2 = load_config_dict(
        {
            "version": 2,
            "enhance": {"legacy": True},
            "future_key": 42,
            "mask": {"model_id": "mask.bubble_unet"},
            "output": {"blend_id": "blend.poisson", "exporter_id": "export.photoshop"},
        }
    )
    assert v2.mask.model_id == AlgorithmId.MASK_APEX_D1
    v2_hybrid = load_config_dict({"version": 2, "mask": {"model_id": "mask.hybrid_text_bubble"}})
    assert v2_hybrid.mask.model_id == AlgorithmId.MASK_APEX_D1
    assert v2.output.blend_id == AlgorithmId.BLEND_SOFT_ALPHA
    assert v2.output.exporter_id == AlgorithmId.EXPORT_NATIVE_PSD
    assert v2.unknown_fields == {"future_key": 42}
    assert any("enhance" in w for w in v2.warnings)

    v2_rec = load_config_dict({"version": 2, "matching": {"recursive": False}})
    assert v2_rec.matching.raw_recursive is False
    assert v2_rec.matching.top_recursive is False

    with pytest.raises(EngineError) as bad_json:
        load_config_json("{broken")
    assert bad_json.value.code == ErrorCode.INVALID_CONFIG

    with pytest.raises(EngineError) as bad_algo:
        load_config_dict({"version": 2, "align": {"algorithm_id": "align.magic_unknown"}})
    assert bad_algo.value.code == ErrorCode.INVALID_CONFIG

    with pytest.raises(EngineError):
        load_config_dict({"version": 2, "matching": {"similar_threshold": 1.5}})

    with pytest.raises(EngineError):
        load_config_dict({"version": 2, "mask": {"tile_size": 32}})

    with pytest.raises(EngineError):
        load_config_dict({"version": 2, "mask": {"tile_size": 128, "tile_overlap": 64}})

    with pytest.raises(EngineError):
        load_config_dict({"version": 2, "output": {"jpeg_quality": 0}})

    with pytest.raises(EngineError):
        load_config_dict(
            {
                "version": 2,
                "matching": {"raw_dir": "/same"},
                "output": {"output_root": "/same"},
            }
        )


def test_khl1_option_encoding_matches_protocol() -> None:
    align = AlignConfig(
        roma_warp_mode=RomaWarpMode.SMOOTH_NON_RIGID,
        roma_nonrigid_strength=NonRigidStrength.TIGHT,
        align_resample_filter=AlignResampleFilter.CUBIC,
        top_tone_match=TopToneMatchMode.STRONG,
        top_sharpen=TopSharpenLevel.MEDIUM,
    )
    mask = MaskConfig(mask_expand=MaskExpandLevel.WIDE, mask_coverage=MaskCoverageMode.PLAIN_BUBBLE)
    packed = encode_khl1_options(align, mask)
    assert packed == struct.pack("<BBBBBBBB", 3, 2, 1, 3, 2, 2, 1, 0)


def test_batch_summary_conservation_all_seven_statuses() -> None:
    pid = PageId("raw", "p.png")
    g = VersionGuard("j1", 1, 0)
    outcomes = [PageOutcome(pid, s, g) for s in PageBusinessStatus]
    summary = BatchSummary.from_outcomes(outcomes)
    assert summary.total == 7
    assert summary.is_balanced()
    summary.validate()

    with pytest.raises(EngineError):
        BatchSummary(total=5, completed=1).validate()
