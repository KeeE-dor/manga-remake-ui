"""ConfigV2 schema, legacy v1 migration, enum mappings, and KHL1 8-byte encoder."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
import json
import math
from pathlib import Path
import struct
from typing import Any, TypeVar

from .errors import EngineError, ErrorCode, PipelineStage

CONFIG_V2_VERSION = 2

_E = TypeVar("_E", bound=Enum)


class AlgorithmId:
    """Stable algorithm IDs matching legacy `config_v2.rs::ids`."""

    MATCHER_RESNET50 = "matcher.resnet50"
    MATCHER_DINOV2 = "matcher.dinov2"

    ALIGN_DIRECT_RESIZE = "align.direct_resize"
    ALIGN_XFEAT_HOMOGRAPHY = "align.xfeat_homography"
    ALIGN_XFEAT_TPS = "align.xfeat_tps"

    MASK_COMIC_TEXT_DETECTOR = "mask.comic_text_detector"
    MASK_HYBRID_TEXT_BUBBLE = "mask.hybrid_text_bubble"
    MASK_APEX_D1 = "mask.apex_d1"
    MASK_BLANK_PROJECT = "mask.blank_project"
    MASK_FULL_TOP = "mask.full_top"

    BLEND_SOFT_ALPHA = "blend.soft_alpha"

    EXPORT_IMAGE = "export.image"
    EXPORT_LAYERED_DIR = "export.layered_dir"
    EXPORT_NATIVE_PSD = "export.native_psd"


SUPPORTED_MATCHER_IDS = frozenset({AlgorithmId.MATCHER_RESNET50, AlgorithmId.MATCHER_DINOV2})
SUPPORTED_ALIGN_IDS = frozenset(
    {
        AlgorithmId.ALIGN_DIRECT_RESIZE,
        AlgorithmId.ALIGN_XFEAT_HOMOGRAPHY,
        AlgorithmId.ALIGN_XFEAT_TPS,
    }
)
SUPPORTED_MASK_IDS = frozenset(
    {
        AlgorithmId.MASK_HYBRID_TEXT_BUBBLE,
        AlgorithmId.MASK_APEX_D1,
        AlgorithmId.MASK_BLANK_PROJECT,
        AlgorithmId.MASK_FULL_TOP,
    }
)
SUPPORTED_BLEND_IDS = frozenset({AlgorithmId.BLEND_SOFT_ALPHA})
SUPPORTED_EXPORTER_IDS = frozenset(
    {
        AlgorithmId.EXPORT_IMAGE,
        AlgorithmId.EXPORT_LAYERED_DIR,
        AlgorithmId.EXPORT_NATIVE_PSD,
    }
)

_MASK_ID_ALIASES = {
    "mask.bubble_unet": AlgorithmId.MASK_HYBRID_TEXT_BUBBLE,
    AlgorithmId.MASK_COMIC_TEXT_DETECTOR: AlgorithmId.MASK_HYBRID_TEXT_BUBBLE,
}
_BLEND_ID_ALIASES = {"blend.poisson": AlgorithmId.BLEND_SOFT_ALPHA}
_EXPORTER_ID_ALIASES = {"export.photoshop": AlgorithmId.EXPORT_NATIVE_PSD}


class MatcherModel(str, Enum):
    DINOV2 = "Dinov2"
    RESNET50 = "ResNet50"


class AlignMode(str, Enum):
    HOMOGRAPHY = "Homography"
    TPS = "Tps"
    DIRECT_RESIZE = "DirectResize"


class SegmentModel(str, Enum):
    HYBRID_TEXT_BUBBLE = "HybridTextBubble"


class BlendMode(str, Enum):
    SOFT_ALPHA = "SoftAlpha"


class OutputMode(str, Enum):
    DIRECT_IMAGE = "DirectImage"
    NATIVE_PSD = "NativePsd"
    LAYERED_FOLDER = "LayeredFolder"


class OutputFormat(str, Enum):
    PNG = "Png"
    JPG = "Jpg"
    WEBP = "Webp"


class ConflictPolicy(str, Enum):
    FAIL_ON_CONFLICT = "FailOnConflict"
    SAVE_NEW_VERSION = "SaveNewVersion"
    OVERWRITE = "Overwrite"


class RomaWarpMode(IntEnum):
    AUTO = 0
    GLOBAL_HOMOGRAPHY = 1
    PANEL_AFFINE = 2
    SMOOTH_NON_RIGID = 3


class NonRigidStrength(IntEnum):
    GENTLE = 0
    BALANCED = 1
    TIGHT = 2


class AlignResampleFilter(IntEnum):
    LANCZOS4 = 0
    CUBIC = 1


class TopToneMatchMode(IntEnum):
    OFF = 0
    AUTO = 1
    GENTLE = 2
    STRONG = 3


class TopDenoiseLevel(IntEnum):
    OFF = 0
    AUTO = 1
    LIGHT = 2
    MEDIUM = 3
    STRONG = 4


class TopSharpenLevel(IntEnum):
    OFF = 0
    LIGHT = 1
    MEDIUM = 2
    STRONG = 3


class MaskExpandLevel(IntEnum):
    COMPACT = 0
    STANDARD = 1
    WIDE = 2


class MaskCoverageMode(IntEnum):
    TEXT_ONLY = 0
    PLAIN_BUBBLE = 1


_WIRE_SERDE_NAMES: dict[type[IntEnum], dict[str, IntEnum]] = {
    RomaWarpMode: {
        "Auto": RomaWarpMode.AUTO,
        "GlobalHomography": RomaWarpMode.GLOBAL_HOMOGRAPHY,
        "PanelAffine": RomaWarpMode.PANEL_AFFINE,
        "SmoothNonRigid": RomaWarpMode.SMOOTH_NON_RIGID,
    },
    NonRigidStrength: {
        "Gentle": NonRigidStrength.GENTLE,
        "Balanced": NonRigidStrength.BALANCED,
        "Tight": NonRigidStrength.TIGHT,
    },
    AlignResampleFilter: {
        "Lanczos4": AlignResampleFilter.LANCZOS4,
        "Cubic": AlignResampleFilter.CUBIC,
    },
    TopToneMatchMode: {
        "Off": TopToneMatchMode.OFF,
        "Auto": TopToneMatchMode.AUTO,
        "Gentle": TopToneMatchMode.GENTLE,
        "Strong": TopToneMatchMode.STRONG,
    },
    TopDenoiseLevel: {v.name.title(): v for v in TopDenoiseLevel},
    TopSharpenLevel: {
        "Off": TopSharpenLevel.OFF,
        "Light": TopSharpenLevel.LIGHT,
        "Medium": TopSharpenLevel.MEDIUM,
        "Strong": TopSharpenLevel.STRONG,
    },
    MaskExpandLevel: {
        "Compact": MaskExpandLevel.COMPACT,
        "Standard": MaskExpandLevel.STANDARD,
        "Wide": MaskExpandLevel.WIDE,
    },
    MaskCoverageMode: {
        "TextOnly": MaskCoverageMode.TEXT_ONLY,
        "PlainBubble": MaskCoverageMode.PLAIN_BUBBLE,
    },
}

_ENUM_ALIASES: dict[type[Enum], dict[str, str]] = {
    SegmentModel: {
        "ResNetUNet": SegmentModel.HYBRID_TEXT_BUBBLE.value,
        "ComicTextDetector": SegmentModel.HYBRID_TEXT_BUBBLE.value,
    },
    BlendMode: {
        "Poisson": BlendMode.SOFT_ALPHA.value,
    },
    OutputMode: {
        "PhotoshopCompat": OutputMode.NATIVE_PSD.value,
    },
}

UI_LABELS: dict[str, str] = {
    AlgorithmId.MATCHER_RESNET50: "ResNet50 (默认)",
    AlgorithmId.MATCHER_DINOV2: "DINOv2",
    AlgorithmId.ALIGN_DIRECT_RESIZE: "直接缩放",
    AlgorithmId.ALIGN_XFEAT_HOMOGRAPHY: "XFeat 单应性",
    AlgorithmId.ALIGN_XFEAT_TPS: "XFeat TPS 弹性对齐",
    AlgorithmId.MASK_HYBRID_TEXT_BUBBLE: "混合文本/气泡分割（原版）",
    AlgorithmId.MASK_APEX_D1: "apexD1 单模型分割（新版）",
    AlgorithmId.MASK_BLANK_PROJECT: "空白工程（手动）",
    AlgorithmId.MASK_FULL_TOP: "整页顶图对照",
    AlgorithmId.BLEND_SOFT_ALPHA: "柔和 Alpha 合成",
    AlgorithmId.EXPORT_IMAGE: "直接导出图片",
    AlgorithmId.EXPORT_LAYERED_DIR: "分层文件夹",
    AlgorithmId.EXPORT_NATIVE_PSD: "原生 PSD",
}


def _parse_str_enum(raw: Any, enum_cls: type[_E], field_name: str, warnings: list[str]) -> _E:
    if isinstance(raw, enum_cls):
        return raw
    if not isinstance(raw, str):
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"{field_name} must be a string for {enum_cls.__name__}, got {raw!r}",
        )
    alias_map = _ENUM_ALIASES.get(enum_cls, {})
    if raw in alias_map:
        canonical = alias_map[raw]
        warnings.append(f"deprecated alias {field_name}={raw!r} normalized to {canonical!r}")
        return enum_cls(canonical)
    try:
        return enum_cls(raw)
    except ValueError as exc:
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"unsupported value {raw!r} for {field_name}",
        ) from exc


def _parse_wire_enum(raw: Any, enum_cls: type[IntEnum], field_name: str) -> Any:
    if isinstance(raw, enum_cls):
        return raw
    if isinstance(raw, bool):
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"{field_name} must not be bool, got {raw!r}",
        )
    if isinstance(raw, int):
        try:
            return enum_cls(raw)
        except ValueError as exc:
            raise EngineError(
                PipelineStage.CONFIG,
                ErrorCode.INVALID_CONFIG,
                f"invalid wire value {raw!r} for {field_name}",
            ) from exc
    if isinstance(raw, str):
        name_map = _WIRE_SERDE_NAMES[enum_cls]
        if raw in name_map:
            return name_map[raw]
    raise EngineError(
        PipelineStage.CONFIG,
        ErrorCode.INVALID_CONFIG,
        f"unsupported value {raw!r} for {field_name}",
    )


def _normalize_id(
    raw: Any,
    supported: frozenset[str],
    aliases: dict[str, str],
    field_name: str,
    warnings: list[str],
) -> str:
    if not isinstance(raw, str):
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"{field_name} must be a string algorithm ID, got {raw!r}",
        )
    if raw in aliases:
        canonical = aliases[raw]
        warnings.append(f"deprecated alias {field_name}={raw!r} normalized to {canonical!r}")
        return canonical
    if raw not in supported:
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"unsupported algorithm ID {raw!r} for {field_name}",
        )
    return raw


@dataclass(frozen=True)
class MatchingConfig:
    raw_dir: str = ""
    candidate_dir: str = ""
    recursive: bool = True
    raw_recursive: bool | None = True
    top_recursive: bool | None = True
    similar_threshold: float = 0.75
    use_hungarian_matching: bool = True
    matcher_id: str = AlgorithmId.MATCHER_RESNET50


@dataclass(frozen=True)
class AlignConfig:
    algorithm_id: str = AlgorithmId.ALIGN_DIRECT_RESIZE
    align_review_mae_threshold: float = 28.0
    roma_warp_mode: RomaWarpMode = RomaWarpMode.AUTO
    roma_nonrigid_strength: NonRigidStrength = NonRigidStrength.BALANCED
    align_resample_filter: AlignResampleFilter = AlignResampleFilter.LANCZOS4
    top_tone_match: TopToneMatchMode = TopToneMatchMode.OFF
    top_sharpen: TopSharpenLevel = TopSharpenLevel.OFF
    local_alignment: bool = True
    top_denoise: TopDenoiseLevel = TopDenoiseLevel.OFF


@dataclass(frozen=True)
class MaskConfig:
    model_id: str = AlgorithmId.MASK_HYBRID_TEXT_BUBBLE
    tiled_inference: bool = True
    tile_size: int = 1024
    tile_overlap: int = 128
    roma_refine: bool = True
    koharu_layout: bool = True
    manual_mode: bool = False
    mask_expand: MaskExpandLevel = MaskExpandLevel.STANDARD
    mask_expand_px: int = 0
    mask_coverage: MaskCoverageMode = MaskCoverageMode.TEXT_ONLY
    coverage_impl: str = ""
    coverage_version: str = ""
    small_text_enhancement: bool = True
    apex_zoom_recheck: bool = False


@dataclass(frozen=True)
class OutputConfig:
    output_root: str | None = None
    blend_id: str = AlgorithmId.BLEND_SOFT_ALPHA
    exporter_id: str = AlgorithmId.EXPORT_IMAGE
    output_format: OutputFormat = OutputFormat.PNG
    jpeg_quality: int = 95
    png_compress_level: int = 6
    conflict_policy: ConflictPolicy = ConflictPolicy.FAIL_ON_CONFLICT
    rename_copy: bool = False
    overwrite_existing_remake: bool = False


KOHARU_PERCENTAGES = range(25, 101, 5)


@dataclass(frozen=True)
class ResourceConfig:
    use_gpu_directml: bool = True
    allow_cpu_fallback: bool = True
    koharu_light: bool = False
    koharu_percent: int = 50

    @property
    def effective_koharu_percent(self):
        return self.koharu_percent if self.koharu_light and not self.use_gpu_directml else None


@dataclass(frozen=True)
class ConfigV2:
    version: int = CONFIG_V2_VERSION
    matching: MatchingConfig = field(default_factory=MatchingConfig)
    align: AlignConfig = field(default_factory=AlignConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    resource: ResourceConfig = field(default_factory=ResourceConfig)
    unknown_fields: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = field(default_factory=tuple)
    operations: tuple[tuple[str, str, str], ...] = ()
    stage_order: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if (not isinstance(self.operations, tuple)
                or any(not isinstance(row, tuple) or len(row) != 3 or
                       not all(isinstance(v, str) and v for v in row) for row in self.operations)
                or len({row[0] for row in self.operations}) != len(self.operations)):
            raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG, "Invalid operations")
        if (not isinstance(self.stage_order, tuple)
                or any(not isinstance(s, str) or not s.strip() for s in self.stage_order)
                or len(set(self.stage_order)) != len(self.stage_order)):
            raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG, "Invalid stage_order")
        impl, version = self.mask.coverage_impl, self.mask.coverage_version
        if not isinstance(impl, str) or not isinstance(version, str) or bool(impl) != bool(version):
            raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG, "Incomplete mask implementation")
        m = self.matching
        if not math.isfinite(m.similar_threshold) or not (0.0 <= m.similar_threshold <= 1.0):
            raise EngineError(
                PipelineStage.CONFIG,
                ErrorCode.INVALID_CONFIG,
                f"matching.similar_threshold must be finite in [0.0, 1.0], got {m.similar_threshold}",
            )
        a = self.align
        if not math.isfinite(a.align_review_mae_threshold) or a.align_review_mae_threshold < 0.0:
            raise EngineError(
                PipelineStage.CONFIG,
                ErrorCode.INVALID_CONFIG,
                f"align.align_review_mae_threshold must be finite and >= 0, got {a.align_review_mae_threshold}",
            )
        mk = self.mask
        if type(mk.apex_zoom_recheck) is not bool:
            raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG, "apex_zoom_recheck must be a bool")
        if type(mk.mask_expand_px) is not int or not -64 <= mk.mask_expand_px <= 64:
            raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG, "mask_expand_px must be an integer from -64 to 64")
        if self.resource.koharu_percent not in KOHARU_PERCENTAGES:
            raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG, "CPU layout percentage must be 25–100 in steps of 5")
        if mk.tile_size < 64:
            raise EngineError(
                PipelineStage.CONFIG,
                ErrorCode.INVALID_CONFIG,
                f"mask.tile_size must be >= 64, got {mk.tile_size}",
            )
        if mk.tile_overlap >= mk.tile_size // 2 or mk.tile_overlap < 0:
            raise EngineError(
                PipelineStage.CONFIG,
                ErrorCode.INVALID_CONFIG,
                f"mask.tile_overlap must be in [0, tile_size // 2), got {mk.tile_overlap}",
            )
        out = self.output
        if not (1 <= out.jpeg_quality <= 100):
            raise EngineError(
                PipelineStage.CONFIG,
                ErrorCode.INVALID_CONFIG,
                f"output.jpeg_quality must be in 1..=100, got {out.jpeg_quality}",
            )
        if out.output_root is not None:
            if out.output_root == "":
                raise EngineError(
                    PipelineStage.CONFIG,
                    ErrorCode.INVALID_CONFIG,
                    "output.output_root must not be empty",
                )
            if m.raw_dir and out.output_root == m.raw_dir:
                raise EngineError(
                    PipelineStage.CONFIG,
                    ErrorCode.INVALID_CONFIG,
                    "output.output_root must not equal matching.raw_dir",
                )
            if m.candidate_dir and out.output_root == m.candidate_dir:
                raise EngineError(
                    PipelineStage.CONFIG,
                    ErrorCode.INVALID_CONFIG,
                    "output.output_root must not equal matching.candidate_dir",
                )


@dataclass(frozen=True)
class ConfigMigrationReport:
    config: ConfigV2
    migrated_from_version: int
    diagnostics: tuple[str, ...]
    preserved_unknown_keys: tuple[str, ...]


def encode_khl1_options(align: AlignConfig, mask: MaskConfig) -> bytes:
    """Pack the 8-byte KHL1 option header matching `scripts/layout/protocol.py`."""
    return struct.pack(
        "<BBBBBBBB",
        int(align.roma_warp_mode),
        int(align.roma_nonrigid_strength),
        int(align.align_resample_filter),
        int(align.top_tone_match),
        int(align.top_sharpen),
        int(mask.mask_expand),
        int(mask.mask_coverage),
        int(align.top_denoise),
    )


_V2_KNOWN_TOP_KEYS = frozenset({"operations", "stage_order", "version", "matching", "align", "mask", "output", "resource", "enhance"})
_V1_MATCHER_TO_ID = {
    MatcherModel.RESNET50: AlgorithmId.MATCHER_RESNET50,
    MatcherModel.DINOV2: AlgorithmId.MATCHER_DINOV2,
}
_V1_ALIGN_TO_ID = {
    AlignMode.DIRECT_RESIZE: AlgorithmId.ALIGN_DIRECT_RESIZE,
    AlignMode.HOMOGRAPHY: AlgorithmId.ALIGN_XFEAT_HOMOGRAPHY,
    AlignMode.TPS: AlgorithmId.ALIGN_XFEAT_TPS,
}
_V1_OUTPUT_TO_ID = {
    OutputMode.DIRECT_IMAGE: AlgorithmId.EXPORT_IMAGE,
    OutputMode.NATIVE_PSD: AlgorithmId.EXPORT_NATIVE_PSD,
    OutputMode.LAYERED_FOLDER: AlgorithmId.EXPORT_LAYERED_DIR,
}


def _read_denoise(section):
    if "top_denoise" in section:
        return _parse_wire_enum(section["top_denoise"], TopDenoiseLevel, "align.top_denoise")
    # Old strong sharpening included a bilateral filter.
    sharp = _parse_wire_enum(section.get("top_sharpen", 0), TopSharpenLevel, "top_sharpen")
    return TopDenoiseLevel.MEDIUM if sharp == TopSharpenLevel.STRONG else TopDenoiseLevel.OFF


def _build_v2_from_sections(raw: dict[str, Any], warnings: list[str]) -> ConfigV2:
    if "enhance" in raw:
        warnings.append("removed legacy 'enhance' block from ConfigV2")
    unknown = {k: v for k, v in raw.items() if k not in _V2_KNOWN_TOP_KEYS}
    if unknown:
        warnings.append("preserved unknown top-level keys: " + ", ".join(sorted(unknown)))

    rows = raw.get("operations", ())
    if not isinstance(rows, (tuple, list)) or not all(isinstance(row, (tuple, list)) for row in rows):
        raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG, "Expected operation list")
    order_raw = raw.get("stage_order", ())
    if (not isinstance(order_raw, (tuple, list))
            or any(not isinstance(s, str) or not s.strip() for s in order_raw)):
        raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG, "Expected stage_order list of strings")
    ms = _require_section(raw, "matching")
    al = _require_section(raw, "align")
    mk = _require_section(raw, "mask")
    ou = _require_section(raw, "output")
    rs = _require_section(raw, "resource")

    recursive = bool(ms.get("recursive", True))
    raw_rec = ms.get("raw_recursive")
    top_rec = ms.get("top_recursive")
    matching = MatchingConfig(
        raw_dir=str(ms.get("raw_dir", "")),
        candidate_dir=str(ms.get("candidate_dir", "")),
        recursive=recursive,
        raw_recursive=recursive if raw_rec is None else bool(raw_rec),
        top_recursive=recursive if top_rec is None else bool(top_rec),
        similar_threshold=float(ms.get("similar_threshold", 0.75)),
        use_hungarian_matching=bool(ms.get("use_hungarian_matching", True)),
        matcher_id=_normalize_id(
            ms.get("matcher_id", AlgorithmId.MATCHER_RESNET50),
            SUPPORTED_MATCHER_IDS,
            {},
            "matching.matcher_id",
            warnings,
        ),
    )
    align = AlignConfig(
        algorithm_id=_normalize_id(
            al.get("algorithm_id", AlgorithmId.ALIGN_DIRECT_RESIZE),
            SUPPORTED_ALIGN_IDS,
            {},
            "align.algorithm_id",
            warnings,
        ),
        local_alignment=bool(al.get("local_alignment", True)),
        align_review_mae_threshold=float(al.get("align_review_mae_threshold", 28.0)),
        roma_warp_mode=_parse_wire_enum(al.get("roma_warp_mode", RomaWarpMode.AUTO), RomaWarpMode, "align.roma_warp_mode"),
        roma_nonrigid_strength=_parse_wire_enum(al.get("roma_nonrigid_strength", NonRigidStrength.BALANCED), NonRigidStrength, "align.roma_nonrigid_strength"),
        align_resample_filter=_parse_wire_enum(al.get("align_resample_filter", AlignResampleFilter.LANCZOS4), AlignResampleFilter, "align.align_resample_filter"),
        top_tone_match=_parse_wire_enum(al.get("top_tone_match", TopToneMatchMode.OFF), TopToneMatchMode, "align.top_tone_match"),
        top_denoise=_read_denoise(al),
        top_sharpen=_parse_wire_enum(al.get("top_sharpen", TopSharpenLevel.OFF), TopSharpenLevel, "align.top_sharpen"),
    )
    mask = MaskConfig(
        coverage_impl=mk.get("coverage_impl", ""),
        coverage_version=mk.get("coverage_version", ""),
        model_id=_normalize_id(
            mk.get("model_id", AlgorithmId.MASK_HYBRID_TEXT_BUBBLE),
            SUPPORTED_MASK_IDS,
            _MASK_ID_ALIASES,
            "mask.model_id",
            warnings,
        ),
        small_text_enhancement=bool(mk.get("small_text_enhancement", True)),
        tiled_inference=bool(mk.get("tiled_inference", True)),
        tile_size=int(mk.get("tile_size", 1024)),
        tile_overlap=int(mk.get("tile_overlap", 128)),
        roma_refine=bool(mk.get("roma_refine", True)),
        manual_mode=bool(mk.get("manual_mode", False)),
        mask_expand=_parse_wire_enum(mk.get("mask_expand", MaskExpandLevel.STANDARD), MaskExpandLevel, "mask.mask_expand"),
        mask_expand_px=mk.get("mask_expand_px", 0),
        mask_coverage=_parse_wire_enum(mk.get("mask_coverage", MaskCoverageMode.TEXT_ONLY), MaskCoverageMode, "mask.mask_coverage"),
        apex_zoom_recheck=bool(mk.get("apex_zoom_recheck", False)),
    )
    output = OutputConfig(
        output_root=ou.get("output_root"),
        blend_id=_normalize_id(
            ou.get("blend_id", AlgorithmId.BLEND_SOFT_ALPHA),
            SUPPORTED_BLEND_IDS,
            _BLEND_ID_ALIASES,
            "output.blend_id",
            warnings,
        ),
        exporter_id=_normalize_id(
            ou.get("exporter_id", AlgorithmId.EXPORT_IMAGE),
            SUPPORTED_EXPORTER_IDS,
            _EXPORTER_ID_ALIASES,
            "output.exporter_id",
            warnings,
        ),
        output_format=_parse_str_enum(ou.get("output_format", OutputFormat.PNG), OutputFormat, "output.output_format", warnings),
        jpeg_quality=int(ou.get("jpeg_quality", 95)),
        png_compress_level=int(ou.get("png_compress_level", 6)),
        conflict_policy=_parse_str_enum(ou.get("conflict_policy", ConflictPolicy.FAIL_ON_CONFLICT), ConflictPolicy, "output.conflict_policy", warnings),
        rename_copy=bool(ou.get("rename_copy", False)),
        overwrite_existing_remake=bool(ou.get("overwrite_existing_remake", False)),
    )
    resource = ResourceConfig(
        use_gpu_directml=bool(rs.get("use_gpu_directml", True)),
        allow_cpu_fallback=bool(rs.get("allow_cpu_fallback", True)),
        koharu_light=bool(rs.get("koharu_light", False)),
        koharu_percent=int(rs.get("koharu_percent", 50)),
    )
    return ConfigV2(
        version=CONFIG_V2_VERSION,
        matching=matching,
        operations=tuple(tuple(row) for row in rows),
        stage_order=tuple(order_raw),
        align=align,
        mask=mask,
        output=output,
        resource=resource,
        unknown_fields=unknown,
        warnings=tuple(warnings),
    )


def _require_section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    val = raw.get(name)
    if val is None:
        return {}
    if not isinstance(val, dict):
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"config section '{name}' must be an object",
        )
    return val


_V1_KNOWN_KEYS = frozenset(
    {
        "match_to_dir", "match_from_dir", "match_from_son", "match_to_son",
        "similar_threshold", "use_hungarian_matching", "matcher_model",
        "use_gpu_directml", "align_mode", "segment_model", "tiled_inference",
        "tile_size", "tile_overlap", "roma_refine", "koharu_layout",
        "align_review_mae_threshold", "blend_mode", "output_mode",
        "output_format", "jpeg_quality", "rename_copy",
        "overwrite_existing_remake", "manual_mode", "roma_warp_mode",
        "roma_nonrigid_strength", "align_resample_filter", "top_tone_match",
        "top_sharpen", "top_denoise", "mask_expand", "mask_coverage",
    }
)


def _build_from_v1(raw: dict[str, Any], warnings: list[str]) -> ConfigV2:
    unknown = {k: v for k, v in raw.items() if k not in _V1_KNOWN_KEYS}
    if unknown:
        warnings.append("preserved unknown legacy keys: " + ", ".join(sorted(unknown)))
    matcher_enum = _parse_str_enum(raw.get("matcher_model", MatcherModel.RESNET50), MatcherModel, "matcher_model", warnings)
    align_enum = _parse_str_enum(raw.get("align_mode", AlignMode.DIRECT_RESIZE), AlignMode, "align_mode", warnings)
    _parse_str_enum(raw.get("segment_model", SegmentModel.HYBRID_TEXT_BUBBLE), SegmentModel, "segment_model", warnings)
    _parse_str_enum(raw.get("blend_mode", BlendMode.SOFT_ALPHA), BlendMode, "blend_mode", warnings)
    out_enum = _parse_str_enum(raw.get("output_mode", OutputMode.DIRECT_IMAGE), OutputMode, "output_mode", warnings)

    to_son = bool(raw.get("match_to_son", True))
    from_son = bool(raw.get("match_from_son", True))
    warnings.append("migrated legacy RemakeConfig (v1) to ConfigV2")
    return ConfigV2(
        version=CONFIG_V2_VERSION,
        matching=MatchingConfig(
            raw_dir=str(raw.get("match_to_dir", "")),
            candidate_dir=str(raw.get("match_from_dir", "")),
            recursive=to_son or from_son,
            raw_recursive=to_son,
            top_recursive=from_son,
            similar_threshold=float(raw.get("similar_threshold", 0.75)),
            use_hungarian_matching=bool(raw.get("use_hungarian_matching", True)),
            matcher_id=_V1_MATCHER_TO_ID[matcher_enum],
        ),
        align=AlignConfig(
            algorithm_id=_V1_ALIGN_TO_ID[align_enum],
            align_review_mae_threshold=float(raw.get("align_review_mae_threshold", 28.0)),
            roma_warp_mode=_parse_wire_enum(raw.get("roma_warp_mode", RomaWarpMode.AUTO), RomaWarpMode, "roma_warp_mode"),
            roma_nonrigid_strength=_parse_wire_enum(raw.get("roma_nonrigid_strength", NonRigidStrength.BALANCED), NonRigidStrength, "roma_nonrigid_strength"),
            align_resample_filter=_parse_wire_enum(raw.get("align_resample_filter", AlignResampleFilter.LANCZOS4), AlignResampleFilter, "align_resample_filter"),
            top_tone_match=_parse_wire_enum(raw.get("top_tone_match", TopToneMatchMode.OFF), TopToneMatchMode, "top_tone_match"),
            top_denoise=_read_denoise(raw),
            top_sharpen=_parse_wire_enum(raw.get("top_sharpen", TopSharpenLevel.OFF), TopSharpenLevel, "top_sharpen"),
        ),
        mask=MaskConfig(
            model_id=AlgorithmId.MASK_HYBRID_TEXT_BUBBLE,
            tiled_inference=bool(raw.get("tiled_inference", True)),
            tile_size=int(raw.get("tile_size", 1024)),
            tile_overlap=int(raw.get("tile_overlap", 128)),
            roma_refine=bool(raw.get("roma_refine", True)),
            manual_mode=bool(raw.get("manual_mode", False)),
            mask_expand=_parse_wire_enum(raw.get("mask_expand", MaskExpandLevel.STANDARD), MaskExpandLevel, "mask_expand"),
            mask_coverage=_parse_wire_enum(raw.get("mask_coverage", MaskCoverageMode.TEXT_ONLY), MaskCoverageMode, "mask_coverage"),
        ),
        output=OutputConfig(
            output_root=None,
            blend_id=AlgorithmId.BLEND_SOFT_ALPHA,
            exporter_id=_V1_OUTPUT_TO_ID[out_enum],
            output_format=_parse_str_enum(raw.get("output_format", OutputFormat.PNG), OutputFormat, "output_format", warnings),
            jpeg_quality=int(raw.get("jpeg_quality", 95)),
            rename_copy=bool(raw.get("rename_copy", False)),
            overwrite_existing_remake=bool(raw.get("overwrite_existing_remake", False)),
        ),
        resource=ResourceConfig(
            use_gpu_directml=bool(raw.get("use_gpu_directml", True)),
            allow_cpu_fallback=True,
        ),
        unknown_fields=unknown,
        warnings=tuple(warnings),
    )


def load_config_dict(raw: Any) -> ConfigV2:
    """Parse a v1 or v2 config mapping strictly, rejecting unknown algorithms."""
    if not isinstance(raw, dict):
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            "config root must be a JSON object",
        )
    warnings: list[str] = []
    if "config" in raw:
        inner = _require_section(raw, "config")
        if not isinstance(raw["config"], dict) or not inner.keys() & _V1_KNOWN_KEYS:
            raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG, "Invalid desktop config")
        overlap = raw.keys() & (_V1_KNOWN_KEYS | (_V2_KNOWN_TOP_KEYS - {"version"}))
        if overlap or raw.get("version") == CONFIG_V2_VERSION:
            fields = ", ".join(sorted(overlap or {"version"}))
            raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG,
                              f"Conflicting desktop config and root fields: {fields}")
        warnings.append("imported Rust desktop config")
        outer = {k: v for k, v in raw.items() if k != "config"}
        return _build_from_v1({**outer, **inner}, warnings)
    if raw.get("version") == CONFIG_V2_VERSION or any(
        key in raw for key in ("matching", "align", "mask", "output", "resource", "enhance")
    ):
        return _build_v2_from_sections(raw, warnings)
    return _build_from_v1(raw, warnings)


def load_config_json(text: str) -> ConfigV2:
    """Parse config JSON text and raise `EngineError` on malformed JSON."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"invalid JSON: {exc.msg}",
        ) from exc
    return load_config_dict(parsed)


def load_config_file(path: Path) -> ConfigV2:
    """Read and parse a UTF-8 JSON config file."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.IO,
            f"failed to read config file {path}: {exc}",
        ) from exc
    return load_config_json(text)
