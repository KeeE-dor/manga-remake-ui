"""ConfigV2 schema and enum mappings."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
import json
import math
import os
from pathlib import Path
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

}

UI_LABELS: dict[str, str] = {
    AlgorithmId.MATCHER_RESNET50: "ResNet50 (默认)",
    AlgorithmId.MATCHER_DINOV2: "DINOv2",
    AlgorithmId.ALIGN_DIRECT_RESIZE: "直接缩放",
    AlgorithmId.ALIGN_XFEAT_HOMOGRAPHY: "XFeat 单应性",
    AlgorithmId.ALIGN_XFEAT_TPS: "XFeat TPS 弹性对齐",
    AlgorithmId.MASK_APEX_D1: "apexD1 单模型分割",
    AlgorithmId.MASK_BLANK_PROJECT: "空白工程（手动）",
    AlgorithmId.MASK_FULL_TOP: "整页顶图对照",
    AlgorithmId.BLEND_SOFT_ALPHA: "柔和 Alpha 合成",
    AlgorithmId.EXPORT_IMAGE: "直接导出图片",
    AlgorithmId.EXPORT_LAYERED_DIR: "分层文件夹",
    AlgorithmId.EXPORT_NATIVE_PSD: "原生 PSD",
}


def _parse_str_enum(raw: Any, enum_cls: type[_E], field_name: str) -> _E:
    if isinstance(raw, enum_cls):
        return raw
    if not isinstance(raw, str):
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"{field_name} must be a string for {enum_cls.__name__}, got {raw!r}",
        )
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
    field_name: str,
) -> str:
    if not isinstance(raw, str):
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            f"{field_name} must be a string algorithm ID, got {raw!r}",
        )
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


# Accept these fields on legacy input, but never persist or fingerprint them.
RETIRED_SETTINGS = {
    "mask": frozenset({"tiled_inference", "tile_size", "tile_overlap", "small_text_enhancement",
                       "apex_zoom_recheck", "koharu_layout", "mask_expand", "mask_coverage"}),
    "resource": frozenset({"koharu_light", "koharu_percent"}),
}


@dataclass(frozen=True)
class MaskConfig:
    model_id: str = AlgorithmId.MASK_APEX_D1
    roma_refine: bool = True
    manual_mode: bool = False
    mask_expand_px: int = 0
    coverage_impl: str = ""
    coverage_version: str = ""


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


@dataclass(frozen=True)
class ResourceConfig:
    use_gpu_directml: bool = True
    allow_cpu_fallback: bool = True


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
        if self.version != CONFIG_V2_VERSION:
            raise EngineError(
                PipelineStage.CONFIG,
                ErrorCode.INVALID_CONFIG,
                f"Unsupported config version: {self.version}",
            )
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
        if type(mk.mask_expand_px) is not int or not -64 <= mk.mask_expand_px <= 64:
            raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG, "mask_expand_px must be an integer from -64 to 64")
        out = self.output
        if type(out.jpeg_quality) is not int or not (1 <= out.jpeg_quality <= 100):
            raise EngineError(
                PipelineStage.CONFIG,
                ErrorCode.INVALID_CONFIG,
                f"output.jpeg_quality must be an integer in 1..=100, got {out.jpeg_quality}",
            )
        if type(out.png_compress_level) is not int or not (0 <= out.png_compress_level <= 9):
            raise EngineError(
                PipelineStage.CONFIG,
                ErrorCode.INVALID_CONFIG,
                f"output.png_compress_level must be an integer in 0..=9, got {out.png_compress_level}",
            )
        if out.output_root is not None:
            if not isinstance(out.output_root, str) or not out.output_root.strip():
                raise EngineError(
                    PipelineStage.CONFIG,
                    ErrorCode.INVALID_CONFIG,
                    "output.output_root must not be empty",
                )
            norm_out = os.path.normcase(os.path.normpath(out.output_root.strip()))
            if m.raw_dir and norm_out == os.path.normcase(os.path.normpath(m.raw_dir.strip())):
                raise EngineError(
                    PipelineStage.CONFIG,
                    ErrorCode.INVALID_CONFIG,
                    "output.output_root must not equal matching.raw_dir",
                )
            if m.candidate_dir and norm_out == os.path.normcase(os.path.normpath(m.candidate_dir.strip())):
                raise EngineError(
                    PipelineStage.CONFIG,
                    ErrorCode.INVALID_CONFIG,
                    "output.output_root must not equal matching.candidate_dir",
                )


def alignment_options(align: AlignConfig) -> dict[str, int]:
    return {
        "warp_mode": int(align.roma_warp_mode),
        "nonrigid_strength": int(align.roma_nonrigid_strength),
        "resample_filter": int(align.align_resample_filter),
        "tone_match": int(align.top_tone_match),
        "sharpen_level": int(align.top_sharpen),
        "denoise_level": int(align.top_denoise),
    }



_V2_KNOWN_TOP_KEYS = frozenset({"operations", "stage_order", "version", "matching", "align", "mask", "output", "resource", "enhance"})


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
            "matching.matcher_id",
        ),
    )
    align = AlignConfig(
        algorithm_id=_normalize_id(
            al.get("algorithm_id", AlgorithmId.ALIGN_DIRECT_RESIZE),
            SUPPORTED_ALIGN_IDS,
            "align.algorithm_id",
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
            mk.get("model_id", AlgorithmId.MASK_APEX_D1),
            SUPPORTED_MASK_IDS,
            "mask.model_id",
        ),
        roma_refine=bool(mk.get("roma_refine", True)),
        manual_mode=bool(mk.get("manual_mode", False)),
        mask_expand_px=mk.get("mask_expand_px", 0),
    )
    raw_png = ou.get("png_compress_level", 6)
    png_level = raw_png if isinstance(raw_png, bool) else int(raw_png)
    output = OutputConfig(
        output_root=ou.get("output_root"),
        blend_id=_normalize_id(
            ou.get("blend_id", AlgorithmId.BLEND_SOFT_ALPHA),
            SUPPORTED_BLEND_IDS,
            "output.blend_id",
        ),
        exporter_id=_normalize_id(
            ou.get("exporter_id", AlgorithmId.EXPORT_IMAGE),
            SUPPORTED_EXPORTER_IDS,
            "output.exporter_id",
        ),
        output_format=_parse_str_enum(ou.get("output_format", OutputFormat.PNG), OutputFormat, "output.output_format"),
        jpeg_quality=int(ou.get("jpeg_quality", 95)),
        png_compress_level=png_level,
        conflict_policy=_parse_str_enum(ou.get("conflict_policy", ConflictPolicy.FAIL_ON_CONFLICT), ConflictPolicy, "output.conflict_policy"),
        rename_copy=bool(ou.get("rename_copy", False)),
        overwrite_existing_remake=bool(ou.get("overwrite_existing_remake", False)),
    )
    resource = ResourceConfig(
        use_gpu_directml=bool(rs.get("use_gpu_directml", True)),
        allow_cpu_fallback=bool(rs.get("allow_cpu_fallback", True)),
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


def load_config_dict(raw: Any) -> ConfigV2:
    """Parse a ConfigV2 mapping strictly, rejecting unknown algorithms."""
    if not isinstance(raw, dict):
        raise EngineError(
            PipelineStage.CONFIG,
            ErrorCode.INVALID_CONFIG,
            "config root must be a JSON object",
        )
    if raw.get("version") != CONFIG_V2_VERSION or "config" in raw:
        raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG,
                          "Expected ConfigV2 with version 2 and top-level sections")
    return _build_v2_from_sections(raw, [])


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
