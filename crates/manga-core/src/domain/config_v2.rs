use crate::config::{
    AlignMode, AlignResampleFilter, BlendMode, MaskCoverageMode, MaskExpandLevel, MatcherModel,
    NonRigidStrength, OutputFormat, OutputMode, RemakeConfig, RomaWarpMode, SegmentModel,
    TopSharpenLevel, TopToneMatchMode,
};
use crate::domain::types::ConflictPolicy;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;

pub const CONFIG_V2_VERSION: u32 = 2;

/// Stable algorithm and model identifiers used in serialized ConfigV2 snapshots.
pub mod ids {
    pub const MATCHER_RESNET50: &str = "matcher.resnet50";
    pub const MATCHER_DINOV2: &str = "matcher.dinov2";

    pub const ALIGN_DIRECT_RESIZE: &str = "align.direct_resize";
    pub const ALIGN_XFEAT_HOMOGRAPHY: &str = "align.xfeat_homography";
    pub const ALIGN_XFEAT_TPS: &str = "align.xfeat_tps";

    pub const MASK_COMIC_TEXT_DETECTOR: &str = "mask.comic_text_detector";
    pub const MASK_HYBRID_TEXT_BUBBLE: &str = "mask.hybrid_text_bubble";
    pub const MASK_BLANK_PROJECT: &str = "mask.blank_project";
    pub const MASK_FULL_TOP: &str = "mask.full_top";

    pub const BLEND_SOFT_ALPHA: &str = "blend.soft_alpha";

    pub const EXPORT_IMAGE: &str = "export.image";
    pub const EXPORT_LAYERED_DIR: &str = "export.layered_dir";
    pub const EXPORT_NATIVE_PSD: &str = "export.native_psd";
}

/// Pure serde JSON-compatible value tree so `manga-core` does not depend on `serde_json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RawConfigValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<RawConfigValue>),
    Object(BTreeMap<String, RawConfigValue>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MatchConfig {
    pub raw_dir: PathBuf,
    pub candidate_dir: PathBuf,
    pub recursive: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_recursive: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_recursive: Option<bool>,
    pub similar_threshold: f32,
    pub use_hungarian_matching: bool,
    pub matcher_id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AlignConfig {
    pub algorithm_id: String,
    pub align_review_mae_threshold: f32,
    #[serde(default)]
    pub roma_warp_mode: RomaWarpMode,
    #[serde(default)]
    pub roma_nonrigid_strength: NonRigidStrength,
    #[serde(default)]
    pub align_resample_filter: AlignResampleFilter,
    #[serde(default)]
    pub top_tone_match: TopToneMatchMode,
    #[serde(default)]
    pub top_sharpen: TopSharpenLevel,
}

fn deserialize_mask_model_id<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    match raw.as_str() {
        "mask.bubble_unet" | ids::MASK_COMIC_TEXT_DETECTOR => {
            Ok(ids::MASK_HYBRID_TEXT_BUBBLE.to_string())
        }
        _ => Ok(raw),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MaskConfig {
    #[serde(deserialize_with = "deserialize_mask_model_id")]
    pub model_id: String,
    pub tiled_inference: bool,
    pub tile_size: u32,
    pub tile_overlap: u32,
    pub roma_refine: bool,
    pub koharu_layout: bool,
    #[serde(default)]
    pub manual_mode: bool,
    #[serde(default)]
    pub mask_expand: MaskExpandLevel,
    #[serde(default)]
    pub mask_coverage: MaskCoverageMode,
}

fn deserialize_blend_id<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    if raw == "blend.poisson" {
        Ok(ids::BLEND_SOFT_ALPHA.to_string())
    } else {
        Ok(raw)
    }
}

fn deserialize_exporter_id<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    if raw == "export.photoshop" {
        Ok(ids::EXPORT_NATIVE_PSD.to_string())
    } else {
        Ok(raw)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputConfig {
    pub output_root: Option<PathBuf>,
    #[serde(deserialize_with = "deserialize_blend_id")]
    pub blend_id: String,
    #[serde(deserialize_with = "deserialize_exporter_id")]
    pub exporter_id: String,
    pub output_format: OutputFormat,
    pub jpeg_quality: u8,
    pub conflict_policy: ConflictPolicy,
    pub rename_copy: bool,
    #[serde(default)]
    pub overwrite_existing_remake: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[derive(Eq)]
#[serde(default)]
pub struct ResourceConfig {
    pub use_gpu_directml: bool,
    pub allow_cpu_fallback: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[derive(Eq)]
pub struct ConfigValidationError {
    pub field: String,
    pub message: String,
}

impl ConfigValidationError {
    pub fn new(field: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for ConfigValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.field, self.message)
    }
}

impl std::error::Error for ConfigValidationError {}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ConfigV2 {
    pub version: u32,
    pub matching: MatchConfig,
    pub align: AlignConfig,
    pub mask: MaskConfig,
    pub output: OutputConfig,
    pub resource: ResourceConfig,
    #[serde(flatten)]
    pub unknown_fields: BTreeMap<String, RawConfigValue>,
}

impl Default for MatchConfig {
    fn default() -> Self {
        let d = RemakeConfig::default();
        Self {
            raw_dir: d.match_to_dir,
            candidate_dir: d.match_from_dir,
            recursive: d.match_to_son || d.match_from_son,
            raw_recursive: Some(d.match_to_son),
            top_recursive: Some(d.match_from_son),
            similar_threshold: d.similar_threshold,
            use_hungarian_matching: d.use_hungarian_matching,
            matcher_id: ids::MATCHER_RESNET50.to_string(),
        }
    }
}

impl Default for AlignConfig {
    fn default() -> Self {
        let d = RemakeConfig::default();
        Self {
            algorithm_id: ids::ALIGN_DIRECT_RESIZE.to_string(),
            align_review_mae_threshold: d.align_review_mae_threshold,
            roma_warp_mode: d.roma_warp_mode,
            roma_nonrigid_strength: d.roma_nonrigid_strength,
            align_resample_filter: d.align_resample_filter,
            top_tone_match: d.top_tone_match,
            top_sharpen: d.top_sharpen,
        }
    }
}

impl Default for MaskConfig {
    fn default() -> Self {
        let d = RemakeConfig::default();
        Self {
            model_id: ids::MASK_HYBRID_TEXT_BUBBLE.to_string(),
            tiled_inference: d.tiled_inference,
            tile_size: d.tile_size,
            tile_overlap: d.tile_overlap,
            roma_refine: d.roma_refine,
            koharu_layout: d.koharu_layout,
            manual_mode: d.manual_mode,
            mask_expand: d.mask_expand,
            mask_coverage: d.mask_coverage,
        }
    }
}

impl Default for OutputConfig {
    fn default() -> Self {
        let d = RemakeConfig::default();
        Self {
            output_root: None,
            blend_id: ids::BLEND_SOFT_ALPHA.to_string(),
            exporter_id: ids::EXPORT_IMAGE.to_string(),
            output_format: d.output_format,
            jpeg_quality: d.jpeg_quality,
            conflict_policy: ConflictPolicy::FailOnConflict,
            rename_copy: d.rename_copy,
            overwrite_existing_remake: d.overwrite_existing_remake,
        }
    }
}

impl Default for ResourceConfig {
    fn default() -> Self {
        let d = RemakeConfig::default();
        Self {
            use_gpu_directml: d.use_gpu_directml,
            allow_cpu_fallback: true,
        }
    }
}

impl Default for ConfigV2 {
    fn default() -> Self {
        Self::from_legacy(&RemakeConfig::default())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfigMigrationReport {
    pub config: ConfigV2,
    pub migrated_from_version: u32,
    pub diagnostics: Vec<String>,
    pub preserved_unknown_keys: Vec<String>,
}

impl ConfigV2 {
    pub fn from_legacy(legacy: &RemakeConfig) -> Self {
        let matcher_id = match legacy.matcher_model {
            MatcherModel::ResNet50 => ids::MATCHER_RESNET50,
            MatcherModel::Dinov2 => ids::MATCHER_DINOV2,
        }
        .to_string();
        let align_id = match legacy.align_mode {
            AlignMode::DirectResize => ids::ALIGN_DIRECT_RESIZE,
            AlignMode::Homography => ids::ALIGN_XFEAT_HOMOGRAPHY,
            AlignMode::Tps => ids::ALIGN_XFEAT_TPS,
        }
        .to_string();
        let mask_id = match legacy.segment_model {
            SegmentModel::HybridTextBubble => ids::MASK_HYBRID_TEXT_BUBBLE,
        }
        .to_string();
        let blend_id = match legacy.blend_mode {
            BlendMode::SoftAlpha => ids::BLEND_SOFT_ALPHA,
        }
        .to_string();
        let exporter_id = match legacy.output_mode {
            OutputMode::DirectImage => ids::EXPORT_IMAGE,
            OutputMode::NativePsd => ids::EXPORT_NATIVE_PSD,
            OutputMode::LayeredFolder => ids::EXPORT_LAYERED_DIR,
        }
        .to_string();

        Self {
            version: CONFIG_V2_VERSION,
            matching: MatchConfig {
                raw_dir: legacy.match_to_dir.clone(),
                candidate_dir: legacy.match_from_dir.clone(),
                recursive: legacy.match_to_son || legacy.match_from_son,
                raw_recursive: Some(legacy.match_to_son),
                top_recursive: Some(legacy.match_from_son),
                similar_threshold: legacy.similar_threshold,
                use_hungarian_matching: legacy.use_hungarian_matching,
                matcher_id,
            },
            align: AlignConfig {
                algorithm_id: align_id,
                align_review_mae_threshold: legacy.align_review_mae_threshold,
                roma_warp_mode: legacy.roma_warp_mode,
                roma_nonrigid_strength: legacy.roma_nonrigid_strength,
                align_resample_filter: legacy.align_resample_filter,
                top_tone_match: legacy.top_tone_match,
                top_sharpen: legacy.top_sharpen,
            },
            mask: MaskConfig {
                model_id: mask_id,
                tiled_inference: legacy.tiled_inference,
                tile_size: legacy.tile_size,
                tile_overlap: legacy.tile_overlap,
                roma_refine: legacy.roma_refine,
                koharu_layout: legacy.koharu_layout,
                manual_mode: legacy.manual_mode,
                mask_expand: legacy.mask_expand,
                mask_coverage: legacy.mask_coverage,
            },
            output: OutputConfig {
                output_root: None,
                blend_id,
                exporter_id,
                output_format: legacy.output_format,
                jpeg_quality: legacy.jpeg_quality,
                conflict_policy: ConflictPolicy::FailOnConflict,
                rename_copy: legacy.rename_copy,
                overwrite_existing_remake: legacy.overwrite_existing_remake,
            },
            resource: ResourceConfig {
                use_gpu_directml: legacy.use_gpu_directml,
                allow_cpu_fallback: true,
            },
            unknown_fields: BTreeMap::new(),
        }
    }

    pub fn to_legacy(&self) -> RemakeConfig {
        let matcher_model = match self.matching.matcher_id.as_str() {
            ids::MATCHER_DINOV2 => MatcherModel::Dinov2,
            _ => MatcherModel::ResNet50,
        };
        let align_mode = match self.align.algorithm_id.as_str() {
            ids::ALIGN_DIRECT_RESIZE => AlignMode::DirectResize,
            ids::ALIGN_XFEAT_TPS => AlignMode::Tps,
            _ => AlignMode::Homography,
        };
        let segment_model = SegmentModel::HybridTextBubble;
        let blend_mode = BlendMode::SoftAlpha;
        let output_mode = match self.output.exporter_id.as_str() {
            ids::EXPORT_NATIVE_PSD | "export.photoshop" => OutputMode::NativePsd,
            ids::EXPORT_LAYERED_DIR => OutputMode::LayeredFolder,
            _ => OutputMode::DirectImage,
        };

        RemakeConfig {
            match_to_dir: self.matching.raw_dir.clone(),
            match_from_dir: self.matching.candidate_dir.clone(),
            match_from_son: self.matching.top_recursive.unwrap_or(self.matching.recursive),
            match_to_son: self.matching.raw_recursive.unwrap_or(self.matching.recursive),
            similar_threshold: self.matching.similar_threshold,
            use_hungarian_matching: self.matching.use_hungarian_matching,
            matcher_model,
            use_gpu_directml: self.resource.use_gpu_directml,
            align_mode,
            segment_model,
            tiled_inference: self.mask.tiled_inference,
            tile_size: self.mask.tile_size,
            tile_overlap: self.mask.tile_overlap,
            roma_refine: self.mask.roma_refine,
            koharu_layout: self.mask.koharu_layout,
            align_review_mae_threshold: self.align.align_review_mae_threshold,
            blend_mode,
            output_mode,
            output_format: self.output.output_format,
            jpeg_quality: self.output.jpeg_quality,
            rename_copy: self.output.rename_copy,
            overwrite_existing_remake: self.output.overwrite_existing_remake,
            manual_mode: self.mask.manual_mode,
            roma_warp_mode: self.align.roma_warp_mode,
            roma_nonrigid_strength: self.align.roma_nonrigid_strength,
            align_resample_filter: self.align.align_resample_filter,
            top_tone_match: self.align.top_tone_match,
            top_sharpen: self.align.top_sharpen,
            mask_expand: self.mask.mask_expand,
            mask_coverage: self.mask.mask_coverage,
        }
    }

    pub fn validate(&self) -> Result<(), Vec<ConfigValidationError>> {
        let mut errors = Vec::new();

        if !self.matching.similar_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.matching.similar_threshold)
        {
            errors.push(ConfigValidationError::new(
                "matching.similar_threshold",
                format!(
                    "必须在 [0.0, 1.0] 范围内，当前值 {}",
                    self.matching.similar_threshold
                ),
            ));
        }

        if self.mask.tile_size < 64 {
            errors.push(ConfigValidationError::new(
                "mask.tile_size",
                format!("必须 >= 64，当前值 {}", self.mask.tile_size),
            ));
        }

        if self.mask.tile_size >= 64 && self.mask.tile_overlap >= self.mask.tile_size / 2 {
            errors.push(ConfigValidationError::new(
                "mask.tile_overlap",
                format!(
                    "必须小于 tile_size / 2 ({})，当前值 {}",
                    self.mask.tile_size / 2,
                    self.mask.tile_overlap
                ),
            ));
        }

        if !(1..=100).contains(&self.output.jpeg_quality) {
            errors.push(ConfigValidationError::new(
                "output.jpeg_quality",
                format!("必须在 1..=100 范围内，当前值 {}", self.output.jpeg_quality),
            ));
        }

        if let Some(ref out_root) = self.output.output_root {
            if out_root.as_os_str().is_empty() {
                errors.push(ConfigValidationError::new(
                    "output.output_root",
                    "输出根目录不能为空路径",
                ));
            } else {
                if !self.matching.raw_dir.as_os_str().is_empty()
                    && out_root == &self.matching.raw_dir
                {
                    errors.push(ConfigValidationError::new(
                        "output.output_root",
                        "输出根目录不能与底图输入目录相同",
                    ));
                }
                if !self.matching.candidate_dir.as_os_str().is_empty()
                    && out_root == &self.matching.candidate_dir
                {
                    errors.push(ConfigValidationError::new(
                        "output.output_root",
                        "输出根目录不能与上层图输入目录相同",
                    ));
                }
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

pub fn migrate_legacy_config(
    legacy: &RemakeConfig,
    unknown_fields: BTreeMap<String, RawConfigValue>,
) -> ConfigMigrationReport {
    let mut config = ConfigV2::from_legacy(legacy);
    let preserved_unknown_keys: Vec<String> = unknown_fields.keys().cloned().collect();
    config.unknown_fields = unknown_fields;

    let mut diagnostics = vec!["已从旧版 RemakeConfig (v1) 迁移至 ConfigV2 (v2)".to_string()];
    if !preserved_unknown_keys.is_empty() {
        diagnostics.push(format!(
            "已保留 {} 个未知配置键：{}",
            preserved_unknown_keys.len(),
            preserved_unknown_keys.join(", ")
        ));
    }

    ConfigMigrationReport {
        config,
        migrated_from_version: 1,
        diagnostics,
        preserved_unknown_keys,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_and_mask_option_enums_roundtrip_and_match_wire_values() {
        assert_eq!(RomaWarpMode::Auto.to_wire_u8(), 0);
        assert_eq!(RomaWarpMode::GlobalHomography.to_wire_u8(), 1);
        assert_eq!(RomaWarpMode::PanelAffine.to_wire_u8(), 2);
        assert_eq!(RomaWarpMode::SmoothNonRigid.to_wire_u8(), 3);
        assert_eq!(NonRigidStrength::Gentle.to_wire_u8(), 0);
        assert_eq!(NonRigidStrength::Balanced.to_wire_u8(), 1);
        assert_eq!(NonRigidStrength::Tight.to_wire_u8(), 2);
        assert_eq!(AlignResampleFilter::Lanczos4.to_wire_u8(), 0);
        assert_eq!(AlignResampleFilter::Cubic.to_wire_u8(), 1);
        assert_eq!(TopToneMatchMode::Off.to_wire_u8(), 0);
        assert_eq!(TopToneMatchMode::Auto.to_wire_u8(), 1);
        assert_eq!(TopToneMatchMode::Gentle.to_wire_u8(), 2);
        assert_eq!(TopToneMatchMode::Strong.to_wire_u8(), 3);
        assert_eq!(TopSharpenLevel::Off.to_wire_u8(), 0);
        assert_eq!(TopSharpenLevel::Light.to_wire_u8(), 1);
        assert_eq!(TopSharpenLevel::Medium.to_wire_u8(), 2);
        assert_eq!(TopSharpenLevel::Strong.to_wire_u8(), 3);
        assert_eq!(MaskExpandLevel::Compact.to_wire_u8(), 0);
        assert_eq!(MaskExpandLevel::Standard.to_wire_u8(), 1);
        assert_eq!(MaskExpandLevel::Wide.to_wire_u8(), 2);
        assert_eq!(MaskCoverageMode::TextOnly.to_wire_u8(), 0);
        assert_eq!(MaskCoverageMode::PlainBubble.to_wire_u8(), 1);

        let legacy = RemakeConfig {
            roma_warp_mode: RomaWarpMode::SmoothNonRigid,
            roma_nonrigid_strength: NonRigidStrength::Tight,
            align_resample_filter: AlignResampleFilter::Cubic,
            top_tone_match: TopToneMatchMode::Strong,
            top_sharpen: TopSharpenLevel::Medium,
            mask_expand: MaskExpandLevel::Wide,
            mask_coverage: MaskCoverageMode::PlainBubble,
            ..Default::default()
        };
        let v2 = ConfigV2::from_legacy(&legacy);
        let roundtrip = v2.to_legacy();
        assert_eq!(roundtrip.roma_warp_mode, RomaWarpMode::SmoothNonRigid);
        assert_eq!(roundtrip.roma_nonrigid_strength, NonRigidStrength::Tight);
        assert_eq!(roundtrip.align_resample_filter, AlignResampleFilter::Cubic);
        assert_eq!(roundtrip.top_tone_match, TopToneMatchMode::Strong);
        assert_eq!(roundtrip.top_sharpen, TopSharpenLevel::Medium);
        assert_eq!(roundtrip.mask_expand, MaskExpandLevel::Wide);
        assert_eq!(roundtrip.mask_coverage, MaskCoverageMode::PlainBubble);

        // Old settings JSON missing new fields deserializes cleanly to defaults.
        let old_legacy: RemakeConfig = serde_json::from_str("{}").expect("old legacy json");
        assert_eq!(old_legacy.roma_warp_mode, RomaWarpMode::Auto);
        assert_eq!(old_legacy.roma_nonrigid_strength, NonRigidStrength::Balanced);
        assert_eq!(old_legacy.align_resample_filter, AlignResampleFilter::Lanczos4);
        assert_eq!(old_legacy.top_tone_match, TopToneMatchMode::Off);
        assert_eq!(old_legacy.top_sharpen, TopSharpenLevel::Off);
        assert_eq!(old_legacy.mask_expand, MaskExpandLevel::Standard);
        assert_eq!(old_legacy.mask_coverage, MaskCoverageMode::TextOnly);

        let old_v2: ConfigV2 = serde_json::from_str(r#"{"version":2}"#).expect("old v2 json");
        assert_eq!(old_v2.align.roma_warp_mode, RomaWarpMode::Auto);
        assert_eq!(old_v2.align.roma_nonrigid_strength, NonRigidStrength::Balanced);
        assert_eq!(old_v2.align.align_resample_filter, AlignResampleFilter::Lanczos4);
        assert_eq!(old_v2.align.top_tone_match, TopToneMatchMode::Off);
        assert_eq!(old_v2.align.top_sharpen, TopSharpenLevel::Off);
        assert_eq!(old_v2.mask.mask_expand, MaskExpandLevel::Standard);
        assert_eq!(old_v2.mask.mask_coverage, MaskCoverageMode::TextOnly);
    }
}
