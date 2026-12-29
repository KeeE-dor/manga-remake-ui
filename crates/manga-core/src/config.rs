//! 漫画重嵌配置结构与跨语言协议枚举定义。
//!
//! 本模块中所有实现 `to_wire_u8` 的枚举（[`RomaWarpMode`] 至 [`MaskCoverageMode`]）
//! 直接参与 `KHL1` 二进制协议头编码，其判别值**必须与 `scripts/layout/protocol.py` 逐字节一致**。

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MatcherModel {
    Dinov2,
    ResNet50,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlignMode {
    Homography,
    Tps,
    DirectResize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SegmentModel {
    #[serde(alias = "ResNetUNet", alias = "ComicTextDetector")]
    HybridTextBubble,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlendMode {
    #[serde(alias = "Poisson")]
    SoftAlpha,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputMode {
    DirectImage,
    #[serde(alias = "PhotoshopCompat")]
    NativePsd,
    LayeredFolder,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputFormat {
    Png,
    Jpg,
    Webp,
}

/// RoMa 几何配准变换模式。
///
/// 线协议编号（`to_wire_u8`）**必须与 `scripts/layout/protocol.py` 逐字节一致**。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum RomaWarpMode {
    #[default]
    Auto = 0,
    GlobalHomography = 1,
    PanelAffine = 2,
    SmoothNonRigid = 3,
}

impl RomaWarpMode {
    /// 返回与 `scripts/layout/protocol.py` 严格一致的 1 字节协议编号。
    pub fn to_wire_u8(self) -> u8 {
        self as u8
    }
}

/// 非刚性形变平滑强度。
///
/// 线协议编号（`to_wire_u8`）**必须与 `scripts/layout/protocol.py` 逐字节一致**。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum NonRigidStrength {
    Gentle = 0,
    #[default]
    Balanced = 1,
    Tight = 2,
}

impl NonRigidStrength {
    /// 返回与 `scripts/layout/protocol.py` 严格一致的 1 字节协议编号。
    pub fn to_wire_u8(self) -> u8 {
        self as u8
    }
}

/// 对齐重采样插值核。
///
/// 线协议编号（`to_wire_u8`）**必须与 `scripts/layout/protocol.py` 逐字节一致**。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum AlignResampleFilter {
    #[default]
    Lanczos4 = 0,
    Cubic = 1,
}

impl AlignResampleFilter {
    /// 返回与 `scripts/layout/protocol.py` 严格一致的 1 字节协议编号。
    pub fn to_wire_u8(self) -> u8 {
        self as u8
    }
}

/// 上层图色调匹配强度。
///
/// 线协议编号（`to_wire_u8`）**必须与 `scripts/layout/protocol.py` 逐字节一致**。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum TopToneMatchMode {
    #[default]
    Off = 0,
    Auto = 1,
    Gentle = 2,
    Strong = 3,
}

impl TopToneMatchMode {
    /// 返回与 `scripts/layout/protocol.py` 严格一致的 1 字节协议编号。
    pub fn to_wire_u8(self) -> u8 {
        self as u8
    }
}

/// 上层图锐化等级。
///
/// 线协议编号（`to_wire_u8`）**必须与 `scripts/layout/protocol.py` 逐字节一致**。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum TopSharpenLevel {
    #[default]
    Off = 0,
    Light = 1,
    Medium = 2,
    Strong = 3,
}

impl TopSharpenLevel {
    /// 返回与 `scripts/layout/protocol.py` 严格一致的 1 字节协议编号。
    pub fn to_wire_u8(self) -> u8 {
        self as u8
    }
}

/// 文本/气泡蒙版外扩级别。
///
/// 线协议编号（`to_wire_u8`）**必须与 `scripts/layout/protocol.py` 逐字节一致**。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum MaskExpandLevel {
    Compact = 0,
    #[default]
    Standard = 1,
    Wide = 2,
}

impl MaskExpandLevel {
    /// 返回与 `scripts/layout/protocol.py` 严格一致的 1 字节协议编号。
    pub fn to_wire_u8(self) -> u8 {
        self as u8
    }
}

/// 蒙版覆盖范围策略（仅文字区域 vs 包含纯色气泡内部）。
///
/// 线协议编号（`to_wire_u8`）**必须与 `scripts/layout/protocol.py` 逐字节一致**。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[repr(u8)]
pub enum MaskCoverageMode {
    #[default]
    TextOnly = 0,
    PlainBubble = 1,
}

impl MaskCoverageMode {
    /// 返回与 `scripts/layout/protocol.py` 严格一致的 1 字节协议编号。
    pub fn to_wire_u8(self) -> u8 {
        self as u8
    }
}

/// 重嵌流水线总配置，支持通过 `#[serde(default)]` 向后兼容旧版配置文件。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RemakeConfig {
    /// 生肉（底图）根目录。
    pub match_to_dir: PathBuf,
    /// 汉化/上层图来源根目录。
    pub match_from_dir: PathBuf,
    /// 是否递归扫描上层图子目录。
    pub match_from_son: bool,
    /// 是否递归扫描底图子目录（缺省为 `true`）。
    #[serde(default = "default_match_to_son")]
    pub match_to_son: bool,
    /// 自动匹配的余弦相似度阈值，低于此值的边将被匈牙利算法排除。
    pub similar_threshold: f32,
    /// 是否使用匈牙利算法做全局一对一最优分配；为 `false` 时退回贪心匹配。
    pub use_hungarian_matching: bool,
    pub matcher_model: MatcherModel,
    /// 是否优先尝试 GPU 执行提供程序（Windows 为 DirectML，macOS 为 CoreML）。
    pub use_gpu_directml: bool,
    pub align_mode: AlignMode,
    pub segment_model: SegmentModel,
    /// 是否启用分块推理以降低高分辨率页面的显存峰值。
    pub tiled_inference: bool,
    /// 分块推理的单块边长（像素）。
    pub tile_size: u32,
    /// 相邻分块的重叠宽度（像素），用于减弱接缝。
    pub tile_overlap: u32,
    /// 是否启用 RoMa 稠密匹配精修。
    pub roma_refine: bool,
    /// 是否启用 Koharu Python 子进程进行版面与蒙版分析。
    pub koharu_layout: bool,


    /// 对齐平均绝对误差（MAE）人工复核阈值。
    pub align_review_mae_threshold: f32,
    pub blend_mode: BlendMode,
    pub output_mode: OutputMode,
    pub output_format: OutputFormat,
    /// JPEG 输出质量（1–100）。
    pub jpeg_quality: u8,
    /// 重命名阶段是否采用复制模式而非原地移动。
    pub rename_copy: bool,

    /// 是否允许覆盖已存在的重嵌输出文件。
    #[serde(default)]
    pub overwrite_existing_remake: bool,
    /// 手动模式：批处理仅执行对齐并生成空白蒙版，留待人工手绘。
    #[serde(default)]
    pub manual_mode: bool,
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
    #[serde(default)]
    pub mask_expand: MaskExpandLevel,
    #[serde(default)]
    pub mask_coverage: MaskCoverageMode,
}

fn default_match_to_son() -> bool {
    true
}

impl Default for RemakeConfig {
    fn default() -> Self {
        Self {
            match_to_dir: PathBuf::new(),
            match_from_dir: PathBuf::new(),
            match_from_son: true,
            match_to_son: true,
            similar_threshold: 0.75,
            use_hungarian_matching: true,
            matcher_model: MatcherModel::ResNet50,
            use_gpu_directml: cfg!(any(windows, target_os = "macos")),
            align_mode: AlignMode::DirectResize,
            segment_model: SegmentModel::HybridTextBubble,
            tiled_inference: false,
            tile_size: 1024,
            tile_overlap: 128,
            roma_refine: true,
            koharu_layout: true,

            align_review_mae_threshold: 28.0,
            blend_mode: BlendMode::SoftAlpha,
            output_mode: OutputMode::DirectImage,
            output_format: OutputFormat::Png,
            jpeg_quality: 95,
            rename_copy: false,
            overwrite_existing_remake: false,
            manual_mode: false,
            roma_warp_mode: RomaWarpMode::default(),
            roma_nonrigid_strength: NonRigidStrength::default(),
            align_resample_filter: AlignResampleFilter::default(),
            top_tone_match: TopToneMatchMode::default(),
            top_sharpen: TopSharpenLevel::default(),
            mask_expand: MaskExpandLevel::default(),
            mask_coverage: MaskCoverageMode::default(),
        }
    }
}
