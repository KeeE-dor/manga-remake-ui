//! `manga-core` 核心库，封装漫画重嵌（Remake）流水线的领域模型、端口抽象、应用编排与基础设施适配器。
//!
//! 顶层采用渐进式六边形架构与既有功能模块并存的边界划分：
//! - 六边形核心层：
//!   - [`domain`]：纯领域实体、错误码、算法 ID 与阶段枚举，不依赖 IO 或推理框架；
//!   - [`ports`]：特征提取、对齐、分割与导出等抽象端口 trait；
//!   - [`application`]：可断点续跑的批处理编排、有界流水线、指纹计算与渲染引擎；
//!   - [`adapters`]：ONNX 会话管理、特征缓存与导出器等外部基础设施实现。
//! - 既有/支撑模块：`align`、`blend`、`config`、`matcher`、`ort_session`、`psd_writer`、`rename`、
//!   `segment`、`split` 以及运行时支撑 `bootstrap`、`layout_worker`、`logging`、`model_download`、
//!   `paths`、`project`、`registration`。
//!
//! 根模块通过 `pub use` 重新导出常用类型与函数，便于上层 CLI / GUI 统一引用。

pub mod adapters;
pub mod align;
pub mod application;
pub mod blend;
pub mod bootstrap;
pub mod config;
pub mod domain;
pub mod matcher;
pub mod ort_session;
pub mod ports;
pub mod psd_writer;
pub mod rename;
pub mod segment;
pub mod split;

pub use application::{
    compute_algorithm_signature, compute_config_fingerprint, deserialize_persisted_job_record,
    execute_resumable_batch, filter_pages_for_resume, is_fatal_batch_error,
    load_persisted_job_record, page_plan_fingerprint_key, resolve_page_input_fingerprint,
    run_bounded_pipeline, run_serial_pipeline, save_persisted_job_record,
    select_failed_pages_for_retry, serialize_persisted_job_record, BatchExecutionReport,
    BatchLifecycleState, BatchProgress, PageResult, PersistedJobRecord, PersistedPageEntry,
    PipelineBudget, PipelinePageItem, PipelinePageResult, PipelineStats, ResumeSplit,
};
pub use adapters::{
    json_escape, resolve_layered_dir_base_image, CacheLookup, CacheMetrics,
    CachedFeatureExtractor, FeatureCacheConfig, FeatureCacheKey, FeatureCacheStore, ImageExporter,
    LayeredDirExporter, NativePsdExporter, TempPathGuard,
};
pub use align::{
    align_image, evaluate_homography_quality, evaluate_tps_quality, match_descriptors_mnn,
    AlignQualityCheck, AlignQualityThresholds, AlignReport, CorrespondenceProvider,
    CorrespondenceResult, ExtractorCorrespondenceProvider, HomographyAligner, KeypointExtractor,
    KeypointSet, TpsAligner, XFeatOnnxExtractor,
};
pub use config::{
    AlignMode, AlignResampleFilter, BlendMode, MaskCoverageMode, MaskExpandLevel, MatcherModel,
    NonRigidStrength, OutputFormat, OutputMode, RemakeConfig, RomaWarpMode, SegmentModel,
    TopSharpenLevel, TopToneMatchMode,
};
pub use domain::types::MatchSource;
pub use matcher::{
    assign_matches, compute_similarity_matrix, compute_similarity_matrix_with_diagnostics,
    greedy_match, hungarian_match, match_by_order, AssignmentOptions,
    AssignmentStrategy, MatchItem, MatchProgress, MatchStats,
    ResNet50FeatureExtractor,
};
pub use ort_session::{build_session, CoreError};
pub use psd_writer::{
    inspect_psd_bytes, write_layered_psd, write_layered_psd_with_preview, PsdInspectedLayer,
    PsdInspection,
};
pub use rename::{
    batch_rename, execute_rename_pages, preflight_rename_plan, RenameAction, RenameItem,
    RenamePreflightConflict, RenameReport,
};
pub use segment::{union_gray_masks, ComicTextDetectorOnnx, DualTextMasks};
pub use split::{
    compute_file_fingerprint, load_page_rgb, natural_cmp, scan_pages, scan_pages_with_options,
    CropRegion, PageRef, ReadingDirection, ScanOptions, ScanResult,
};
mod registration;

pub mod layout_worker;
pub mod logging;
pub mod model_download;
pub mod paths;
pub mod project;
