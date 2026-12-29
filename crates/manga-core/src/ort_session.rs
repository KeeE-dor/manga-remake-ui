//! ONNX Runtime 会话构造与全局环境管理。
//!
//! 全进程共享同一个 [`ort::environment::Environment`] 单例，按平台优先构造
//! DirectML（Windows）或 CoreML（macOS）会话；GPU 初始化失败时记录告警并回退至 CPU。

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
    #[error("ONNX Runtime error: {0}")]
    Ort(String),
    #[error("invalid path or metadata: {0}")]
    InvalidInput(String),
}

/// 获取全局共享的 ONNX Runtime [`ort::environment::Environment`] 单例。
///
/// ORT 环境在进程生命周期内只能初始化一次，使用 `OnceLock` 缓存初始化结果；
/// 若首次初始化失败，后续调用会返回相同的错误消息拷贝。
pub(crate) fn shared_env() -> Result<Arc<ort::environment::Environment>, CoreError> {
    static ENV: OnceLock<Result<Arc<ort::environment::Environment>, String>> = OnceLock::new();
    let res = ENV.get_or_init(|| {
        let env = ort::init()
            .with_name("manga-remake")
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Arc::new(env))
    });
    match res {
        Ok(env) => Ok(Arc::clone(env)),
        Err(msg) => Err(CoreError::Ort(msg.clone())),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    DirectMl,
    CoreMl,
    Cpu,
}

/// 构建纯 CPU 推理会话，开启 `Level3` 图优化。
fn build_cpu_session(
    env: &Arc<ort::environment::Environment>,
    model_path: &Path,
) -> Result<Session, String> {
    Session::builder(env)
        .map_err(|e| e.to_string())
        .and_then(|b| {
            b.with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| e.to_string())
        })
        .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| e.to_string()))
}

/// 在 Windows 上尝试构建 DirectML GPU 会话；`error_on_failure()` 确保注册失败时立即报错而非隐式回退。
#[cfg(windows)]
fn try_gpu_session(
    env: &Arc<ort::environment::Environment>,
    model_path: &Path,
) -> Result<(Session, DeviceKind), String> {
    let dml = ort::ep::DirectML::default().build().error_on_failure();
    let session = Session::builder(env)
        .map_err(|e| e.to_string())
        .and_then(|b| {
            b.with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| e.to_string())
        })
        .and_then(|b| b.with_execution_providers([dml]).map_err(|e| e.to_string()))
        .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| e.to_string()))?;
    Ok((session, DeviceKind::DirectMl))
}

/// 在 macOS 上尝试构建 CoreML GPU 会话；`error_on_failure()` 确保注册失败时立即报错而非隐式回退。
#[cfg(target_os = "macos")]
fn try_gpu_session(
    env: &Arc<ort::environment::Environment>,
    model_path: &Path,
) -> Result<(Session, DeviceKind), String> {
    let coreml = ort::ep::CoreML::default().build().error_on_failure();
    let session = Session::builder(env)
        .map_err(|e| e.to_string())
        .and_then(|b| {
            b.with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| e.to_string())
        })
        .and_then(|b| {
            b.with_execution_providers([coreml])
                .map_err(|e| e.to_string())
        })
        .and_then(|mut b| b.commit_from_file(model_path).map_err(|e| e.to_string()))?;
    Ok((session, DeviceKind::CoreMl))
}

/// 按指定设备偏好创建 ONNX Runtime 会话，并返回实际落地的 [`DeviceKind`] 及可选降级告警。
///
/// 执行提供程序（EP）失败处理策略：
/// - `try_gpu_session` 内部通过 `error_on_failure()` 捕获 EP 注册或初始化失败；
/// - 当前实现忽略 `error_on_ep_failure` 参数，在 GPU 初始化失败时统一尝试回退到 CPU，
///   并通过返回值中的 `Some(warning)` 如实上报降级原因；仅当 CPU 回退也失败时返回 [`CoreError::Ort`]。
pub fn build_session_with_device(
    model_path: &Path,
    prefer_gpu: bool,
    error_on_ep_failure: bool,
) -> Result<(Session, DeviceKind, Option<String>), CoreError> {
    if !model_path.is_file() {
        return Err(CoreError::InvalidInput(format!(
            "ONNX model not found: {}",
            model_path.display()
        )));
    }

    let env = shared_env()?;
    let _ = error_on_ep_failure;
    let t0 = std::time::Instant::now();
    let model_name = model_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown");

    #[cfg(any(windows, target_os = "macos"))]
    if prefer_gpu {
        match try_gpu_session(&env, model_path) {
            Ok((session, kind)) => {
                tracing::info!(
                    model = model_name,
                    device = ?kind,
                    elapsed_ms = t0.elapsed().as_millis() as u64,
                    "ort_session_loaded"
                );
                return Ok((session, kind, None));
            }
            Err(gpu_err) => {
                let cpu_session = build_cpu_session(&env, model_path).map_err(|cpu_err| {
                    CoreError::Ort(format!("{gpu_err}; CPU fallback: {cpu_err}"))
                })?;
                let warn =
                    format!("请求 GPU 执行提供程序，但初始化失败 ({gpu_err})，已如实回退至 CPU");
                tracing::warn!(
                    model = model_name,
                    gpu_err = %gpu_err,
                    elapsed_ms = t0.elapsed().as_millis() as u64,
                    "ort_gpu_fallback_to_cpu"
                );
                return Ok((cpu_session, DeviceKind::Cpu, Some(warn)));
            }
        }
    }

    #[cfg(all(not(windows), not(target_os = "macos")))]
    let _ = prefer_gpu;

    let session = build_cpu_session(&env, model_path).map_err(CoreError::Ort)?;
    tracing::info!(
        model = model_name,
        device = ?DeviceKind::Cpu,
        elapsed_ms = t0.elapsed().as_millis() as u64,
        "ort_session_loaded"
    );
    Ok((session, DeviceKind::Cpu, None))
}

pub fn build_session(model_path: &Path, use_directml: bool) -> Result<Session, CoreError> {
    let (session, _, warning) = build_session_with_device(model_path, use_directml, false)?;
    if let Some(warn) = warning {
        tracing::warn!(model = %model_path.display(), warning = %warn, "ort_session_warning");
    }
    Ok(session)
}

