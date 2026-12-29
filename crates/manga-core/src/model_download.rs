//! 模型权重镜像下载、断点续传、原子替换与 SHA-256 校验模块。
//!
//! 所有下载均通过 `curl` 写入按镜像 URL 摘要隔离的 `.part` 临时文件，
//! 仅在完整校验预期 SHA-256 通过后才原子替换正式目标文件，避免半成品污染 `models/` 目录。

use crate::adapters::onnx::{
    expected_model_sha256, expected_model_size, resolve_model_path, sha256_file,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static DOWNLOAD_BAK_NONCE: AtomicU64 = AtomicU64::new(0);

pub const DEFAULT_REQUIRED_MODELS: &[&str] = &[
    "matcher_resnet50.onnx",
    "ctd.onnx",
    "xfeat_backbone.onnx",
    "xfeat_backbone.onnx.data",
    "koharu.safetensors",
    "roma.pt",
];

const GH_MIRRORS: &[&str] = &[
    "https://gh-proxy.com/",
    "https://ghproxy.net/",
    "https://mirror.ghproxy.com/",
];

const MODELS_RELEASE_BASE: &str =
    "https://github.com/KeeE-dor/manga-remake-ui/releases/download/models-v1";
const ROMA_RELEASE_URL: &str =
    "https://github.com/Parskatt/RoMaV2/releases/download/v2.0.1/romav2.0.1.pt";

fn is_safe_model_filename(filename: &str) -> bool {
    if filename.is_empty()
        || filename.contains('/')
        || filename.contains('\\')
        || filename.contains("..")
        || filename.contains('\0')
    {
        return false;
    }
    let mut comps = Path::new(filename).components();
    matches!(comps.next(), Some(std::path::Component::Normal(_))) && comps.next().is_none()
}

fn is_valid_http_url(url: &str) -> bool {
    let trimmed = url.trim();
    !trimmed.is_empty()
        && !trimmed.starts_with('-')
        && (trimmed.starts_with("http://") || trimmed.starts_with("https://"))
        && !trimmed.chars().any(char::is_whitespace)
}

/// 按优先级拼装模型下载候选 URL 列表：
/// 1. 若提供合法的 `base_url`（如 `MANGA_MODEL_BASE_URL`），始终排在首位；
/// 2. `koharu.safetensors` 依次尝试 `hf-mirror.com` 与 `huggingface.co`；
/// 3. 其余 GitHub Release 模型先依次尝试 [`GH_MIRRORS`] 代理前缀，最后直连官方 Release URL。
fn candidate_urls_for_model_with_base(filename: &str, base_url: Option<&str>) -> Vec<String> {
    let mut urls = Vec::new();
    if let Some(base) = base_url {
        let trimmed = base.trim().trim_end_matches('/');
        if is_valid_http_url(trimmed) {
            urls.push(format!("{trimmed}/{filename}"));
        }
    }
    match filename {
        "koharu.safetensors" => {
            urls.push(
                "https://hf-mirror.com/mayocream/koharu-layout-highres/resolve/main/model.safetensors"
                    .to_string(),
            );
            urls.push(
                "https://huggingface.co/mayocream/koharu-layout-highres/resolve/main/model.safetensors"
                    .to_string(),
            );
        }
        "roma.pt" => {
            for mirror in GH_MIRRORS {
                urls.push(format!("{mirror}{ROMA_RELEASE_URL}"));
            }
            urls.push(ROMA_RELEASE_URL.to_string());
        }
        "matcher_resnet50.onnx"
        | "ctd.onnx"
        | "xfeat_backbone.onnx"
        | "xfeat_backbone.onnx.data"
        | "dinov2_vits14.onnx" => {
            let direct = format!("{MODELS_RELEASE_BASE}/{filename}");
            for mirror in GH_MIRRORS {
                urls.push(format!("{mirror}{direct}"));
            }
            urls.push(direct);
        }
        _ => {}
    }
    urls
}

pub fn candidate_urls_for_model(filename: &str) -> Vec<String> {
    let env_base = std::env::var("MANGA_MODEL_BASE_URL").ok();
    candidate_urls_for_model_with_base(filename, env_base.as_deref())
}

pub fn default_models_dir() -> PathBuf {
    crate::paths::portable_models_dir()
}

fn is_writable_dir(dir: &Path) -> bool {
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(format!(".write_probe_{}", std::process::id()));
    if std::fs::write(&probe, b"").is_err() {
        return false;
    }
    let _ = std::fs::remove_file(&probe);
    true
}

/// Always resolves to the portable `<app_root>/models` directory; never falls back to AppData.
/// If the directory is not writable a structured warning is logged so the caller can surface errors.
pub fn writable_models_dir() -> PathBuf {
    let dir = crate::paths::portable_models_dir();
    if !is_writable_dir(&dir) {
        tracing::warn!(dir = %dir.display(), "portable_models_dir_not_writable");
    }
    dir
}

pub fn missing_models(filenames: &[&str], user_dir: Option<&Path>) -> Vec<String> {
    filenames
        .iter()
        .filter(|name| resolve_model_path(name, user_dir).is_none())
        .map(|name| (*name).to_string())
        .collect()
}

pub fn part_path_for_url(dest_dir: &Path, filename: &str, url: &str) -> PathBuf {
    let digest = crate::adapters::onnx::sha256_hex(url.as_bytes());
    dest_dir.join(format!("{filename}.{}.part", &digest[..12]))
}

/// 判断 `curl` 失败后是否应当删除对应的 `.part` 断点续传文件：
/// - 退出码 `33`（Range 不支持/越界）或 `22`（HTTP 错误，如 404/416）时立即删除；
/// - 现有 `.part` 长度已达到或超过预期大小时，认为文件已损坏或越界，删除重下；
/// - 其余网络超时/中断且体积小于预期大小时保留 `.part`，供下次运行断点续传。
fn should_remove_part_on_curl_failure(
    exit_code: Option<i32>,
    part_len: Option<u64>,
    expected_size: Option<u64>,
) -> bool {
    if matches!(exit_code, Some(33) | Some(22)) {
        return true;
    }
    if let (Some(len), Some(exp)) = (part_len, expected_size) {
        if len >= exp {
            return true;
        }
    }
    false
}

/// 通过“备份旧文件 -> 重命名新文件 -> 失败回滚 -> 删除备份”流程安全替换目标模型文件。
///
/// 目标文件不存在时直接 `rename`；若替换失败会尽量恢复旧备份并清理 `src`，避免丢失可用权重。
fn replace_file_atomically(src: &Path, dest: &Path) -> Result<(), String> {
    if !dest.exists() {
        return std::fs::rename(src, dest).map_err(|e| {
            let _ = std::fs::remove_file(src);
            format!("移动模型文件到 {} 失败: {e}", dest.display())
        });
    }
    let name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model");
    let nonce = DOWNLOAD_BAK_NONCE.fetch_add(1, Ordering::Relaxed);
    let backup = dest.with_file_name(format!(".{name}.{}.{nonce}.bak", std::process::id()));
    if backup.exists() {
        let _ = std::fs::remove_file(&backup);
    }
    std::fs::rename(dest, &backup).map_err(|e| {
        let _ = std::fs::remove_file(src);
        format!("备份现有模型文件 {} 失败: {e}", dest.display())
    })?;
    if let Err(e) = std::fs::rename(src, dest) {
        let _ = std::fs::rename(&backup, dest);
        let _ = std::fs::remove_file(src);
        return Err(format!("替换模型文件到 {} 失败: {e}", dest.display()));
    }
    let _ = std::fs::remove_file(&backup);
    Ok(())
}

fn run_curl_download(part_path: &Path, url: &str) -> std::io::Result<std::process::ExitStatus> {
    #[cfg(windows)]
    let mut cmd = {
        use std::os::windows::process::CommandExt;
        let mut c = Command::new("curl.exe");
        c.creation_flags(0x08000000); // CREATE_NO_WINDOW
        c
    };
    #[cfg(not(windows))]
    let mut cmd = Command::new("curl");

    cmd.args([
        "-fL",
        "--retry",
        "2",
        "--connect-timeout",
        "20",
        "--speed-limit",
        "10240",
        "--speed-time",
        "60",
        "--max-time",
        "1800",
        "--continue-at",
        "-",
        "-o",
    ])
    .arg(part_path)
    .arg("--")
    .arg(url)
    .status()
}

/// 遍历候选镜像下载指定模型并校验 SHA-256，校验通过后原子落盘并返回目标路径。
///
/// 流程：校验文件名安全性与已登记的预期哈希 -> 过滤非法 URL -> 逐镜像使用独立 `.part` 文件
/// 断点续传 -> 成功下载后校验 SHA-256（不匹配或读哈希失败立即删除该 `.part`）->
/// 原子替换正式文件并清理本次尝试产生的其他过期 `.part`。
pub fn download_model_verified(filename: &str, dest_dir: &Path) -> Result<PathBuf, String> {
    if !is_safe_model_filename(filename) {
        return Err(format!("非法的模型文件名: {filename}"));
    }
    let expected_sha = expected_model_sha256(filename)
        .ok_or_else(|| format!("未登记的模型 {filename}，无法校验 SHA-256"))?;
    let expected_size = expected_model_size(filename);
    let mut urls = candidate_urls_for_model(filename);
    urls.retain(|u| is_valid_http_url(u));
    if urls.is_empty() {
        return Err(format!("模型 {filename} 没有可用的下载地址"));
    }
    std::fs::create_dir_all(dest_dir)
        .map_err(|e| format!("无法创建模型目录 {}: {e}", dest_dir.display()))?;

    let dest = dest_dir.join(filename);
    let mut last_err = String::new();
    let mut attempted_parts: Vec<PathBuf> = Vec::new();
    let t0 = std::time::Instant::now();
    tracing::info!(model = filename, mirrors = urls.len(), "model_download_start");

    for url in &urls {
        let part_path = part_path_for_url(dest_dir, filename, url);
        if !attempted_parts.contains(&part_path) {
            attempted_parts.push(part_path.clone());
        }
        match run_curl_download(&part_path, url) {
            Ok(s) if s.success() => match sha256_file(&part_path) {
                Ok(actual_sha) if actual_sha.eq_ignore_ascii_case(&expected_sha) => {
                    replace_file_atomically(&part_path, &dest)?;
                    for stale in &attempted_parts {
                        if stale != &part_path {
                            let _ = std::fs::remove_file(stale);
                        }
                    }
                    tracing::info!(
                        model = filename,
                        url = %url,
                        elapsed_ms = t0.elapsed().as_millis() as u64,
                        "model_download_verified"
                    );
                    return Ok(dest);
                }
                Ok(actual_sha) => {
                    last_err = format!(
                        "{filename} SHA-256 校验不通过（实际 {actual_sha}，预期 {expected_sha}）"
                    );
                    tracing::warn!(
                        model = filename,
                        url = %url,
                        actual_sha = %actual_sha,
                        expected_sha = %expected_sha,
                        "model_download_sha256_mismatch"
                    );
                    let _ = std::fs::remove_file(&part_path);
                }
                Err(e) => {
                    last_err = format!("{filename} 读取哈希失败: {e}");
                    tracing::warn!(model = filename, url = %url, err = %e, "model_download_hash_read_failed");
                    let _ = std::fs::remove_file(&part_path);
                }
            },
            Ok(s) => {
                last_err = format!("{filename} 下载失败（curl 退出码: {s}，地址: {url}）");
                let part_len = std::fs::metadata(&part_path).ok().map(|m| m.len());
                let removed_part = should_remove_part_on_curl_failure(s.code(), part_len, expected_size);
                if removed_part {
                    let _ = std::fs::remove_file(&part_path);
                }
                tracing::warn!(
                    model = filename,
                    url = %url,
                    exit_code = ?s.code(),
                    removed_part,
                    "model_download_mirror_failed"
                );
            }
            Err(e) => {
                last_err = format!("启动 curl 失败: {e}");
                tracing::error!(model = filename, url = %url, err = %e, "model_download_curl_spawn_failed");
            }
        }
    }

    tracing::error!(
        model = filename,
        elapsed_ms = t0.elapsed().as_millis() as u64,
        err = %last_err,
        "model_download_all_mirrors_failed"
    );
    Err(if last_err.is_empty() {
        format!("{filename} 所有镜像下载失败")
    } else {
        last_err
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_candidate_urls_order_and_mirrors() {
        let koharu = candidate_urls_for_model("koharu.safetensors");
        let koharu_tail = &koharu[koharu.len() - 2..];
        assert_eq!(
            koharu_tail[0],
            "https://hf-mirror.com/mayocream/koharu-layout-highres/resolve/main/model.safetensors"
        );
        assert_eq!(
            koharu_tail[1],
            "https://huggingface.co/mayocream/koharu-layout-highres/resolve/main/model.safetensors"
        );

        let roma = candidate_urls_for_model("roma.pt");
        let roma_tail = &roma[roma.len() - 4..];
        assert!(roma_tail[0].starts_with("https://gh-proxy.com/"));
        assert!(roma_tail[1].starts_with("https://ghproxy.net/"));
        assert!(roma_tail[2].starts_with("https://mirror.ghproxy.com/"));
        assert_eq!(
            roma_tail[3],
            "https://github.com/Parskatt/RoMaV2/releases/download/v2.0.1/romav2.0.1.pt"
        );

        let resnet = candidate_urls_for_model("matcher_resnet50.onnx");
        let resnet_tail = &resnet[resnet.len() - 4..];
        assert!(resnet_tail[0].starts_with("https://gh-proxy.com/"));
        assert!(resnet_tail[1].starts_with("https://ghproxy.net/"));
        assert!(resnet_tail[2].starts_with("https://mirror.ghproxy.com/"));
        assert_eq!(
            resnet_tail[3],
            "https://github.com/KeeE-dor/manga-remake-ui/releases/download/models-v1/matcher_resnet50.onnx"
        );
    }

    #[test]
    fn test_missing_models_empty_dir() {
        let tmp = std::env::temp_dir().join(format!(
            "manga_missing_models_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let nonexistent = "__definitely_missing_model_for_test__.onnx";
        let missing = missing_models(&[nonexistent], Some(&tmp));
        let _ = std::fs::remove_dir_all(&tmp);
        assert_eq!(missing, vec![nonexistent.to_string()]);
    }

    #[test]
    fn test_models_dirs_are_locked_to_portable_root() {
        let expected = crate::paths::portable_models_dir();
        assert_eq!(default_models_dir(), expected);
        assert_eq!(writable_models_dir(), expected);
        assert!(expected.ends_with("models"));

        let tmp = std::env::temp_dir().join(format!(
            "manga_models_writable_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        assert!(is_writable_dir(&tmp));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_part_path_isolates_distinct_urls() {
        let dir = Path::new("models");
        let a = part_path_for_url(dir, "roma.pt", "https://mirror-a.example/roma.pt");
        let a2 = part_path_for_url(dir, "roma.pt", "https://mirror-a.example/roma.pt");
        let b = part_path_for_url(dir, "roma.pt", "https://mirror-b.example/roma.pt");
        assert_eq!(a, a2);
        assert_ne!(a, b);
        assert!(a.file_name().unwrap().to_string_lossy().ends_with(".part"));
    }

    #[test]
    fn test_should_remove_part_on_curl_failure() {
        // HTTP Range error (exit 33), HTTP error (exit 22 / 416), or len >= expected -> remove
        assert!(should_remove_part_on_curl_failure(Some(33), Some(100), Some(1000)));
        assert!(should_remove_part_on_curl_failure(Some(22), Some(100), Some(1000)));
        assert!(should_remove_part_on_curl_failure(Some(28), Some(1001), Some(1000)));
        assert!(should_remove_part_on_curl_failure(Some(56), Some(1000), Some(1000)));
        // Normal timeout/interruption with partial size < expected -> keep for resume
        assert!(!should_remove_part_on_curl_failure(Some(28), Some(500), Some(1000)));
        assert!(!should_remove_part_on_curl_failure(None, None, None));
    }

    #[test]
    fn test_url_scheme_and_filename_validation() {
        assert!(is_valid_http_url("https://mirror.example.com/models"));
        assert!(is_valid_http_url("http://127.0.0.1:8080/models"));
        assert!(!is_valid_http_url("--output=/tmp/pwn"));
        assert!(!is_valid_http_url("-K /etc/passwd"));
        assert!(!is_valid_http_url("file:///etc/passwd"));
        assert!(!is_valid_http_url("https://evil.example/a b"));
        assert!(!is_valid_http_url(""));

        let rejected = candidate_urls_for_model_with_base("ctd.onnx", Some("file:///tmp/evil"));
        assert!(!rejected.iter().any(|u| u.starts_with("file://")));
        let flag_rejected = candidate_urls_for_model_with_base("ctd.onnx", Some("--config=/tmp/c"));
        assert!(!flag_rejected.iter().any(|u| u.starts_with('-')));
        let accepted = candidate_urls_for_model_with_base("ctd.onnx", Some("https://cdn.example.com/"));
        assert_eq!(accepted[0], "https://cdn.example.com/ctd.onnx");

        let tmp = std::env::temp_dir().join(format!(
            "manga_dl_filename_test_{}",
            std::process::id()
        ));
        assert!(download_model_verified("../evil.onnx", &tmp).is_err());
        assert!(download_model_verified("sub/ctd.onnx", &tmp).is_err());
        assert!(download_model_verified("sub\\ctd.onnx", &tmp).is_err());
    }

    #[test]
    fn test_replace_file_atomically_overwrites_and_preserves_on_error() {
        let tmp = std::env::temp_dir().join(format!(
            "manga_dl_replace_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let dest = tmp.join("ctd.onnx");
        let src = tmp.join("ctd.onnx.part");
        std::fs::write(&dest, b"old-model").unwrap();
        std::fs::write(&src, b"new-model").unwrap();
        replace_file_atomically(&src, &dest).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"new-model");
        assert!(!src.exists());
        assert!(!tmp.join(format!(".ctd.onnx.{}.bak", std::process::id())).exists());

        // Missing src restores dest from backup
        let missing_src = tmp.join("missing.part");
        assert!(replace_file_atomically(&missing_src, &dest).is_err());
        assert_eq!(std::fs::read(&dest).unwrap(), b"new-model");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
