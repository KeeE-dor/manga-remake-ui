//! Koharu / RoMa 版面推理 Python 子进程管理器与 `KHL1` 二进制帧协议实现。
//!
//! Rust 主进程通过标准输入/输出管道与常驻的 `scripts/koharu_layout.py` 通信，
//! 并使用独立线程读取 `stderr`，将 `@KHL_LOG ` 前缀的 JSON 行转发至 `tracing` 日志系统。
//!
//! `KHL1` 请求/响应帧布局（小端序 `u32`）：
//!
//! ```text
//! 请求帧:
//!   [w: u32][h: u32][flags: u32]
//!   (可选，当 FLAG_NATIVE_TOP 置位时)     [tw: u32][th: u32]
//!   (可选，当 FLAG_ALIGN_OPTIONS 置位时)  [warp, nonrigid, resample, tone, sharpen, expand, coverage, 0] (8 bytes)
//!   base_rgb (w * h * 3 bytes)
//!   top_rgb  (tw * th * 3 bytes)
//!   base_prior (w * h bytes)
//!   (可选，当 FLAG_NATIVE_TOP_PRIOR 置位时) top_prior (tw * th bytes)
//!
//! 响应帧:
//!   [magic: b"KHL1"][cuda: u32][count0: u32][count1: u32] (16 bytes)
//!   out_top_rgb (w * h * 3 bytes)
//!   mask        (w * h bytes)
//!   text        (w * h bytes)
//! ```

use crate::config::{
    AlignResampleFilter, MaskCoverageMode, MaskExpandLevel, NonRigidStrength, RomaWarpMode,
    TopSharpenLevel, TopToneMatchMode,
};
use image::{GrayImage, RgbImage};
use std::{
    collections::{HashMap, VecDeque},
    ffi::OsString,
    io::{self, BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex, OnceLock,
    },
    thread,
    time::{Duration, Instant},
};
const STDERR_TAIL_LIMIT: usize = 40;
const STDERR_ERROR_LINES: usize = 8;
const PREFLIGHT_TIMEOUT: Duration = Duration::from_secs(30);
const HEALTH_CHECK_TIMEOUT: Duration = Duration::from_secs(90);
const INFERENCE_TIMEOUT: Duration = Duration::from_secs(300);
const POLL_INTERVAL: Duration = Duration::from_millis(50);
const MAX_INPUT_PIXELS: u64 = 100_000_000;
const FLAG_ROMA: u32 = 1 << 0;
const FLAG_ALIGN_ONLY: u32 = 1 << 1;
const FLAG_NATIVE_TOP: u32 = 1 << 2;
const FLAG_ALIGN_OPTIONS: u32 = 1 << 3;
const FLAG_NATIVE_TOP_PRIOR: u32 = 1 << 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LayoutRunOptions {
    pub roma: bool,
    pub align_only: bool,
    pub warp_mode: RomaWarpMode,
    pub nonrigid_strength: NonRigidStrength,
    pub resample_filter: AlignResampleFilter,
    pub tone_match: TopToneMatchMode,
    pub sharpen_level: TopSharpenLevel,
    pub mask_expand: MaskExpandLevel,
    pub mask_coverage: MaskCoverageMode,
}

type StderrTail = Arc<Mutex<VecDeque<String>>>;

fn push_stderr_line(tail: &StderrTail, line: String) {
    if let Ok(mut buf) = tail.lock() {
        while buf.len() >= STDERR_TAIL_LIMIT {
            buf.pop_front();
        }
        buf.push_back(line);
    }
}

fn format_stderr_tail(tail: &StderrTail, max_lines: usize) -> String {
    let Ok(buf) = tail.lock() else {
        return String::new();
    };
    let start = buf.len().saturating_sub(max_lines);
    let lines: Vec<&str> = buf
        .iter()
        .skip(start)
        .map(|s| s.trim_end())
        .filter(|s| !s.is_empty())
        .collect();
    lines.join("\n")
}

const KHL_LOG_PREFIX: &str = "@KHL_LOG ";

fn emit_python_structured_log(level: &str, event: &str, fields: &str) {
    match level {
        "error" => tracing::error!(target: "manga_core::koharu_py", event = %event, fields = %fields, "koharu_py"),
        "warn" | "warning" => tracing::warn!(target: "manga_core::koharu_py", event = %event, fields = %fields, "koharu_py"),
        "debug" => tracing::debug!(target: "manga_core::koharu_py", event = %event, fields = %fields, "koharu_py"),
        "trace" => tracing::trace!(target: "manga_core::koharu_py", event = %event, fields = %fields, "koharu_py"),
        _ => tracing::info!(target: "manga_core::koharu_py", event = %event, fields = %fields, "koharu_py"),
    }
}

/// 解析 Python 子进程的一行 `stderr` 输出。
///
/// - 若以 `@KHL_LOG ` 开头，则作为结构化 JSON 日志直接转发到 `tracing`，不会写入报错尾部缓存 `tail`；
/// - 否则压入有界环形缓存 `tail`（最多保留 [`STDERR_TAIL_LIMIT`] 行），并在包含异常关键词时提升为 `warn`。
fn forward_python_stderr_line(line: &str, tail: &StderrTail) {
    if let Some(json_str) = line.strip_prefix(KHL_LOG_PREFIX) {
        if let Ok(serde_json::Value::Object(mut map)) = serde_json::from_str(json_str) {
            let level = map
                .remove("level")
                .and_then(|v| v.as_str().map(str::to_ascii_lowercase))
                .unwrap_or_else(|| "info".to_string());
            let event = map
                .remove("event")
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_else(|| "py_event".to_string());
            let fields = serde_json::Value::Object(map).to_string();
            emit_python_structured_log(&level, &event, &fields);
            return;
        }
        tracing::debug!(target: "manga_core::koharu_py", raw = %line, "unparsed_khl_log");
        return;
    }

    push_stderr_line(tail, line.to_string());
    let is_warn = line.contains("Traceback")
        || line.contains("Error")
        || line.contains("Exception")
        || line.contains("Warning");
    if is_warn {
        tracing::warn!(target: "manga_core::koharu_py", stderr = %line, "python_stderr");
    } else {
        tracing::debug!(target: "manga_core::koharu_py", stderr = %line, "python_stderr");
    }
}

fn with_stderr_context(err: io::Error, tail: &StderrTail) -> io::Error {
    let snippet = format_stderr_tail(tail, STDERR_ERROR_LINES);
    if snippet.is_empty() {
        err
    } else {
        io::Error::new(err.kind(), format!("{err}\n[Python stderr]\n{snippet}"))
    }
}

/// 常驻 Python 版面推理子进程句柄。
///
/// 实现了 [`Drop`] 语义：析构时自动调用 `shutdown()` 依次关闭 `stdin`/`stdout` 管道、
/// 强制终止子进程并 `wait()` 回收，最后 `join()` `stderr` 读取线程，避免残留僵尸进程或句柄泄露。
pub struct Worker {
    child: Child,
    use_gpu: bool,
    stderr_tail: StderrTail,
    stderr_thread: Option<thread::JoinHandle<()>>,
    stdin: Option<ChildStdin>,
    stdout: Option<ChildStdout>,
}
impl Worker {
    /// 幂等地关闭子进程与关联管道，并回收 `stderr` 转发线程。
    fn shutdown(&mut self) {
        tracing::debug!(use_gpu = self.use_gpu, "koharu_worker_shutdown");
        drop(self.stdin.take());
        drop(self.stdout.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(h) = self.stderr_thread.take() {
            let _ = h.join();
        }
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.shutdown();
    }
}
pub struct Detection {
    pub top: RgbImage,
    pub mask: GrayImage,
    pub text: GrayImage,
    pub cuda: bool,
    pub counts: [u32; 2],
}
fn push_unique_file(out: &mut Vec<PathBuf>, path: PathBuf) {
    if path.is_file() && !out.iter().any(|p| p == &path) {
        out.push(path);
    }
}

fn bundled_python_candidates(app_root: Option<&Path>) -> Vec<PathBuf> {
    let Some(root) = app_root else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for rel in [
        "python/python.exe",
        "venv/Scripts/python.exe",
        "python/bin/python3",
        "venv/bin/python",
    ] {
        push_unique_file(&mut out, root.join(rel));
    }
    out
}

fn path_starts_with(path: &Path, prefix: &Path) -> bool {
    #[cfg(windows)]
    {
        let mut path_components = path.components();
        for prefix_comp in prefix.components() {
            let Some(path_comp) = path_components.next() else {
                return false;
            };
            let eq = path_comp
                .as_os_str()
                .to_string_lossy()
                .eq_ignore_ascii_case(&prefix_comp.as_os_str().to_string_lossy());
            if !eq {
                return false;
            }
        }
        true
    }
    #[cfg(not(windows))]
    {
        path.starts_with(prefix)
    }
}

fn is_bundled_python_in(python: &Path, app_root: &Path) -> bool {
    path_starts_with(python, &app_root.join("python"))
        || path_starts_with(python, &app_root.join("venv"))
}

fn is_bundled_python(python: &Path) -> bool {
    crate::paths::app_root_dir().is_some_and(|root| is_bundled_python_in(python, &root))
}

/// 为 Python 子进程配置隔离的运行环境，避免宿主环境变量污染便携运行时。
///
/// - 对所有解释器：禁用用户级 `site-packages`（`PYTHONNOUSERSITE=1`）、强制 UTF-8 编码，
///   并移除 `PYTHONHOME` / `PYTHONPATH`；
/// - 若位于 `<app_root>/python` 或 `<app_root>/venv` 内（便携包模式）：额外清除
///   `CONDA_PREFIX` / `CONDA_DEFAULT_ENV` / `VIRTUAL_ENV`，并在 Windows 上将 `PATH`
///   严格收敛为内置 Python DLL 目录与系统目录，确保脱离宿主环境可稳定启动。
fn configure_python_command_with_root(cmd: &mut Command, python: &Path, app_root: Option<&Path>) {
    cmd.env("PYTHONNOUSERSITE", "1")
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH");
    let bundled = app_root.is_some_and(|root| is_bundled_python_in(python, root));
    if !bundled {
        return;
    }
    cmd.env_remove("CONDA_PREFIX")
        .env_remove("CONDA_DEFAULT_ENV")
        .env_remove("VIRTUAL_ENV");
    #[cfg(windows)]
    if let Some(py_dir) = python.parent() {
        let mut dirs = vec![py_dir.to_path_buf(), py_dir.join("Scripts")];
        let lib_bin = py_dir.join("Library").join("bin");
        if lib_bin.is_dir() {
            dirs.push(lib_bin);
        }
        let system_root = std::env::var_os("SystemRoot")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        dirs.push(system_root.join("System32"));
        dirs.push(system_root);
        let mut path = OsString::new();
        for dir in &dirs {
            if !path.is_empty() {
                path.push(";");
            }
            path.push(dir.as_os_str());
        }
        cmd.env("PATH", path);
    }
}

fn configure_python_command(cmd: &mut Command, python: &Path) {
    let app_root = crate::paths::app_root_dir();
    configure_python_command_with_root(cmd, python, app_root.as_deref());
}

fn collect_conda_env_candidates(base_dir: &Path, env_name: &str, out: &mut Vec<PathBuf>) {
    for root in [Some(base_dir), base_dir.parent()].into_iter().flatten() {
        for rel in ["python.exe", "bin/python"] {
            push_unique_file(out, root.join("envs").join(env_name).join(rel));
        }
    }
}

fn macos_app_resources_dir(exe_dir: &Path) -> Option<PathBuf> {
    if exe_dir.file_name().is_some_and(|n| n == "MacOS") {
        if let Some(contents) = exe_dir
            .parent()
            .filter(|p| p.file_name().is_some_and(|n| n == "Contents"))
        {
            return Some(contents.join("Resources"));
        }
    }
    None
}

fn has_bundled_runtime_dir(root: &Path) -> bool {
    root.join("python").is_dir() || root.join("venv").is_dir()
}

fn push_unique_dir(out: &mut Vec<PathBuf>, dir: PathBuf) {
    if !out.iter().any(|r| r == &dir) {
        out.push(dir);
    }
}

fn resolve_layout_script_from_roots(exe_dir: Option<&Path>, cwd: Option<&Path>) -> Option<PathBuf> {
    let mut roots = Vec::new();
    let mut portable_locked = false;
    if let Some(exe_dir) = exe_dir {
        // Prefer standard macOS .app bundle location: Contents/MacOS -> Contents/Resources
        if let Some(res_dir) = macos_app_resources_dir(exe_dir) {
            portable_locked |= has_bundled_runtime_dir(&res_dir);
            roots.push(res_dir);
        }
        portable_locked |= has_bundled_runtime_dir(exe_dir);
        push_unique_dir(&mut roots, exe_dir.to_path_buf());
        if !portable_locked {
            for ancestor in exe_dir.ancestors().skip(1).take(4) {
                push_unique_dir(&mut roots, ancestor.to_path_buf());
            }
        }
    }
    if !portable_locked {
        if let Some(cwd) = cwd {
            push_unique_dir(&mut roots, cwd.to_path_buf());
            for ancestor in cwd.ancestors().skip(1).take(4) {
                push_unique_dir(&mut roots, ancestor.to_path_buf());
            }
        }
    }
    for root in roots {
        let candidate = root.join("scripts/koharu_layout.py");
        if candidate.is_file() {
            return Some(candidate.canonicalize().unwrap_or(candidate));
        }
    }
    None
}

fn resolve_layout_script() -> Result<PathBuf, String> {
    let exe_path = std::env::current_exe().ok();
    let exe_dir = exe_path.as_deref().and_then(|p| p.parent());
    let cwd = std::env::current_dir().ok();
    resolve_layout_script_from_roots(exe_dir, cwd.as_deref())
        .ok_or_else(|| "缺少 scripts/koharu_layout.py（已搜索程序目录与当前工作目录）".to_string())
}

fn resolve_python_candidates() -> io::Result<Vec<PathBuf>> {
    let app_root = crate::paths::app_root_dir();
    resolve_python_candidates_for_root(app_root.as_deref())
}

/// 按优先级收集候选 Python 解释器路径：
/// 1. 显式环境变量 `MANGA_LAYOUT_PYTHON`（若已设置且不存在则直接报错，不回退）；
/// 2. 应用根目录下的内置便携运行时（`python/`、`venv/`，一旦存在即严格锁定，绝不静默回退宿主）；
/// 3. 当前激活的 `CONDA_PREFIX` 与动态探测到的 `manga-env` conda 环境；
/// 4. 非 Windows 平台下的常见 venv、Homebrew 与系统路径；
/// 5. `PATH` 中的 `python3`/`python`/`python.exe`。
fn resolve_python_candidates_for_root(app_root: Option<&Path>) -> io::Result<Vec<PathBuf>> {
    let hint = if cfg!(windows) {
        "请设置环境变量 MANGA_LAYOUT_PYTHON 指向可用的 python.exe，或将运行时放置于程序目录的 python/ 或 venv/Scripts/ 下"
    } else {
        "请设置环境变量 MANGA_LAYOUT_PYTHON 指向可用的 python3，或创建 ~/manga-venv（推荐 ~/manga-venv/bin/python3）"
    };
    if let Some(env_py) = std::env::var_os("MANGA_LAYOUT_PYTHON").filter(|v| !v.is_empty()) {
        let path = PathBuf::from(env_py);
        if path.is_file() {
            return Ok(vec![path]);
        }
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "环境变量 MANGA_LAYOUT_PYTHON 指定的 Python 不存在: {}。{hint}",
                path.display()
            ),
        ));
    }

    // Portable runtime is strictly locked: if `<app_root>/python` (or `venv`) exists,
    // never silently fall back to host Conda/PATH interpreters when it is broken.
    let bundled = bundled_python_candidates(app_root);
    if !bundled.is_empty() {
        return Ok(bundled);
    }

    let mut candidates = Vec::new();

    if let Some(conda_prefix) = std::env::var_os("CONDA_PREFIX").filter(|v| !v.is_empty()) {
        let prefix = PathBuf::from(conda_prefix);
        for rel in ["python.exe", "bin/python"] {
            push_unique_file(&mut candidates, prefix.join(rel));
        }
    }

    // Dynamically discover conda `manga-env` next to CONDA_EXE, ~/.conda, or PATH python/conda roots
    // before falling back to generic base Python on PATH.
    if let Some(conda_exe) = std::env::var_os("CONDA_EXE").filter(|v| !v.is_empty()) {
        if let Some(dir) = PathBuf::from(conda_exe).parent() {
            collect_conda_env_candidates(dir, "manga-env", &mut candidates);
        }
    }
    for home_var in ["USERPROFILE", "HOME"] {
        if let Some(home) = std::env::var_os(home_var).filter(|v| !v.is_empty()) {
            collect_conda_env_candidates(&PathBuf::from(home).join(".conda"), "manga-env", &mut candidates);
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            collect_conda_env_candidates(&dir, "manga-env", &mut candidates);
        }
    }

    #[cfg(not(windows))]
    {
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            let home_dir = PathBuf::from(home);
            for rel in [
                "manga-venv/bin/python3",
                "manga-venv/bin/python",
                ".config/manga-remake-ui/venv/bin/python3",
                ".local/share/manga-remake-ui/venv/bin/python3",
                "Library/Application Support/manga-remake-ui/venv/bin/python3",
                ".pyenv/shims/python3",
                ".local/bin/python3",
            ] {
                push_unique_file(&mut candidates, home_dir.join(rel));
            }
            for base_rel in ["miniconda3", "anaconda3", "miniforge3", "mambaforge"] {
                let base = home_dir.join(base_rel);
                for py_rel in ["envs/manga-env/bin/python", "bin/python3"] {
                    push_unique_file(&mut candidates, base.join(py_rel));
                }
            }
        }
        for abs_base in [
            "/opt/homebrew/Caskroom/miniconda/base",
            "/opt/homebrew/Caskroom/miniforge/base",
        ] {
            let base = Path::new(abs_base);
            for py_rel in ["envs/manga-env/bin/python", "bin/python3"] {
                push_unique_file(&mut candidates, base.join(py_rel));
            }
        }
        for abs_py in ["/opt/homebrew/bin/python3", "/usr/local/bin/python3", "/opt/anaconda3/bin/python3"] {
            push_unique_file(&mut candidates, PathBuf::from(abs_py));
        }
    }

    if let Some(paths) = std::env::var_os("PATH") {
        let names: &[&str] = if cfg!(windows) {
            &["python.exe", "python"]
        } else {
            &["python3", "python"]
        };
        for dir in std::env::split_paths(&paths) {
            for name in names {
                push_unique_file(&mut candidates, dir.join(name));
            }
        }
    }

    if candidates.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("未找到可用的 Python 解释器（用于 Koharu/RoMa 布局推理）。{hint}"),
        ));
    }

    Ok(candidates)
}

fn format_dependency_preflight_error(
    python: &Path,
    exit_code: Option<i32>,
    stdout: &str,
    stderr: &str,
) -> String {
    let stderr_trim = stderr.trim();
    let stdout_trim = stdout.trim();
    let missing_line = stderr_trim
        .lines()
        .find(|line| line.starts_with("MISSING_DEPS:"));
    let detail = if let Some(line) = missing_line {
        let mods = line.trim_start_matches("MISSING_DEPS:").trim();
        format!("缺少依赖: {mods}")
    } else if !stderr_trim.is_empty() {
        let summary: Vec<&str> = stderr_trim.lines().take(4).collect();
        format!("错误摘要: {}", summary.join(" | "))
    } else if !stdout_trim.is_empty() {
        let summary: Vec<&str> = stdout_trim.lines().take(4).collect();
        format!("输出摘要: {}", summary.join(" | "))
    } else {
        format!("子进程异常退出（退出码: {:?}）", exit_code)
    };
    format!(
        "Python 依赖预检失败（当前解释器: {}）。{detail}。请设置环境变量 MANGA_LAYOUT_PYTHON 指向已安装 torch / rfdetr / safetensors / opencv-python 的 Python 解释器",
        python.display()
    )
}

fn preflight_python_dependencies_with_timeout(
    python: &Path,
    script: &Path,
    timeout: Duration,
) -> io::Result<()> {
    let mut cmd = Command::new(python);
    configure_python_command(&mut cmd, python);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let mut child = cmd
        .args(["-I", "-u"])
        .arg(script)
        .arg("--check-deps")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "执行 Python 依赖预检失败（当前解释器: {}）: {e}。请设置环境变量 MANGA_LAYOUT_PYTHON 指向已安装 torch / rfdetr / safetensors / opencv-python 的 Python 解释器",
                    python.display()
                ),
            )
        })?;
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = stdout_pipe {
            let _ = s.read_to_end(&mut buf);
        }
        buf
    });
    let stderr_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut s) = stderr_pipe {
            let _ = s.read_to_end(&mut buf);
        }
        buf
    });
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stdout_handle.join();
                    let _ = stderr_handle.join();
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!(
                            "Python 依赖预检超时（>{}s，当前解释器: {}）",
                            timeout.as_secs(),
                            python.display()
                        ),
                    ));
                }
                thread::sleep(POLL_INTERVAL);
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                return Err(e);
            }
        }
    };
    let stdout_bytes = stdout_handle.join().unwrap_or_default();
    let stderr_bytes = stderr_handle.join().unwrap_or_default();
    if !status.success() {
        let stdout = String::from_utf8_lossy(&stdout_bytes);
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        return Err(io::Error::other(format_dependency_preflight_error(
            python,
            status.code(),
            &stdout,
            &stderr,
        )));
    }
    Ok(())
}

/// Runs a non-invasive startup self-check for Koharu/RoMa weights, script, and Python deps.
pub fn check_environment_health() -> Result<PathBuf, String> {
    check_environment_health_with_dir(None)
}

fn select_python_interpreter(candidates: Vec<PathBuf>, script: &Path) -> io::Result<PathBuf> {
    let start = Instant::now();
    let total = candidates.len();
    let mut last_err = None;
    for candidate in candidates {
        let remaining = HEALTH_CHECK_TIMEOUT.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            tracing::warn!(
                candidates = total,
                timeout_s = HEALTH_CHECK_TIMEOUT.as_secs(),
                "python_interpreter_selection_timeout"
            );
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!(
                    "Python 环境体检超时（>{}s）",
                    HEALTH_CHECK_TIMEOUT.as_secs()
                ),
            ));
        }
        let budget = remaining.min(PREFLIGHT_TIMEOUT);
        let bundled = is_bundled_python(&candidate);
        match preflight_python_dependencies_with_timeout(&candidate, script, budget) {
            Ok(()) => {
                tracing::info!(
                    python = %candidate.display(),
                    bundled,
                    elapsed_ms = start.elapsed().as_millis() as u64,
                    "python_interpreter_selected"
                );
                return Ok(candidate);
            }
            Err(err) => {
                if bundled {
                    tracing::warn!(
                        python = %candidate.display(),
                        error = %err,
                        "bundled_python_preflight_failed"
                    );
                    last_err = Some(io::Error::new(
                        err.kind(),
                        format!(
                            "内置便携 Python 运行时损坏或缺少依赖（{}）: {err}",
                            candidate.display()
                        ),
                    ));
                } else {
                    tracing::debug!(
                        python = %candidate.display(),
                        error = %err,
                        "python_candidate_preflight_failed"
                    );
                    last_err = Some(err);
                }
            }
        }
    }
    tracing::warn!(candidates = total, "python_interpreter_not_found");
    Err(last_err.unwrap_or_else(|| io::Error::other("未找到通过依赖预检的 Python 解释器")))
}

/// 解释器探测缓存键：绑定脚本路径与关键环境变量（`MANGA_LAYOUT_PYTHON`、`CONDA_PREFIX`）。
///
/// 任一维度变化都会命中不同缓存槽；若缓存路径文件已不存在或在启动子进程时失败，
/// 调用方会自动移除旧条目并重新探测。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PythonCacheKey {
    script_path: PathBuf,
    manga_layout_python: Option<OsString>,
    conda_prefix: Option<OsString>,
}

impl PythonCacheKey {
    fn from_env(script_path: &Path) -> Self {
        Self {
            script_path: script_path.to_path_buf(),
            manga_layout_python: std::env::var_os("MANGA_LAYOUT_PYTHON"),
            conda_prefix: std::env::var_os("CONDA_PREFIX"),
        }
    }
}

fn python_interpreter_cache() -> &'static Mutex<HashMap<PythonCacheKey, PathBuf>> {
    static CACHE: OnceLock<Mutex<HashMap<PythonCacheKey, PathBuf>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lookup_cached_python(key: &PythonCacheKey) -> Option<PathBuf> {
    let mut guard = python_interpreter_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(path) = guard.get(key) {
        if path.is_file() {
            return Some(path.clone());
        }
        guard.remove(key);
    }
    None
}

fn store_cached_python(key: PythonCacheKey, python: PathBuf) {
    let mut guard = python_interpreter_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.insert(key, python);
}

fn remove_cached_python(key: &PythonCacheKey) {
    let mut guard = python_interpreter_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.remove(key);
}

#[cfg(test)]
fn clear_python_cache() {
    let mut guard = python_interpreter_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.clear();
}

fn refresh_python_cache(
    script: &Path,
    probe: impl FnOnce() -> io::Result<PathBuf>,
) -> io::Result<PathBuf> {
    let key = PythonCacheKey::from_env(script);
    match probe() {
        Ok(python) => {
            store_cached_python(key, python.clone());
            Ok(python)
        }
        Err(err) => {
            remove_cached_python(&key);
            Err(err)
        }
    }
}

/// Runs a non-invasive startup self-check using an optional explicit models directory.
pub fn check_environment_health_with_dir(user_models_dir: Option<&Path>) -> Result<PathBuf, String> {
    if crate::adapters::resolve_model_path("koharu.safetensors", user_models_dir).is_none() {
        return Err("缺少 models/koharu.safetensors".to_string());
    }
    if crate::adapters::resolve_model_path("roma.pt", user_models_dir).is_none() {
        return Err("缺少 models/roma.pt".to_string());
    }
    let script = resolve_layout_script()?;
    refresh_python_cache(&script, || {
        let candidates = resolve_python_candidates()?;
        select_python_interpreter(candidates, &script)
    })
    .map_err(|e| e.to_string())
}

fn spawn_worker_process(
    python: &Path,
    script: &Path,
    weights: &Path,
    roma_weights: Option<&Path>,
    use_gpu: bool,
) -> io::Result<Child> {
    let mut cmd = Command::new(python);
    configure_python_command(&mut cmd, python);
    cmd.env("MANGA_KOHARU_WEIGHTS", weights);
    if let Some(roma_path) = roma_weights {
        cmd.env("MANGA_ROMA_WEIGHTS", roma_path);
    }
    if let Some(models_dir) = weights.parent() {
        cmd.env("MANGA_MODELS_DIR", models_dir);
    }
    if !use_gpu {
        cmd.env("CUDA_VISIBLE_DEVICES", "-1")
            .env("MANGA_LAYOUT_FORCE_CPU", "1");
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let py_name = if cfg!(windows) {
        "python.exe"
    } else {
        "python3"
    };
    cmd.args(["-I", "-u"])
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "启动 Python 推理进程失败 ({}): {e}。请检查运行环境或通过环境变量 MANGA_LAYOUT_PYTHON 指定正确的 {py_name}",
                    python.display()
                ),
            )
        })
}

fn validate_dims_tuple(
    base_dims: (u32, u32),
    top_dims: (u32, u32),
    prior_dims: (u32, u32),
    require_same_top: bool,
) -> io::Result<()> {
    let (w, h) = base_dims;
    let (tw, th) = top_dims;
    let base_ok = w > 0 && h > 0 && (w as u64) * (h as u64) <= MAX_INPUT_PIXELS;
    let prior_ok = prior_dims == (w, h);
    let top_ok = tw > 0
        && th > 0
        && (tw as u64) * (th as u64) <= MAX_INPUT_PIXELS
        && (!require_same_top || (tw, th) == (w, h));
    if !base_ok || !prior_ok || !top_ok {
        return Err(io::Error::other("输入尺寸不兼容"));
    }
    Ok(())
}

fn validate_input_dimensions(base: &RgbImage, top: &RgbImage, prior: &GrayImage) -> io::Result<()> {
    validate_dims_tuple(base.dimensions(), top.dimensions(), prior.dimensions(), true)
}

fn validate_native_top_dimensions(
    base: &RgbImage,
    top: &RgbImage,
    prior: &GrayImage,
) -> io::Result<()> {
    validate_dims_tuple(base.dimensions(), top.dimensions(), prior.dimensions(), false)
}

fn validate_split_prior_dimensions(
    base: &RgbImage,
    top: &RgbImage,
    base_prior: &GrayImage,
    top_prior: Option<&GrayImage>,
) -> io::Result<()> {
    validate_native_top_dimensions(base, top, base_prior)?;
    if let Some(tp) = top_prior {
        if tp.dimensions() != top.dimensions() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "top_prior 尺寸 {:?} 与 top 尺寸 {:?} 不匹配",
                    tp.dimensions(),
                    top.dimensions()
                ),
            ));
        }
    }
    Ok(())
}

/// 编码 `KHL1` 请求帧头（小端序）。
///
/// 布局：`[w: u32][h: u32][flags: u32]` + 可选原生上层图尺寸 `[tw: u32][th: u32]`
/// + 可选 8 字节对齐/后处理选项（各枚举字节**必须与 `scripts/layout/protocol.py` 逐字节一致**）。
fn encode_request_header(
    base_dims: (u32, u32),
    top_dims: (u32, u32),
    opts: LayoutRunOptions,
    include_align_options: bool,
    has_native_top_prior: bool,
) -> Vec<u8> {
    let (w, h) = base_dims;
    let (tw, th) = top_dims;
    let send_native_dims = (tw, th) != (w, h);
    let mut flags = 0u32;
    if opts.roma {
        flags |= FLAG_ROMA;
    }
    if opts.align_only {
        flags |= FLAG_ALIGN_ONLY;
    }
    if send_native_dims {
        flags |= FLAG_NATIVE_TOP;
    }
    if include_align_options {
        flags |= FLAG_ALIGN_OPTIONS;
    }
    if has_native_top_prior {
        flags |= FLAG_NATIVE_TOP_PRIOR;
    }
    let cap = 12 + usize::from(send_native_dims) * 8 + usize::from(include_align_options) * 8;
    let mut buf = Vec::with_capacity(cap);
    for n in [w, h, flags] {
        buf.extend_from_slice(&n.to_le_bytes());
    }
    if send_native_dims {
        buf.extend_from_slice(&tw.to_le_bytes());
        buf.extend_from_slice(&th.to_le_bytes());
    }
    if include_align_options {
        buf.extend_from_slice(&[
            opts.warp_mode.to_wire_u8(),
            opts.nonrigid_strength.to_wire_u8(),
            opts.resample_filter.to_wire_u8(),
            opts.tone_match.to_wire_u8(),
            opts.sharpen_level.to_wire_u8(),
            opts.mask_expand.to_wire_u8(),
            opts.mask_coverage.to_wire_u8(),
            0,
        ]);
    }
    buf
}

fn write_khl_request<W: Write>(
    writer: &mut W,
    header: &[u8],
    base_raw: &[u8],
    top_raw: &[u8],
    prior_raw: &[u8],
    top_prior_raw: Option<&[u8]>,
) -> io::Result<()> {
    writer.write_all(header)?;
    writer.write_all(base_raw)?;
    writer.write_all(top_raw)?;
    writer.write_all(prior_raw)?;
    if let Some(tp_raw) = top_prior_raw {
        writer.write_all(tp_raw)?;
    }
    writer.flush()
}

/// 通过管道发送完整 `KHL1` 请求并阻塞读取 16 字节响应头及三张原始图像缓冲。
///
/// 响应头校验前 4 字节必须为 `b"KHL1"`，后 3 个小端 `u32` 依次为 `cuda` 标志与两个计数。
#[allow(clippy::too_many_arguments)]
fn exchange_khl_frame(
    input: &mut ChildStdin,
    output: &mut ChildStdout,
    header: &[u8],
    w: u32,
    h: u32,
    base_raw: &[u8],
    top_raw: &[u8],
    prior_raw: &[u8],
    top_prior_raw: Option<&[u8]>,
) -> io::Result<Detection> {
    write_khl_request(input, header, base_raw, top_raw, prior_raw, top_prior_raw)?;
    let mut resp_header = [0u8; 16];
    output.read_exact(&mut resp_header)?;
    if &resp_header[..4] != b"KHL1" {
        return Err(io::Error::other("模型进程协议错误"));
    }
    let field = |i: usize| u32::from_le_bytes(resp_header[i..i + 4].try_into().unwrap());
    let mut out_top = RgbImage::new(w, h);
    let mut mask = GrayImage::new(w, h);
    let mut text = GrayImage::new(w, h);
    output.read_exact(out_top.as_mut())?;
    output.read_exact(mask.as_mut())?;
    output.read_exact(text.as_mut())?;
    Ok(Detection {
        top: out_top,
        mask,
        text,
        cuda: field(4) > 0,
        counts: [field(8), field(12)],
    })
}

impl Worker {
    pub fn uses_gpu(&self) -> bool {
        self.use_gpu
    }

    pub fn start(use_gpu: bool) -> io::Result<Self> {
        Self::start_with_models_dir(use_gpu, None)
    }

    pub fn start_with_models_dir(use_gpu: bool, user_models_dir: Option<&Path>) -> io::Result<Self> {
        let weights = crate::adapters::resolve_model_path("koharu.safetensors", user_models_dir)
            .ok_or_else(|| io::Error::other("缺少 models/koharu.safetensors"))?;
        let roma_weights = crate::adapters::resolve_model_path("roma.pt", user_models_dir);
        let script = resolve_layout_script().map_err(io::Error::other)?;
        let cache_key = PythonCacheKey::from_env(&script);
        let (python, mut child) = if let Some(cached_python) = lookup_cached_python(&cache_key) {
            tracing::debug!(python = %cached_python.display(), "python_interpreter_cache_hit");
            match spawn_worker_process(
                &cached_python,
                &script,
                &weights,
                roma_weights.as_deref(),
                use_gpu,
            ) {
                Ok(child) => (cached_python, child),
                Err(err) => {
                    tracing::debug!(
                        python = %cached_python.display(),
                        error = %err,
                        "python_interpreter_cache_spawn_failed"
                    );
                    remove_cached_python(&cache_key);
                    let candidates = resolve_python_candidates()?;
                    let selected = select_python_interpreter(candidates, &script)?;
                    let child = spawn_worker_process(
                        &selected,
                        &script,
                        &weights,
                        roma_weights.as_deref(),
                        use_gpu,
                    )?;
                    store_cached_python(cache_key, selected.clone());
                    (selected, child)
                }
            }
        } else {
            let candidates = resolve_python_candidates()?;
            let selected = select_python_interpreter(candidates, &script)?;
            let child = spawn_worker_process(
                &selected,
                &script,
                &weights,
                roma_weights.as_deref(),
                use_gpu,
            )?;
            store_cached_python(cache_key, selected.clone());
            (selected, child)
        };
        let stderr_tail: StderrTail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL_LIMIT)));
        let stderr_thread = child.stderr.take().and_then(|stderr| {
            let tail_clone = Arc::clone(&stderr_tail);
            thread::Builder::new()
                .name("koharu-stderr".into())
                .spawn(move || {
                    for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                        forward_python_stderr_line(&line, &tail_clone);
                    }
                })
                .ok()
        });
        tracing::info!(
            python = %python.display(),
            use_gpu,
            weights = %weights.display(),
            "koharu_worker_started"
        );
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| io::Error::other("无法获取 Python stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("无法获取 Python stdout"))?;
        Ok(Self {
            child,
            use_gpu,
            stderr_tail,
            stderr_thread,
            stdin: Some(stdin),
            stdout: Some(stdout),
        })
    }
    pub fn run(
        &mut self,
        base: &RgbImage,
        top: &RgbImage,
        prior: &GrayImage,
        roma: bool,
    ) -> io::Result<Detection> {
        self.run_with_cancel(base, top, prior, roma, None)
    }

    pub fn run_with_cancel(
        &mut self,
        base: &RgbImage,
        top: &RgbImage,
        prior: &GrayImage,
        roma: bool,
        cancel: Option<&AtomicBool>,
    ) -> io::Result<Detection> {
        self.run_with_options(base, top, prior, roma, false, cancel)
    }

    pub fn run_with_options(
        &mut self,
        base: &RgbImage,
        top: &RgbImage,
        prior: &GrayImage,
        roma: bool,
        align_only: bool,
        cancel: Option<&AtomicBool>,
    ) -> io::Result<Detection> {
        validate_input_dimensions(base, top, prior)?;
        let opts = LayoutRunOptions {
            roma,
            align_only,
            ..Default::default()
        };
        self.run_with_native_top_options_and_split_prior(base, top, prior, None, opts, cancel)
    }

    pub fn run_with_native_top_and_options(
        &mut self,
        base: &RgbImage,
        top: &RgbImage,
        prior: &GrayImage,
        opts: LayoutRunOptions,
        cancel: Option<&AtomicBool>,
    ) -> io::Result<Detection> {
        self.run_with_native_top_options_and_split_prior(base, top, prior, None, opts, cancel)
    }

    pub fn run_with_native_top_options_and_split_prior(
        &mut self,
        base: &RgbImage,
        top: &RgbImage,
        base_prior: &GrayImage,
        top_prior: Option<&GrayImage>,
        options: LayoutRunOptions,
        cancel: Option<&AtomicBool>,
    ) -> io::Result<Detection> {
        validate_split_prior_dimensions(base, top, base_prior, top_prior)?;
        let header = encode_request_header(
            base.dimensions(),
            top.dimensions(),
            options,
            true,
            top_prior.is_some(),
        );
        self.run_encoded_frame(&header, base, top, base_prior, top_prior, cancel)
    }

    /// 在独立作用域线程中执行单帧 `KHL1` 收发，并在主线程按 [`POLL_INTERVAL`] 轮询取消与超时状态机：
    /// - 执行前若已取消，直接 `shutdown()` 并返回 `Interrupted`；
    /// - 运行中检测到 `cancel` 或超出 [`INFERENCE_TIMEOUT`] 时，先强杀并回收子进程以打断阻塞 IO，
    ///   再经由 `RunOutcome` 统一调用 `shutdown()` 清理管道与 `stderr` 线程；
    /// - 若子进程意外断开或发生 IO 错误，会附加最近 `stderr` 尾部片段以便定位根因。
    fn run_encoded_frame(
        &mut self,
        header: &[u8],
        base: &RgbImage,
        top: &RgbImage,
        prior: &GrayImage,
        top_prior: Option<&GrayImage>,
        cancel: Option<&AtomicBool>,
    ) -> io::Result<Detection> {
        if self.stdin.is_none() || self.stdout.is_none() {
            return Err(with_stderr_context(
                io::Error::other("模型进程已关闭"),
                &self.stderr_tail,
            ));
        }
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            tracing::warn!(elapsed_ms = 0u64, "koharu_inference_cancelled");
            self.shutdown();
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Koharu 推理已取消",
            ));
        }

        enum RunOutcome {
            Ok(Detection),
            IoErr(io::Error),
            Cancelled,
            TimedOut,
            Disconnected,
        }

        let (w, h) = base.dimensions();
        let outcome = {
            let Worker {
                child,
                stdin,
                stdout,
                ..
            } = self;
            let input = stdin.as_mut().expect("stdin checked above");
            let output = stdout.as_mut().expect("stdout checked above");
            let base_raw = base.as_raw();
            let top_raw = top.as_raw();
            let prior_raw = prior.as_raw();
            let top_prior_raw = top_prior.map(|tp| tp.as_raw().as_slice());

            thread::scope(|s| {
                let (tx, rx) = mpsc::channel::<io::Result<Detection>>();
                s.spawn(move || {
                    let res = exchange_khl_frame(
                        input,
                        output,
                        header,
                        w,
                        h,
                        base_raw,
                        top_raw,
                        prior_raw,
                        top_prior_raw,
                    );
                    let _ = tx.send(res);
                });

                let start = Instant::now();
                loop {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        tracing::warn!(
                            elapsed_ms = start.elapsed().as_millis() as u64,
                            "koharu_inference_cancelled"
                        );
                        let _ = child.kill();
                        let _ = child.wait();
                        return RunOutcome::Cancelled;
                    }
                    if start.elapsed() >= INFERENCE_TIMEOUT {
                        tracing::warn!(
                            timeout_s = INFERENCE_TIMEOUT.as_secs(),
                            "koharu_inference_timeout"
                        );
                        let _ = child.kill();
                        let _ = child.wait();
                        return RunOutcome::TimedOut;
                    }
                    match rx.recv_timeout(POLL_INTERVAL) {
                        Ok(Ok(det)) => return RunOutcome::Ok(det),
                        Ok(Err(e)) => return RunOutcome::IoErr(e),
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            return RunOutcome::Disconnected;
                        }
                    }
                }
            })
        };

        match outcome {
            RunOutcome::Ok(det) => Ok(det),
            RunOutcome::Cancelled => {
                self.shutdown();
                Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "Koharu 推理已取消",
                ))
            }
            RunOutcome::TimedOut => {
                self.shutdown();
                Err(with_stderr_context(
                    io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!("Koharu 推理超时（>{}s）", INFERENCE_TIMEOUT.as_secs()),
                    ),
                    &self.stderr_tail,
                ))
            }
            RunOutcome::IoErr(e) => {
                tracing::error!(error = %e, "koharu_inference_io_error");
                self.shutdown();
                Err(with_stderr_context(e, &self.stderr_tail))
            }
            RunOutcome::Disconnected => {
                tracing::error!("koharu_worker_unexpected_eof");
                self.shutdown();
                Err(with_stderr_context(
                    io::Error::new(io::ErrorKind::UnexpectedEof, "模型进程意外退出"),
                    &self.stderr_tail,
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        format_dependency_preflight_error, format_stderr_tail, push_stderr_line,
        with_stderr_context, StderrTail, STDERR_TAIL_LIMIT,
    };
    use std::collections::VecDeque;
    use std::io;
    use std::sync::{Arc, Mutex};
    use std::path::Path;

    #[test]
    fn formats_missing_dependencies_clearly_in_chinese() {
        let msg = format_dependency_preflight_error(
            Path::new("C:/Python311/python.exe"),
            Some(2),
            "",
            "MISSING_DEPS: torch, cv2 (opencv-python)\ntorch: ModuleNotFoundError: No module named 'torch'\n",
        );
        assert!(msg.contains("C:/Python311/python.exe"));
        assert!(msg.contains("缺少依赖: torch, cv2 (opencv-python)"));
        assert!(msg.contains("MANGA_LAYOUT_PYTHON"));
        assert!(msg.contains("torch / rfdetr / safetensors / opencv-python"));
    }

    #[test]
    fn formats_generic_stderr_or_exit_code_when_deps_line_absent() {
        let msg = format_dependency_preflight_error(
            Path::new("/usr/bin/python3"),
            Some(1),
            "",
            "ImportError: DLL load failed\nsecond line",
        );
        assert!(msg.contains("/usr/bin/python3"));
        assert!(msg.contains("ImportError: DLL load failed"));
        assert!(msg.contains("MANGA_LAYOUT_PYTHON"));

        let empty_msg = format_dependency_preflight_error(
            Path::new("python.exe"),
            Some(127),
            "",
            "",
        );
        assert!(empty_msg.contains("python.exe"));
        assert!(empty_msg.contains("127"));
        assert!(empty_msg.contains("MANGA_LAYOUT_PYTHON"));
    }

    #[test]
    fn stderr_tail_is_bounded_and_appended_to_io_errors() {
        let tail: StderrTail = Arc::new(Mutex::new(VecDeque::new()));
        for i in 0..(STDERR_TAIL_LIMIT + 10) {
            push_stderr_line(&tail, format!("line {i}"));
        }
        assert_eq!(tail.lock().unwrap().len(), STDERR_TAIL_LIMIT);

        let snippet = format_stderr_tail(&tail, 3);
        assert_eq!(snippet, "line 47\nline 48\nline 49");

        let enriched = with_stderr_context(
            io::Error::new(io::ErrorKind::UnexpectedEof, "failed to fill whole buffer"),
            &tail,
        );
        assert_eq!(enriched.kind(), io::ErrorKind::UnexpectedEof);
        let msg = enriched.to_string();
        assert!(msg.contains("failed to fill whole buffer"));
        assert!(msg.contains("[Python stderr]"));
        assert!(msg.contains("line 49"));
        assert!(!msg.contains("line 0"));

        let empty_tail: StderrTail = Arc::new(Mutex::new(VecDeque::new()));
        let plain = with_stderr_context(
            io::Error::new(io::ErrorKind::UnexpectedEof, "eof"),
            &empty_tail,
        );
        assert_eq!(plain.to_string(), "eof");
    }

    #[test]
    fn resolves_layout_script_in_macos_app_resources_first() {
        let base = std::env::temp_dir().join(format!(
            "manga_layout_resolve_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let macos_dir = base.join("manga-remake-ui.app/Contents/MacOS");
        let res_script = base.join("manga-remake-ui.app/Contents/Resources/scripts/koharu_layout.py");
        let legacy_script = macos_dir.join("scripts/koharu_layout.py");
        std::fs::create_dir_all(res_script.parent().unwrap()).unwrap();
        std::fs::create_dir_all(legacy_script.parent().unwrap()).unwrap();
        std::fs::write(&res_script, "# resources").unwrap();
        std::fs::write(&legacy_script, "# legacy").unwrap();

        let resolved = super::resolve_layout_script_from_roots(Some(&macos_dir), None)
            .expect("must resolve script");
        let expected = res_script.canonicalize().unwrap_or(res_script);
        assert_eq!(resolved, expected);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn rejects_zero_and_mismatched_dimensions() {
        use image::{GrayImage, RgbImage};
        for (w, h) in [(0, 0), (0, 8), (8, 0)] {
            let err = super::validate_input_dimensions(
                &RgbImage::new(w, h),
                &RgbImage::new(w, h),
                &GrayImage::new(w, h),
            )
            .unwrap_err();
            assert!(err.to_string().contains("输入尺寸不兼容"));
        }
        assert!(super::validate_input_dimensions(
            &RgbImage::new(4, 4),
            &RgbImage::new(4, 5),
            &GrayImage::new(4, 4),
        )
        .is_err());
        assert!(super::validate_input_dimensions(
            &RgbImage::new(4, 4),
            &RgbImage::new(4, 4),
            &GrayImage::new(4, 4),
        )
        .is_ok());
    }

    #[test]
    fn native_top_validation_allows_mismatched_top_and_checks_limits() {
        use image::{GrayImage, RgbImage};
        assert!(super::validate_native_top_dimensions(
            &RgbImage::new(16, 24),
            &RgbImage::new(8, 12),
            &GrayImage::new(16, 24),
        )
        .is_ok());
        assert!(super::validate_native_top_dimensions(
            &RgbImage::new(16, 24),
            &RgbImage::new(0, 12),
            &GrayImage::new(16, 24),
        )
        .is_err());
        assert!(super::validate_native_top_dimensions(
            &RgbImage::new(16, 24),
            &RgbImage::new(8, 12),
            &GrayImage::new(16, 20),
        )
        .is_err());
        assert!(super::validate_dims_tuple((10_001, 10_000), (8, 8), (10_001, 10_000), false).is_err());
        assert!(super::validate_dims_tuple((8, 8), (10_001, 10_000), (8, 8), false).is_err());
        assert!(super::validate_dims_tuple((10_000, 10_000), (5_000, 5_000), (10_000, 10_000), false).is_ok());
    }

    #[test]
    fn khl1_request_header_encodes_legacy_same_dim_and_native_top_options() {
        use crate::config::{
            AlignResampleFilter, MaskCoverageMode, MaskExpandLevel, NonRigidStrength,
            RomaWarpMode, TopSharpenLevel, TopToneMatchMode,
        };

        let opts = super::LayoutRunOptions {
            roma: true,
            align_only: true,
            warp_mode: RomaWarpMode::SmoothNonRigid,
            nonrigid_strength: NonRigidStrength::Tight,
            resample_filter: AlignResampleFilter::Cubic,
            tone_match: TopToneMatchMode::Strong,
            sharpen_level: TopSharpenLevel::Medium,
            mask_expand: MaskExpandLevel::Wide,
            mask_coverage: MaskCoverageMode::PlainBubble,
        };

        // Legacy frame (no align options, same dims): 12 bytes
        let legacy = super::encode_request_header((800, 1200), (800, 1200), opts, false, false);
        assert_eq!(legacy.len(), 12);
        assert_eq!(u32::from_le_bytes(legacy[0..4].try_into().unwrap()), 800);
        assert_eq!(u32::from_le_bytes(legacy[4..8].try_into().unwrap()), 1200);
        assert_eq!(u32::from_le_bytes(legacy[8..12].try_into().unwrap()), 0b0011);

        // Extended frame, same top dims: FLAG_ALIGN_OPTIONS (8) set, FLAG_NATIVE_TOP (4) clear -> 20 bytes
        let same_ext = super::encode_request_header((800, 1200), (800, 1200), opts, true, false);
        assert_eq!(same_ext.len(), 20);
        assert_eq!(u32::from_le_bytes(same_ext[8..12].try_into().unwrap()), 0b1011);
        assert_eq!(&same_ext[12..20], &[3, 2, 1, 3, 2, 2, 1, 0]);

        // Extended frame, native top dims != base dims: both FLAG_NATIVE_TOP (4) and FLAG_ALIGN_OPTIONS (8) set -> 28 bytes
        let native_ext = super::encode_request_header((1600, 2400), (640, 960), opts, true, false);
        assert_eq!(native_ext.len(), 28);
        assert_eq!(u32::from_le_bytes(native_ext[0..4].try_into().unwrap()), 1600);
        assert_eq!(u32::from_le_bytes(native_ext[4..8].try_into().unwrap()), 2400);
        assert_eq!(u32::from_le_bytes(native_ext[8..12].try_into().unwrap()), 0b1111);
        assert_eq!(u32::from_le_bytes(native_ext[12..16].try_into().unwrap()), 640);
        assert_eq!(u32::from_le_bytes(native_ext[16..20].try_into().unwrap()), 960);
        assert_eq!(&native_ext[20..28], &[3, 2, 1, 3, 2, 2, 1, 0]);
    }

    #[test]
    fn khl1_split_prior_serializes_exact_wire_layout_for_diff_and_same_top_dims() {
        use crate::config::{
            AlignResampleFilter, MaskCoverageMode, MaskExpandLevel, NonRigidStrength,
            RomaWarpMode, TopSharpenLevel, TopToneMatchMode,
        };
        use image::{GrayImage, Luma, Rgb, RgbImage};

        let opts = super::LayoutRunOptions {
            roma: true,
            align_only: false,
            warp_mode: RomaWarpMode::PanelAffine,
            nonrigid_strength: NonRigidStrength::Balanced,
            resample_filter: AlignResampleFilter::Lanczos4,
            tone_match: TopToneMatchMode::Auto,
            sharpen_level: TopSharpenLevel::Light,
            mask_expand: MaskExpandLevel::Standard,
            mask_coverage: MaskCoverageMode::TextOnly,
        };
        let expected_opt_bytes = [2, 1, 0, 1, 1, 1, 0, 0];

        // Case 1: top dims != base dims -> FLAG_NATIVE_TOP (4) | FLAG_ALIGN_OPTIONS (8) | FLAG_NATIVE_TOP_PRIOR (16)
        let base = RgbImage::from_pixel(4, 3, Rgb([1, 2, 3]));
        let top = RgbImage::from_pixel(2, 2, Rgb([4, 5, 6]));
        let base_prior = GrayImage::from_pixel(4, 3, Luma([0xAA]));
        let top_prior = GrayImage::from_pixel(2, 2, Luma([0x55]));
        super::validate_split_prior_dimensions(&base, &top, &base_prior, Some(&top_prior))
            .expect("matching native top_prior must validate");

        let header = super::encode_request_header(base.dimensions(), top.dimensions(), opts, true, true);
        assert_eq!(header.len(), 28);
        assert_eq!(u32::from_le_bytes(header[0..4].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(header[4..8].try_into().unwrap()), 3);
        let flags = u32::from_le_bytes(header[8..12].try_into().unwrap());
        assert_eq!(flags, 1 | 4 | 8 | 16);
        assert_eq!(flags & 16, 16);
        assert_eq!(u32::from_le_bytes(header[12..16].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(header[16..20].try_into().unwrap()), 2);
        assert_eq!(&header[20..28], &expected_opt_bytes);

        let mut wire = Vec::new();
        super::write_khl_request(
            &mut wire,
            &header,
            base.as_raw(),
            top.as_raw(),
            base_prior.as_raw(),
            Some(top_prior.as_raw().as_slice()),
        )
        .unwrap();
        assert_eq!(wire.len(), 28 + 36 + 12 + 12 + 4);
        assert_eq!(&wire[0..28], header.as_slice());
        assert_eq!(&wire[28..64], base.as_raw().as_slice());
        assert_eq!(&wire[64..76], top.as_raw().as_slice());
        assert_eq!(&wire[76..88], base_prior.as_raw().as_slice());
        assert_eq!(&wire[88..92], top_prior.as_raw().as_slice());

        // Case 2: top dims == base dims -> FLAG_NATIVE_TOP clear, FLAG_NATIVE_TOP_PRIOR (16) set
        let same_top = RgbImage::from_pixel(4, 3, Rgb([7, 8, 9]));
        let same_top_prior = GrayImage::from_pixel(4, 3, Luma([0xCC]));
        super::validate_split_prior_dimensions(&base, &same_top, &base_prior, Some(&same_top_prior))
            .expect("matching same-dim top_prior must validate");

        let same_header =
            super::encode_request_header(base.dimensions(), same_top.dimensions(), opts, true, true);
        assert_eq!(same_header.len(), 20);
        let same_flags = u32::from_le_bytes(same_header[8..12].try_into().unwrap());
        assert_eq!(same_flags, 1 | 8 | 16);
        assert_eq!(same_flags & 4, 0);
        assert_eq!(same_flags & 16, 16);
        assert_eq!(&same_header[12..20], &expected_opt_bytes);

        let mut same_wire = Vec::new();
        super::write_khl_request(
            &mut same_wire,
            &same_header,
            base.as_raw(),
            same_top.as_raw(),
            base_prior.as_raw(),
            Some(same_top_prior.as_raw().as_slice()),
        )
        .unwrap();
        assert_eq!(same_wire.len(), 20 + 36 + 36 + 12 + 12);
        assert_eq!(&same_wire[0..20], same_header.as_slice());
        assert_eq!(&same_wire[20..56], base.as_raw().as_slice());
        assert_eq!(&same_wire[56..92], same_top.as_raw().as_slice());
        assert_eq!(&same_wire[92..104], base_prior.as_raw().as_slice());
        assert_eq!(&same_wire[104..116], same_top_prior.as_raw().as_slice());
    }

    #[test]
    fn split_prior_validation_rejects_mismatched_top_prior_with_invalid_input() {
        use image::{GrayImage, RgbImage};

        let base = RgbImage::new(16, 24);
        let top = RgbImage::new(8, 12);
        let base_prior = GrayImage::new(16, 24);

        let err_base_sized = super::validate_split_prior_dimensions(
            &base,
            &top,
            &base_prior,
            Some(&GrayImage::new(16, 24)),
        )
        .unwrap_err();
        assert_eq!(err_base_sized.kind(), io::ErrorKind::InvalidInput);

        let err_other_sized = super::validate_split_prior_dimensions(
            &base,
            &top,
            &base_prior,
            Some(&GrayImage::new(8, 10)),
        )
        .unwrap_err();
        assert_eq!(err_other_sized.kind(), io::ErrorKind::InvalidInput);

        let err_same_top_mismatch = super::validate_split_prior_dimensions(
            &base,
            &RgbImage::new(16, 24),
            &base_prior,
            Some(&GrayImage::new(8, 12)),
        )
        .unwrap_err();
        assert_eq!(err_same_top_mismatch.kind(), io::ErrorKind::InvalidInput);

        assert!(super::validate_split_prior_dimensions(
            &base,
            &top,
            &base_prior,
            Some(&GrayImage::new(8, 12)),
        )
        .is_ok());
        assert!(super::validate_split_prior_dimensions(&base, &top, &base_prior, None).is_ok());
    }

    #[test]
    fn forward_python_stderr_parses_khl_log_without_polluting_tail() {
        let tail: StderrTail = Arc::new(Mutex::new(VecDeque::new()));
        super::forward_python_stderr_line(
            r#"@KHL_LOG {"level":"info","event":"page_done","w":800,"h":1200}"#,
            &tail,
        );
        super::forward_python_stderr_line(
            r#"@KHL_LOG {"level":"warn","event":"roma_oom_downgrade","device":"cuda"}"#,
            &tail,
        );
        assert!(tail.lock().unwrap().is_empty());

        super::forward_python_stderr_line("Traceback (most recent call last):", &tail);
        super::forward_python_stderr_line("ValueError: bad input", &tail);
        assert_eq!(tail.lock().unwrap().len(), 2);
        let snippet = format_stderr_tail(&tail, 4);
        assert!(snippet.contains("Traceback"));
        assert!(snippet.contains("ValueError: bad input"));
    }

    #[test]
    fn python_cache_hits_invalidates_and_refreshes() {
        static CACHE_TEST_LOCK: Mutex<()> = Mutex::new(());
        let _guard = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        super::clear_python_cache();

        let base = std::env::temp_dir().join(format!(
            "manga_python_cache_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let script = base.join("koharu_layout.py");
        let py_a = base.join("python_a.exe");
        let py_b = base.join("python_b.exe");
        std::fs::write(&script, "# stub").unwrap();
        std::fs::write(&py_a, "stub_a").unwrap();
        std::fs::write(&py_b, "stub_b").unwrap();

        let key = super::PythonCacheKey::from_env(&script);
        assert_eq!(super::lookup_cached_python(&key), None);

        // Cache hit when file exists
        super::store_cached_python(key.clone(), py_a.clone());
        assert_eq!(super::lookup_cached_python(&key), Some(py_a.clone()));

        // Explicit health check refresh updates cache to new interpreter
        let refreshed = super::refresh_python_cache(&script, || Ok(py_b.clone())).unwrap();
        assert_eq!(refreshed, py_b);
        assert_eq!(super::lookup_cached_python(&key), Some(py_b.clone()));

        // Deleting cached interpreter invalidates entry on lookup
        std::fs::remove_file(&py_b).unwrap();
        assert_eq!(super::lookup_cached_python(&key), None);

        // Restore cache entry, then failing health check evicts it and never caches Err
        super::store_cached_python(key.clone(), py_a.clone());
        assert_eq!(super::lookup_cached_python(&key), Some(py_a.clone()));
        let err = super::refresh_python_cache(&script, || {
            Err(io::Error::other("preflight failed"))
        })
        .unwrap_err();
        assert!(err.to_string().contains("preflight failed"));
        assert_eq!(super::lookup_cached_python(&key), None);

        super::clear_python_cache();
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn configure_python_command_cleans_host_env_for_bundled_runtime() {
        use std::process::Command;

        let root = std::env::temp_dir().join(format!(
            "manga_cfg_py_bundled_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let py_dir = root.join("python");
        std::fs::create_dir_all(py_dir.join("Library").join("bin")).unwrap();
        let python = py_dir.join(if cfg!(windows) { "python.exe" } else { "python3" });
        std::fs::write(&python, b"stub").unwrap();

        let mut cmd = Command::new(&python);
        super::configure_python_command_with_root(&mut cmd, &python, Some(&root));
        let envs: Vec<(String, Option<std::ffi::OsString>)> = cmd
            .get_envs()
            .map(|(k, v)| (k.to_string_lossy().into_owned(), v.map(|v| v.to_os_string())))
            .collect();
        let get = |key: &str| {
            envs.iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.clone())
        };

        assert_eq!(get("PYTHONNOUSERSITE"), Some(Some("1".into())));
        assert_eq!(get("PYTHONUTF8"), Some(Some("1".into())));
        assert_eq!(get("PYTHONIOENCODING"), Some(Some("utf-8".into())));
        assert_eq!(get("PYTHONHOME"), Some(None));
        assert_eq!(get("PYTHONPATH"), Some(None));
        assert_eq!(get("CONDA_PREFIX"), Some(None));
        assert_eq!(get("CONDA_DEFAULT_ENV"), Some(None));
        assert_eq!(get("VIRTUAL_ENV"), Some(None));
        #[cfg(windows)]
        {
            let path = get("PATH")
                .flatten()
                .expect("bundled runtime must isolate PATH")
                .to_string_lossy()
                .into_owned();
            let entries: Vec<String> = path.split(';').map(|s| s.to_lowercase()).collect();
            let sys_root = std::env::var_os("SystemRoot")
                .filter(|v| !v.is_empty())
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows"));
            let expected = vec![
                py_dir.to_string_lossy().to_lowercase(),
                py_dir.join("Scripts").to_string_lossy().to_lowercase(),
                py_dir
                    .join("Library")
                    .join("bin")
                    .to_string_lossy()
                    .to_lowercase(),
                sys_root.join("System32").to_string_lossy().to_lowercase(),
                sys_root.to_string_lossy().to_lowercase(),
            ];
            assert_eq!(
                entries, expected,
                "bundled runtime PATH must contain only bundled and Windows system dirs: {path}"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn configure_python_command_keeps_host_env_for_external_runtime() {
        use std::process::Command;

        let root = std::env::temp_dir().join(format!(
            "manga_cfg_py_external_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let python = Path::new("C:/Anaconda/envs/manga-env/python.exe");

        let mut cmd = Command::new(python);
        super::configure_python_command_with_root(&mut cmd, python, Some(&root));
        let envs: Vec<(String, Option<std::ffi::OsString>)> = cmd
            .get_envs()
            .map(|(k, v)| (k.to_string_lossy().into_owned(), v.map(|v| v.to_os_string())))
            .collect();
        let get = |key: &str| {
            envs.iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.clone())
        };

        assert_eq!(get("PYTHONNOUSERSITE"), Some(Some("1".into())));
        assert_eq!(get("PYTHONPATH"), Some(None));
        assert_eq!(get("CONDA_PREFIX"), None, "external Conda env must stay intact");
        assert_eq!(get("PATH"), None, "external runtime PATH must stay untouched");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn bundled_runtime_locks_candidates_without_host_fallback() {
        let root = std::env::temp_dir().join(format!(
            "manga_bundled_py_lock_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("python")).unwrap();
        let exe = root
            .join("python")
            .join(if cfg!(windows) { "python.exe" } else { "python3" });
        std::fs::write(&exe, b"stub").unwrap();

        let prev = std::env::var_os("MANGA_LAYOUT_PYTHON");
        std::env::remove_var("MANGA_LAYOUT_PYTHON");
        let candidates = super::resolve_python_candidates_for_root(Some(&root)).unwrap();
        match prev {
            Some(v) => std::env::set_var("MANGA_LAYOUT_PYTHON", v),
            None => std::env::remove_var("MANGA_LAYOUT_PYTHON"),
        }

        assert_eq!(
            candidates,
            vec![exe],
            "bundled runtime must be the only candidate (no Conda/PATH fallback)"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(windows)]
    #[test]
    fn is_bundled_python_matches_case_insensitively_on_windows() {
        let app_root = Path::new(r"D:\Manga\manga-remake-ui");
        assert!(super::is_bundled_python_in(
            Path::new(r"d:\manga\MANGA-REMAKE-UI\python\python.exe"),
            app_root
        ));
        assert!(super::is_bundled_python_in(
            Path::new(r"D:/manga/manga-remake-ui/VENV/Scripts/python.exe"),
            app_root
        ));
        assert!(!super::is_bundled_python_in(
            Path::new(r"d:\other\python\python.exe"),
            app_root
        ));
    }

    #[test]
    fn portable_runtime_does_not_leak_script_lookup_to_ancestors_or_cwd() {
        let base = std::env::temp_dir().join(format!(
            "manga_portable_script_lock_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let app_root = base.join("release");
        let cwd_dir = base.join("external_cwd");
        let ancestor_script = base.join("scripts/koharu_layout.py");
        let cwd_script = cwd_dir.join("scripts/koharu_layout.py");
        let local_script = app_root.join("scripts/koharu_layout.py");
        std::fs::create_dir_all(app_root.join("python")).unwrap();
        std::fs::create_dir_all(ancestor_script.parent().unwrap()).unwrap();
        std::fs::create_dir_all(cwd_script.parent().unwrap()).unwrap();
        std::fs::write(&ancestor_script, "# ancestor").unwrap();
        std::fs::write(&cwd_script, "# cwd").unwrap();

        // Locked portable package without its own script must fail rather than leak external scripts.
        assert_eq!(
            super::resolve_layout_script_from_roots(Some(&app_root), Some(&cwd_dir)),
            None
        );

        // Once the portable package has its own script, it resolves that local file.
        std::fs::create_dir_all(local_script.parent().unwrap()).unwrap();
        std::fs::write(&local_script, "# local").unwrap();
        let expected = local_script.canonicalize().unwrap_or(local_script);
        assert_eq!(
            super::resolve_layout_script_from_roots(Some(&app_root), Some(&cwd_dir)),
            Some(expected)
        );

        // Dev mode (no bundled python/venv dir) still falls back to ancestor scripts.
        std::fs::remove_dir_all(app_root.join("python")).unwrap();
        std::fs::remove_file(app_root.join("scripts/koharu_layout.py")).unwrap();
        let expected_ancestor = ancestor_script.canonicalize().unwrap_or(ancestor_script);
        assert_eq!(
            super::resolve_layout_script_from_roots(Some(&app_root), Some(&cwd_dir)),
            Some(expected_ancestor)
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
