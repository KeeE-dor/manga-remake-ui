//! 异步双通道日志子系统（纯文本 `app.log` + 结构化 `events.jsonl`）。
//!
//! 业务线程仅通过有界通道以非阻塞 `try_send` 投递 [`LogRecord`]，所有磁盘写入与按大小轮转
//! 均在后台线程 `manga-log-writer` 中批量执行并 flush，避免 IO 抖动阻塞 UI 或推理流水线。

use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

const CHANNEL_CAPACITY: usize = 4096;
const DEFAULT_MAX_FILE_BYTES: u64 = 10 * 1024 * 1024;
const DEFAULT_MAX_ROTATED_FILES: usize = 4;

static MAX_LEVEL: AtomicU8 = AtomicU8::new(LogLevel::Info.to_u8());
static DROPPED_EVENTS: AtomicU64 = AtomicU64::new(0);
static LOG_DIR: OnceLock<Mutex<Option<PathBuf>>> = OnceLock::new();
static LOG_TX: OnceLock<Mutex<Option<SyncSender<LogCommand>>>> = OnceLock::new();

#[derive(Copy, Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LogLevel {
    Off,
    Error,
    Warn,
    #[default]
    Info,
    Debug,
    Trace,
}

impl LogLevel {
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "error" | "err" => Some(Self::Error),
            "warn" | "warning" => Some(Self::Warn),
            "info" => Some(Self::Info),
            "debug" => Some(Self::Debug),
            "trace" => Some(Self::Trace),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Error => "error",
            Self::Warn => "warn",
            Self::Info => "info",
            Self::Debug => "debug",
            Self::Trace => "trace",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Off => "关闭",
            Self::Error => "错误 (ERROR)",
            Self::Warn => "警告 (WARN)",
            Self::Info => "信息 (INFO)",
            Self::Debug => "调试 (DEBUG)",
            Self::Trace => "追踪 (TRACE)",
        }
    }

    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Error => 1,
            Self::Warn => 2,
            Self::Info => 3,
            Self::Debug => 4,
            Self::Trace => 5,
        }
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Off,
            1 => Self::Error,
            2 => Self::Warn,
            3 => Self::Info,
            4 => Self::Debug,
            5 => Self::Trace,
            _ => Self::Info,
        }
    }

    fn from_tracing_level(level: &Level) -> Self {
        match *level {
            Level::ERROR => Self::Error,
            Level::WARN => Self::Warn,
            Level::INFO => Self::Info,
            Level::DEBUG => Self::Debug,
            Level::TRACE => Self::Trace,
        }
    }

    fn padded_tag(self) -> &'static str {
        match self {
            Self::Off => "OFF  ",
            Self::Error => "ERROR",
            Self::Warn => "WARN ",
            Self::Info => "INFO ",
            Self::Debug => "DEBUG",
            Self::Trace => "TRACE",
        }
    }

    fn allows(self, level: &Level) -> bool {
        if self == Self::Off {
            return false;
        }
        Self::from_tracing_level(level).to_u8() <= self.to_u8()
    }
}

#[derive(Clone, Debug)]
pub struct LogConfig {
    pub log_dir: PathBuf,
    pub level: LogLevel,
    pub write_jsonl: bool,
    pub mirror_stderr: bool,
    pub max_file_bytes: u64,
    pub max_rotated_files: usize,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            log_dir: PathBuf::from("logs"),
            level: LogLevel::Info,
            write_jsonl: true,
            mirror_stderr: false,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_rotated_files: DEFAULT_MAX_ROTATED_FILES,
        }
    }
}

#[derive(Clone, Debug)]
enum FieldValue {
    Bool(bool),
    I64(i64),
    U64(u64),
    F64(f64),
    Str(String),
}

impl FieldValue {
    fn to_json(&self) -> serde_json::Value {
        match self {
            Self::Bool(v) => serde_json::Value::Bool(*v),
            Self::I64(v) => serde_json::Value::from(*v),
            Self::U64(v) => serde_json::Value::from(*v),
            Self::F64(v) => serde_json::Number::from_f64(*v)
                .map(serde_json::Value::Number)
                .unwrap_or_else(|| serde_json::Value::String(v.to_string())),
            Self::Str(s) => serde_json::Value::String(s.clone()),
        }
    }

    fn format_text(&self, out: &mut String) {
        match self {
            Self::Bool(v) => out.push_str(if *v { "true" } else { "false" }),
            Self::I64(v) => out.push_str(&v.to_string()),
            Self::U64(v) => out.push_str(&v.to_string()),
            Self::F64(v) => out.push_str(&v.to_string()),
            Self::Str(s) => {
                let needs_quote = s.is_empty()
                    || s.chars()
                        .any(|c| c.is_whitespace() || c == '"' || c == '=' || c == '\n' || c == '\r');
                if needs_quote {
                    out.push_str(&serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\"")));
                } else {
                    out.push_str(s);
                }
            }
        }
    }
}

#[derive(Default)]
struct FieldCollector {
    message: String,
    fields: Vec<(String, FieldValue)>,
}

impl FieldCollector {
    fn push_field(&mut self, name: &str, value: FieldValue) {
        if name == "message" {
            if let FieldValue::Str(s) = value {
                self.message = s;
            } else {
                let mut tmp = String::new();
                value.format_text(&mut tmp);
                self.message = tmp;
            }
            return;
        }
        self.fields.push((name.to_string(), value));
    }
}

impl Visit for FieldCollector {
    fn record_bool(&mut self, field: &Field, value: bool) {
        self.push_field(field.name(), FieldValue::Bool(value));
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.push_field(field.name(), FieldValue::I64(value));
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.push_field(field.name(), FieldValue::U64(value));
    }

    fn record_f64(&mut self, field: &Field, value: f64) {
        self.push_field(field.name(), FieldValue::F64(value));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.push_field(field.name(), FieldValue::Str(value.to_string()));
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.push_field(field.name(), FieldValue::Str(format!("{value:?}")));
    }
}

#[derive(Clone, Debug)]
struct LogRecord {
    ts_ms: u64,
    ts: String,
    level: LogLevel,
    thread: String,
    target: String,
    msg: String,
    fields: Vec<(String, FieldValue)>,
}

impl LogRecord {
    fn format_text_line(&self) -> String {
        let mut line = format!(
            "{} {} [{}] {}",
            self.ts,
            self.level.padded_tag(),
            self.thread,
            self.target
        );
        if !self.msg.is_empty() {
            line.push(' ');
            line.push_str(&self.msg);
        }
        for (k, v) in &self.fields {
            line.push(' ');
            line.push_str(k);
            line.push('=');
            v.format_text(&mut line);
        }
        line.push('\n');
        line
    }

    fn format_jsonl_line(&self) -> String {
        let mut map = serde_json::Map::with_capacity(self.fields.len());
        for (k, v) in &self.fields {
            map.insert(k.clone(), v.to_json());
        }
        let obj = serde_json::json!({
            "ts_ms": self.ts_ms,
            "ts": self.ts,
            "level": self.level.as_str(),
            "thread": self.thread,
            "target": self.target,
            "msg": self.msg,
            "fields": map,
        });
        let mut line = serde_json::to_string(&obj).unwrap_or_else(|_| "{}".to_string());
        line.push('\n');
        line
    }
}

enum LogCommand {
    Record(LogRecord),
    Flush(SyncSender<()>),
    Shutdown,
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as u32, d as u32)
}

fn format_utc_iso8601(ts_ms: u64) -> String {
    let total_secs = ts_ms / 1000;
    let millis = ts_ms % 1000;
    let days = (total_secs / 86_400) as i64;
    let sod = total_secs % 86_400;
    let hour = sod / 3600;
    let min = (sod % 3600) / 60;
    let sec = sod % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{millis:03}Z")
}

fn utc_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// 按文件大小触发滚动轮转的写入器，最多保留 `max_rotated` 个历史分片（`.1` 至 `.N`）。
///
/// 轮转时必须先 `take()` 并 `flush()` 丢弃当前文件句柄，再执行重命名，
/// 以满足 Windows 下打开中的文件无法重命名的限制。
struct RotatingFile {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    current_size: u64,
    max_bytes: u64,
    max_rotated: usize,
}

impl RotatingFile {
    fn open(path: PathBuf, max_bytes: u64, max_rotated: usize) -> Result<Self, String> {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| format!("打开日志文件失败 ({}): {e}", path.display()))?;
        let current_size = file.metadata().map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            path,
            writer: Some(BufWriter::new(file)),
            current_size,
            max_bytes,
            max_rotated,
        })
    }

    fn rotated_path(&self, index: usize) -> PathBuf {
        let mut s = self.path.as_os_str().to_os_string();
        s.push(format!(".{index}"));
        PathBuf::from(s)
    }

    fn rotate_if_needed(&mut self, incoming: u64) {
        if self.max_bytes == 0
            || self.current_size == 0
            || self.current_size.saturating_add(incoming) <= self.max_bytes
        {
            return;
        }
        // On Windows, the open handle must be dropped before renaming.
        if let Some(mut w) = self.writer.take() {
            let _ = w.flush();
        }
        if self.max_rotated > 0 {
            let oldest = self.rotated_path(self.max_rotated);
            if oldest.exists() {
                let _ = fs::remove_file(&oldest);
            }
            for idx in (1..self.max_rotated).rev() {
                let src = self.rotated_path(idx);
                let dst = self.rotated_path(idx + 1);
                if src.exists() {
                    let _ = fs::rename(&src, &dst);
                }
            }
            if self.path.exists() {
                let _ = fs::rename(&self.path, self.rotated_path(1));
            }
        } else if self.path.exists() {
            let _ = fs::remove_file(&self.path);
        }
        if let Ok(file) = OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&self.path)
        {
            self.writer = Some(BufWriter::new(file));
            self.current_size = 0;
        }
    }

    fn write_bytes(&mut self, data: &[u8]) {
        self.rotate_if_needed(data.len() as u64);
        if let Some(w) = self.writer.as_mut() {
            if w.write_all(data).is_ok() {
                self.current_size = self.current_size.saturating_add(data.len() as u64);
            }
        }
    }

    fn flush(&mut self) {
        if let Some(w) = self.writer.as_mut() {
            let _ = w.flush();
        }
    }
}

struct LogWriterState {
    text_file: RotatingFile,
    jsonl_file: Option<RotatingFile>,
    mirror_stderr: bool,
}

impl LogWriterState {
    fn open(cfg: &LogConfig) -> Result<Self, String> {
        let text_file = RotatingFile::open(
            cfg.log_dir.join("app.log"),
            cfg.max_file_bytes,
            cfg.max_rotated_files,
        )?;
        let jsonl_file = if cfg.write_jsonl {
            Some(RotatingFile::open(
                cfg.log_dir.join("events.jsonl"),
                cfg.max_file_bytes,
                cfg.max_rotated_files,
            )?)
        } else {
            None
        };
        Ok(Self {
            text_file,
            jsonl_file,
            mirror_stderr: cfg.mirror_stderr,
        })
    }

    fn write_record(&mut self, rec: &LogRecord) {
        let text_line = rec.format_text_line();
        self.text_file.write_bytes(text_line.as_bytes());
        if let Some(jf) = self.jsonl_file.as_mut() {
            let jsonl_line = rec.format_jsonl_line();
            jf.write_bytes(jsonl_line.as_bytes());
        }
        if self.mirror_stderr {
            let _ = std::io::stderr().write_all(text_line.as_bytes());
        }
        if rec.level == LogLevel::Error {
            self.flush();
        }
    }

    fn flush(&mut self) {
        self.text_file.flush();
        if let Some(jf) = self.jsonl_file.as_mut() {
            jf.flush();
        }
    }
}

fn run_writer_loop(mut state: LogWriterState, rx: mpsc::Receiver<LogCommand>) {
    while let Ok(first) = rx.recv() {
        let mut should_exit = handle_writer_cmd(&mut state, first);
        if !should_exit {
            while let Ok(next) = rx.try_recv() {
                if handle_writer_cmd(&mut state, next) {
                    should_exit = true;
                    break;
                }
            }
        }
        state.flush();
        if should_exit {
            break;
        }
    }
    state.flush();
}

fn handle_writer_cmd(state: &mut LogWriterState, cmd: LogCommand) -> bool {
    match cmd {
        LogCommand::Record(rec) => {
            state.write_record(&rec);
            false
        }
        LogCommand::Flush(ack) => {
            state.flush();
            let _ = ack.send(());
            false
        }
        LogCommand::Shutdown => true,
    }
}

pub struct AppLogSubscriber {
    tx: SyncSender<LogCommand>,
    local_level: Option<Arc<AtomicU8>>,
    local_dropped: Option<Arc<AtomicU64>>,
}

impl AppLogSubscriber {
    fn global(tx: SyncSender<LogCommand>) -> Self {
        Self {
            tx,
            local_level: None,
            local_dropped: None,
        }
    }

    #[cfg(test)]
    fn isolated(
        tx: SyncSender<LogCommand>,
        level: Arc<AtomicU8>,
        dropped: Arc<AtomicU64>,
    ) -> Self {
        Self {
            tx,
            local_level: Some(level),
            local_dropped: Some(dropped),
        }
    }

    fn level_filter(&self) -> LogLevel {
        let raw = match &self.local_level {
            Some(a) => a.load(Ordering::Relaxed),
            None => MAX_LEVEL.load(Ordering::Relaxed),
        };
        LogLevel::from_u8(raw)
    }

    fn swap_dropped(&self, val: u64) -> u64 {
        match &self.local_dropped {
            Some(a) => a.swap(val, Ordering::Relaxed),
            None => DROPPED_EVENTS.swap(val, Ordering::Relaxed),
        }
    }

    fn add_dropped(&self, delta: u64) {
        match &self.local_dropped {
            Some(a) => {
                a.fetch_add(delta, Ordering::Relaxed);
            }
            None => {
                DROPPED_EVENTS.fetch_add(delta, Ordering::Relaxed);
            }
        }
    }

    /// 通过有界通道非阻塞投递日志记录。
    ///
    /// - 队列满时使用 `try_send` 直接丢弃并原子累加 `dropped` 计数，绝不阻塞调用线程；
    /// - 队列恢复后，在下一次投递前会先尝试补发一条包含 `dropped` 数量的 `log_queue_dropped` 告警；
    ///   若补发再次遇满，则把计数值重新加回，避免丢失统计。
    fn try_emit_record(&self, rec: LogRecord) {
        let prev_dropped = self.swap_dropped(0);
        if prev_dropped > 0 {
            let warn_rec = LogRecord {
                ts_ms: rec.ts_ms,
                ts: rec.ts.clone(),
                level: LogLevel::Warn,
                thread: rec.thread.clone(),
                target: "manga_core::logging".to_string(),
                msg: "log_queue_dropped".to_string(),
                fields: vec![("dropped".to_string(), FieldValue::U64(prev_dropped))],
            };
            if let Err(TrySendError::Full(_)) = self.tx.try_send(LogCommand::Record(warn_rec)) {
                self.add_dropped(prev_dropped);
            }
        }
        if let Err(TrySendError::Full(_)) = self.tx.try_send(LogCommand::Record(rec)) {
            self.add_dropped(1);
        }
    }
}

impl Subscriber for AppLogSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        let max = self.level_filter();
        if !max.allows(metadata.level()) {
            return false;
        }
        let target = metadata.target();
        let is_app_target = target.starts_with("manga_core")
            || target.starts_with("manga_remake_ui")
            || target == "manga_panic";
        is_app_target
            || LogLevel::from_tracing_level(metadata.level()).to_u8() <= LogLevel::Warn.to_u8()
            || max == LogLevel::Trace
    }

    fn new_span(&self, _span: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, event: &Event<'_>) {
        if !self.enabled(event.metadata()) {
            return;
        }
        let mut collector = FieldCollector::default();
        event.record(&mut collector);
        let ts_ms = utc_now_ms();
        let ts = format_utc_iso8601(ts_ms);
        let thread = thread::current()
            .name()
            .unwrap_or("unnamed")
            .to_string();
        let rec = LogRecord {
            ts_ms,
            ts,
            level: LogLevel::from_tracing_level(event.metadata().level()),
            thread,
            target: event.metadata().target().to_string(),
            msg: collector.message,
            fields: collector.fields,
        };
        self.try_emit_record(rec);
    }

    fn enter(&self, _span: &Id) {}

    fn exit(&self, _span: &Id) {}
}

/// 日志系统生命周期守卫。
///
/// 析构时（`Drop`）若标记为全局实例，会先清空全局发送端 `LOG_TX`，
/// 随后向后台写入线程发送 [`LogCommand::Shutdown`] 并 `join()` 等待其完成最后一次 flush 退出。
pub struct LogGuard {
    tx: Option<SyncSender<LogCommand>>,
    handle: Option<JoinHandle<()>>,
    clear_global: bool,
}

impl Drop for LogGuard {
    fn drop(&mut self) {
        if self.clear_global {
            if let Some(lock) = LOG_TX.get() {
                if let Ok(mut guard) = lock.lock() {
                    *guard = None;
                }
            }
        }
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(LogCommand::Shutdown);
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn spawn_writer_thread(
    cfg: &LogConfig,
    capacity: usize,
) -> Result<(SyncSender<LogCommand>, JoinHandle<()>), String> {
    fs::create_dir_all(&cfg.log_dir)
        .map_err(|e| format!("创建日志目录失败 ({}): {e}", cfg.log_dir.display()))?;
    let state = LogWriterState::open(cfg)?;
    let (tx, rx) = mpsc::sync_channel::<LogCommand>(capacity);
    let handle = thread::Builder::new()
        .name("manga-log-writer".into())
        .spawn(move || run_writer_loop(state, rx))
        .map_err(|e| format!("启动日志后台线程失败: {e}"))?;
    Ok((tx, handle))
}

pub fn env_log_level_override() -> Option<LogLevel> {
    std::env::var("MANGA_LOG_LEVEL")
        .ok()
        .and_then(|v| LogLevel::parse_str(&v))
}

pub fn set_level(level: LogLevel) {
    MAX_LEVEL.store(level.to_u8(), Ordering::Relaxed);
}

pub fn current_level() -> LogLevel {
    LogLevel::from_u8(MAX_LEVEL.load(Ordering::Relaxed))
}

pub fn current_log_dir() -> Option<PathBuf> {
    LOG_DIR
        .get()
        .and_then(|m| m.lock().ok())
        .and_then(|g| g.clone())
}

pub fn flush_now() {
    let tx = LOG_TX
        .get()
        .and_then(|m| m.lock().ok())
        .and_then(|g| g.clone());
    let Some(tx) = tx else {
        return;
    };
    let (ack_tx, ack_rx) = mpsc::sync_channel::<()>(1);
    if tx.send(LogCommand::Flush(ack_tx)).is_ok() {
        let _ = match ack_rx.recv_timeout(Duration::from_secs(2)) {
            Ok(()) => Ok(()),
            Err(RecvTimeoutError::Timeout) | Err(RecvTimeoutError::Disconnected) => Err(()),
        };
    }
}

/// 初始化全局日志订阅器与后台写入线程。
///
/// 环境变量 `MANGA_LOG_LEVEL` 可覆盖配置中的默认日志等级。
/// 若全局 `tracing` 订阅器注册失败，会立即关闭并回收已启动的后台线程后返回错误。
pub fn init(cfg: LogConfig) -> Result<LogGuard, String> {
    let effective_level = env_log_level_override().unwrap_or(cfg.level);
    set_level(effective_level);

    let (tx, handle) = spawn_writer_thread(&cfg, CHANNEL_CAPACITY)?;
    let dir_slot = LOG_DIR.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = dir_slot.lock() {
        *guard = Some(cfg.log_dir.clone());
    }
    let tx_slot = LOG_TX.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = tx_slot.lock() {
        *guard = Some(tx.clone());
    }

    let subscriber = AppLogSubscriber::global(tx.clone());
    if let Err(err) = tracing::subscriber::set_global_default(subscriber) {
        let _ = tx.send(LogCommand::Shutdown);
        let _ = handle.join();
        return Err(format!("注册全局日志订阅器失败: {err}"));
    }

    Ok(LogGuard {
        tx: Some(tx),
        handle: Some(handle),
        clear_global: true,
    })
}

/// 安装 panic 钩子：在原有 hook 之前捕获线程名、源码位置、载荷与回溯，
/// 以 `target: "manga_panic"` 写入错误日志并调用 [`flush_now`] 尽力落盘后再转交旧钩子。
pub fn install_panic_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread_name = thread::current()
            .name()
            .unwrap_or("unnamed")
            .to_string();
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "<non-string panic payload>".to_string()
        };
        let location = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_else(|| "unknown".to_string());
        let bt = std::backtrace::Backtrace::capture();
        tracing::error!(
            target: "manga_panic",
            thread = %thread_name,
            location = %location,
            payload = %payload,
            backtrace = %bt,
            "thread panicked"
        );
        flush_now();
        prev(info);
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_log_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "manga_logging_{tag}_{}_{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp log dir");
        dir
    }

    fn flush_sender(tx: &SyncSender<LogCommand>) {
        let (ack_tx, ack_rx) = mpsc::sync_channel::<()>(1);
        tx.send(LogCommand::Flush(ack_tx)).expect("send flush");
        ack_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("flush ack");
    }

    #[test]
    fn test_format_and_dual_log_jsonl_output() {
        let dir = temp_log_dir("dual");
        let cfg = LogConfig {
            log_dir: dir.clone(),
            level: LogLevel::Info,
            write_jsonl: true,
            mirror_stderr: false,
            max_file_bytes: 1024 * 1024,
            max_rotated_files: 2,
        };
        let (tx, handle) = spawn_writer_thread(&cfg, 64).expect("spawn writer");
        let level = Arc::new(AtomicU8::new(LogLevel::Info.to_u8()));
        let dropped = Arc::new(AtomicU64::new(0));
        let sub = AppLogSubscriber::isolated(tx.clone(), level, dropped);

        tracing::subscriber::with_default(sub, || {
            tracing::info!(
                target: "manga_core::test",
                pages = 12u64,
                delta = -3i64,
                ratio = 0.75f64,
                ok = true,
                name = "page 01",
                "page_rendered"
            );
        });
        flush_sender(&tx);
        drop(LogGuard {
            tx: Some(tx),
            handle: Some(handle),
            clear_global: false,
        });

        let text = fs::read_to_string(dir.join("app.log")).expect("read app.log");
        assert!(text.contains("INFO "));
        assert!(text.contains("manga_core::test"));
        assert!(text.contains("page_rendered"));
        assert!(text.contains("pages=12"));

        let jsonl = fs::read_to_string(dir.join("events.jsonl")).expect("read events.jsonl");
        let line = jsonl.lines().next().expect("at least one jsonl line");
        let parsed: serde_json::Value = serde_json::from_str(line).expect("valid jsonl");
        assert_eq!(parsed["level"], "info");
        assert_eq!(parsed["target"], "manga_core::test");
        assert_eq!(parsed["msg"], "page_rendered");
        assert_eq!(parsed["fields"]["pages"], 12);
        assert_eq!(parsed["fields"]["delta"], -3);
        assert_eq!(parsed["fields"]["ok"], true);
        assert_eq!(parsed["fields"]["name"], "page 01");
        assert!(parsed["fields"]["ratio"].is_f64());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_runtime_level_filter_and_third_party_suppression() {
        let dir = temp_log_dir("filter");
        let cfg = LogConfig {
            log_dir: dir.clone(),
            level: LogLevel::Info,
            write_jsonl: true,
            ..LogConfig::default()
        };
        let (tx, handle) = spawn_writer_thread(&cfg, 64).expect("spawn writer");
        let level = Arc::new(AtomicU8::new(LogLevel::Info.to_u8()));
        let dropped = Arc::new(AtomicU64::new(0));
        let sub = AppLogSubscriber::isolated(tx.clone(), Arc::clone(&level), dropped);

        tracing::subscriber::with_default(sub, || {
            tracing::debug!(target: "manga_core::test", "hidden_debug");
            tracing::info!(target: "manga_core::test", "visible_app_info");
            tracing::info!(target: "third_party_crate", "suppressed_3p_info");
            tracing::warn!(target: "third_party_crate", "visible_3p_warn");

            level.store(LogLevel::Debug.to_u8(), Ordering::Relaxed);
            tracing::debug!(target: "manga_core::test", "visible_after_debug");
            tracing::debug!(target: "third_party_crate", "still_suppressed_3p_debug");

            level.store(LogLevel::Trace.to_u8(), Ordering::Relaxed);
            tracing::debug!(target: "third_party_crate", "visible_3p_at_trace");
        });
        flush_sender(&tx);
        drop(LogGuard {
            tx: Some(tx),
            handle: Some(handle),
            clear_global: false,
        });

        let text = fs::read_to_string(dir.join("app.log")).expect("read app.log");
        assert!(!text.contains("hidden_debug"));
        assert!(text.contains("visible_app_info"));
        assert!(!text.contains("suppressed_3p_info"));
        assert!(text.contains("visible_3p_warn"));
        assert!(text.contains("visible_after_debug"));
        assert!(!text.contains("still_suppressed_3p_debug"));
        assert!(text.contains("visible_3p_at_trace"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_size_based_rotation_and_retention_cap() {
        let dir = temp_log_dir("rotate");
        let cfg = LogConfig {
            log_dir: dir.clone(),
            level: LogLevel::Info,
            write_jsonl: false,
            mirror_stderr: false,
            max_file_bytes: 120,
            max_rotated_files: 2,
        };
        let (tx, handle) = spawn_writer_thread(&cfg, 128).expect("spawn writer");
        let level = Arc::new(AtomicU8::new(LogLevel::Info.to_u8()));
        let dropped = Arc::new(AtomicU64::new(0));
        let sub = AppLogSubscriber::isolated(tx.clone(), level, dropped);

        tracing::subscriber::with_default(sub, || {
            for idx in 0..12 {
                tracing::info!(
                    target: "manga_core::rotate",
                    idx,
                    payload = "0123456789abcdefghijklmnopqrstuvwxyz",
                    "rot_event"
                );
            }
        });
        flush_sender(&tx);
        drop(LogGuard {
            tx: Some(tx),
            handle: Some(handle),
            clear_global: false,
        });

        assert!(dir.join("app.log").is_file());
        assert!(dir.join("app.log.1").is_file());
        assert!(dir.join("app.log.2").is_file());
        assert!(!dir.join("app.log.3").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_queue_overflow_never_blocks_and_reports_dropped() {
        let dir = temp_log_dir("overflow");
        let cfg = LogConfig {
            log_dir: dir.clone(),
            level: LogLevel::Info,
            write_jsonl: false,
            mirror_stderr: false,
            max_file_bytes: 1024 * 1024,
            max_rotated_files: 1,
        };
        let state = LogWriterState::open(&cfg).expect("open writer state");
        let (tx, rx) = mpsc::sync_channel::<LogCommand>(2);
        let level = Arc::new(AtomicU8::new(LogLevel::Info.to_u8()));
        let dropped = Arc::new(AtomicU64::new(0));
        let sub = AppLogSubscriber::isolated(tx.clone(), level, Arc::clone(&dropped));

        // Fill capacity=2 plus 3 overflow events while nobody is reading rx -> must never block.
        tracing::subscriber::with_default(sub, || {
            for i in 0..5 {
                tracing::info!(target: "manga_core::overflow", i, "burst");
            }
            assert_eq!(dropped.load(Ordering::Relaxed), 3);

            // Start writer thread to drain the queue, then emit one more event to trigger dropped report.
            let handle = thread::spawn(move || run_writer_loop(state, rx));
            flush_sender(&tx);
            tracing::info!(target: "manga_core::overflow", "after_recovery");
            flush_sender(&tx);
            let _ = tx.send(LogCommand::Shutdown);
            handle.join().expect("join writer");
        });

        let text = fs::read_to_string(dir.join("app.log")).expect("read app.log");
        assert!(text.contains("log_queue_dropped"));
        assert!(text.contains("dropped=3"));
        assert!(text.contains("after_recovery"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_iso8601_utc_timestamp_known_epochs() {
        assert_eq!(format_utc_iso8601(0), "1970-01-01T00:00:00.000Z");
        // 2024-02-29T12:34:56.789Z (leap day)
        assert_eq!(
            format_utc_iso8601(1_709_210_096_789),
            "2024-02-29T12:34:56.789Z"
        );
        // 2026-12-27T00:00:00.000Z
        assert_eq!(
            format_utc_iso8601(1_798_329_600_000),
            "2026-12-27T00:00:00.000Z"
        );
    }
}
