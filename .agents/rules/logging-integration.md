---
trigger: always_on
description: manga-remake 新功能日志接入规范（低耦合 tracing / Python @KHL_LOG）
---

## 新功能日志接入规范

1. **新功能必接日志**：新增功能、后台任务、渲染/对齐/分割/导出阶段、文件 IO/下载、状态机关键流转或重要用户交互时，必须同步接入项目现有低耦合日志系统：
   - **Rust（`manga-core` / `manga-gui`）**：统一使用 `tracing::error!`、`warn!`、`info!`、`debug!`、`trace!`。
   - **Python（`scripts/koharu_layout.py`）**：统一调用 `_log(level, event, **fields)` 输出 `@KHL_LOG <json>` 至 `sys.stderr`，严禁写入 `stdout`（避免破坏 `KHL1` 二进制协议）。
2. **严格保持低耦合**：
   - 业务模块只依赖 `tracing` 门面宏，禁止在业务代码中直接耦合 `manga_core::logging` 的文件写盘/轮转细节或私自引入新的日志依赖。
   - 非测试生产代码禁止新增裸 `eprintln!` / `println!`（明确面向 CLI 的标准输出除外）。
3. **结构化与高信噪比**：
   - 使用稳定的 `snake_case` 事件名与结构化键值对（优先附带 `job_id`、`row_idx`、`page_id`、`elapsed_ms`、`device`、`error` 等上下文），数值字段保持原生数字类型以便 `events.jsonl` 统计分析。
   - 所有降级、重试、拦截和失败路径必须记录 `warn` 或 `error` 及明确原因，不静默吞错。
4. **高频热路径零日志红线**：
   - 严禁在 UI 帧渲染（`Render`）、鼠标移动（`on_mouse_move`）、画笔涂抹（`paint_capsule` / 瓦片合成）或逐像素循环内部打日志；日志仅落在任务/阶段/单页级别。
5. **内容精简安全**：禁止打印密钥、完整文件内容或图像原始像素数据。
