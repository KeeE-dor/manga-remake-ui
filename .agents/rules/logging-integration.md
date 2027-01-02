
## 新功能日志接入规范

1. **新功能必接日志**：新增功能、后台任务、匹配/对齐/分割/导出阶段、文件 IO、配置/项目读写、状态机关键流转或重要用户交互时，必须同步接入项目现有低耦合结构化日志：
   - **应用与文件/流水线层**：使用 `manga_remake.storage.files.log(level, event, **fields)`。
   - **推理层（ONNX / 布局 / 设备探测）**：使用 `manga_remake.inference.logging.emit_inference_log(level, event, **fields)` 输出 `@INFER_LOG <json>` 至 `sys.stderr`，严禁向 `stdout` 打印杂讯破坏 CLI JSON 输出。
2. **严格保持低耦合**：
   - 业务模块只调用上述轻量日志门面，禁止在业务代码中私自引入新的日志框架或耦合底层文件轮转细节。
   - 非测试生产代码禁止新增裸 `print(...)`（明确面向 CLI 的标准输出除外）。
3. **结构化与高信噪比**：
   - 使用稳定的 `snake_case` 事件名与结构化键值对（优先附带 `page_id`、`stage`、`elapsed_ms`、`device`、`error` 等上下文），数值字段保持原生数字类型以便分析。
   - 所有降级、重试、拦截和失败路径必须记录 `warn` 或 `error` 及明确原因，不静默吞错。
4. **高频热路径零日志红线**：
   - 严禁在 Qt 帧绘制（`paintEvent`）、鼠标移动（`mouseMoveEvent`）、画笔涂抹或逐像素循环内部打日志；日志仅落在任务/阶段/单页级别。
5. **内容精简安全**：禁止打印密钥、完整文件内容或图像原始像素数据。
