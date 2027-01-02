# Manga Remake 2.0 · 并排运行与回滚操作指南 (P9.7)

本指南面向在 Windows x64 上试运行 **Python 2.0 便携版**、并需要随时无损切回 **旧版 Rust (`manga-remake-ui.exe`)** 的用户与维护者。

> **核心底线**：严禁通过删除新旧程序目录、清空工程或覆盖原图来实现“回滚”。新旧版本默认严格隔离各自根目录下的 `config/`、`logs/` 与 `models/`。

---

## 1. 并排部署与目录隔离约定

| 目录 / 资源 | 旧版 Rust（稳定参照） | 新版 Python 2.0（候选独立包） | 共享与隔离原则 |
|---|---|---|---|
| 启动入口 | `<Rust根目录>\manga-remake-ui.exe` 或 `start-rust.bat` | `<Python发行目录>\start.cmd` | 各自双击启动，互不修改全局 `PATH` 或注册表 |
| 用户配置 | `<Rust根目录>\config\settings.json` | `<Python发行目录>\config\settings.json` | **严格分离**；迁移配置时请使用界面「导入设置副本」，保留旧文件原样 |
| 编辑恢复 | `<输出目录>\remake_projects\` | `<Python发行目录>\config\recovery\` | Python 未确认笔画先写恢复副本，不覆盖已有工程 |
| 运行日志 | `<Rust根目录>\logs\app.log`, `events.jsonl` | `<Python发行目录>\logs\app.log`, `events.jsonl` | 各自 10 MiB × 4 文件轮转，零宿主机 `AppData` 写入 |
| 模型权重 | `<Rust根目录>\models\` | `<Python发行目录>\models\`（或启动传 `--models`） | 模型文件只读，均通过 SHA-256 校验 |
| 源图与译图 | 只读目录 | 只读目录 | **禁止**将输出目录设在底图或顶图目录内部 |
| 输出目录 | 独立目录（如 `out_rust/`） | 独立目录（如 `out_py/`） | 建议并排试用期使用各自独立输出根，避免相互触发冲突 |

---

## 2. 标准回滚步骤（从 Python 2.0 切回旧版 Rust）

1. **安全停止新版任务**：
   - 若正在批处理导出，点击右下角「暂停 / 继续」或「取消」，等待当前正在写盘的单页原子提交结束。
   - 若编辑器存在未保存笔画，等待状态栏提示「已保存」或通过 `Ctrl+Shift+S` 另存为新的 `.mrp` 文件；如存在失败保存，保留 `<Python发行目录>\config\recovery\` 目录完整，不要强制强杀进程。
2. **关闭新版窗口并保留现场**：
   - 正常关闭 Python 2.0 窗口。
   - **保留** `<Python发行目录>\logs\`（`app.log`、`events.jsonl`）、`<Python发行目录>\config\settings.json` 与 `<Python发行目录>\config\recovery\` 供事后排障。
3. **切换回旧版启动入口**：
   - 如已创建桌面快捷方式指向 `<Python发行目录>\start.cmd`，将其改回 `<Rust根目录>\manga-remake-ui.exe`（或 `start-rust.bat`）。
   - 直接启动旧版 Rust 程序；旧版配置 `<Rust根目录>\config\settings.json` 从未被 Python 改写，无需手工还原。
4. **用旧版重开新版产出的 `.mrp` 工程**：
   - Python 2.0 写入的 `MRP1` 工程保持与旧版字节格式兼容（新增的 `raw_sha256` 字段会被旧版安全忽略，手工编辑标记 `edited=1`、蒙版、顶图和底图引用均完整保留）。
   - 在旧版中直接打开新版保存的 `.mrp` 即可继续编辑与导出。
   - 注意：旧版 Rust 再次写回该 `.mrp` 时不会保留 `raw_sha256` 扩展键；后续重新切回 Python 2.0 打开时，界面会提示「旧工程未记录底图指纹，请核对原图」，核对原图无误即可继续。
5. **续跑或重试未完成页面**：
   - 若批处理在中途取消，新版已在 `<输出目录>\remake\checkpoints\` 持久化已完成页校验单；后续重新启用 Python 2.0 并使用相同配置与输出目录重新预检时，已完成页自动标记 `reused`（跳过重算），未完成页自动续跑。
   - 若在旧版中重跑未完成页面，请将未完成页单独指向新的输出目录，避免覆盖新版已验证产物。

---

## 3. 本次 P9.7 实机回滚演练记录

运行 ID：`verify_20261229T122729823243Z`（隔离副本与独立配置目录，零修改原图与旧配置）：

1. **旧版创建起点**：`p9_rollback create` 生成旧版 v1 `.mrp`（无 `raw_sha256`）与旧版 v1 `settings.json`（含 `jpeg_quality=87` 与自定义未知键 `legacy_custom`），记录全部原图与旧文件 SHA-256。
2. **新版导入与修改**：独立包 Python 2.0 读取旧 `settings.json`（正确迁移并保留未知键，旧文件 SHA-256 未变），打开旧 `.mrp` 并施加画笔修改后另存 `python_edited.mrp`；同时执行 2 页批处理并在第 2 页触发取消（`processed=1, cancelled=1`），重启后重试续跑成功（`reused=1, processed=1`）。
3. **回退旧版验证**：
   - 旧版 Rust (`p9_rollback verify`) 重开 `python_edited.mrp`：**`mask_diff_px = 0`、`flat_diff_px = 0`、`edited = true`**。
   - 旧版独立二进制 `$R\dist\manga-remake-ui\manga-remake-ui.exe --version` 在沙箱中独立启动通过（退出码 `0`）。
   - 演练结束后核对所有原始输入图、旧 `settings.json` 与旧 `legacy_v1.mrp` 的 SHA-256：**全部 100% 一致（`originals_intact = true`）**，诱饵目录零泄露。
