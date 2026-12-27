---
trigger: always_on
description: manga-remake 代码改动后必须使用软件目录下的测试图集真实跑图回归验证
---

## 改动后测试图集实跑规范

1. **触发条件与分层策略**：凡修改影响实际运行链路的代码（`manga-core`、`manga-gui`、`scripts/koharu_layout.py` 或 `scripts/vision/`），在完成基础 `clippy` / 单元测试后、执行 `git commit` 与 `git push` 之前，必须使用软件目录下的 `测试图集` 执行端到端回归：
   - **常规工程/UI/IO/性能改动**：使用轻量烟雾模式（`MANGA_E2E_SMOKE=1` + `--release`，默认 5 页匹配 + 2 页完整渲染/PSD/PNG/`.mrp` 闭环 + GPU）。
   - **对齐/蒙版算法改动**（`scripts/koharu_layout.py`、`scripts/vision/`、`align/`、`segment.rs`）：关闭 `MANGA_E2E_SMOKE`（或设 `0`），以完整模式跑至少 3 页，并按需补充定向验证。
   - **GUI 编辑器预览/单页重嵌链路改动**（`crates/manga-gui/src/state/` 中预览或重嵌逻辑）：额外补跑 `cargo test -p manga-remake-ui --locked -- --ignored`。
   - 仅改动文档、注释或 `.agents/rules/` 且未修改源码时可跳过，但须在回复中明确说明。
2. **标准测试图集路径（已加入 `.gitignore`，严禁入库）**：
   - 底图：`manga-remake-rs/测试图集/底图`
   - 顶图：`manga-remake-rs/测试图集/顶图`
   - `real_manga_e2e` 默认自动读取该目录（也可通过 `MANGA_E2E_RAW_DIR` / `MANGA_E2E_TOP_DIR` 覆盖）。严禁修改或污染源测试图集文件，输出仅写入 `target/e2e_real_manga_test` 或独立临时目录。
3. **标准实跑命令（复用现有 `real_manga_e2e` 入口）**：
   在 `manga-remake-rs/` 目录执行：
   ```powershell
   $env:MANGA_E2E_SMOKE = '1'      # 改动对齐/蒙版算法时设为 '0' 跑完整 3 页
   cargo test --release -p manga-core --test real_manga_e2e --locked -- --ignored --nocapture
   ```
4. **验收与汇报要求**：
   - 核对模型校验、匹配、对齐、分割/蒙版、`.mrp` 读写与图片/PSD 导出全链路通过，无意外降级或报错；若同时修改了日志或导出逻辑，顺带核对运行日志无异常 `ERROR`/`WARN`。
   - 必须在最终回复中如实汇报：实际模式（smoke / full）、跑的页数、命令退出结果与核心耗时；若当前环境缺少 `测试图集` 目录，必须明确告知未执行原因，严禁静默跳过。
