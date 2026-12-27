---
trigger: always_on
description: manga-remake 代码改动后必须从本地健康测试集抽几页真实跑图回归验证
---

## 改动后健康测试集实跑规范

1. **触发条件**：凡修改影响实际运行链路的代码（`manga-core`、`manga-gui`、`scripts/koharu_layout.py` 或 `scripts/vision/`），在完成基础 `clippy` / 单元测试后、执行 `git commit` 与 `git push` 之前，必须从本地“健康测试”目录抽取几页（默认 3 页）真实跑一遍端到端测试。
   - 仅改动文档、注释或 `.agents/rules/` 且未修改源码时可跳过，但须在回复中明确说明。
2. **测试数据定位**：
   - 本地开发机路径见外层工作区规则 `../.agents/rules/health-test-smoke.md`（“健康测试”下的 `原图` 与 `汉化` 子目录），或由环境变量 `MANGA_E2E_RAW_DIR`、`MANGA_E2E_TOP_DIR` 指定。
   - 严禁修改或污染源测试目录文件，输出仅写入 `target/e2e_real_manga_test` 或独立临时目录。
3. **标准实跑命令（复用现有 `real_manga_e2e` 入口）**：
   在 `manga-remake-rs/` 目录设置 `MANGA_E2E_RAW_DIR`、`MANGA_E2E_TOP_DIR`、`MANGA_E2E_MAX_PAGES=3` 后执行：
   ```powershell
   cargo test -p manga-core --test real_manga_e2e -- --ignored --nocapture
   ```
   - 如改动针对特定环节（如 Python 对齐/分割或 GUI 编辑器交互），可在抽跑 3 页基础上按需补充定向验证。
4. **验收与汇报要求**：
   - 核对模型校验、匹配、对齐、分割/蒙版、`.mrp` 读写与图片/PSD 导出全链路通过，无意外降级或报错。
   - 必须在最终回复中如实汇报实际跑的页数、测试结果与异常情况；若当前环境无本地健康测试目录，必须明确告知未执行原因，严禁静默跳过。
