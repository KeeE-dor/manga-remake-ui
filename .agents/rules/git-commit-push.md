---
trigger: always_on
description: manga-remake 每次代码改动完成后必须自动执行 git commit 与 push
---

## Git 提交与推送规范

1. **改动完成后必提交并推送**：每次在主仓库 `D:\manga-remake\manga-remake-rs` 完成代码、配置、脚本或文档改动并通过对应自检（`clippy` / 测试 / `py_compile` 等）后，必须立即执行 `git commit` 并 `git push` 至远端当前跟踪分支（默认 `origin/master`），除非用户明确要求“暂不提交”或处于只读排查阶段。
2. **精准暂存**：只 `git add` 本次任务明确修改的文件路径，禁止无脑 `git add -A` 带入无关改动、临时产物或大体积模型文件。
3. **规范提交信息**：遵循仓库现有 Conventional Commits 风格（如 `feat(...)`、`fix(...)`、`perf(...)`、`refactor(...)`、`docs(...)`、`chore(...)`），保持原子提交。
4. **安全底线**：自检未通过或存在未解决冲突时不提交、不推送；禁止对 `master` 使用 `push --force`；推送后核对远端分支 SHA 并在回复中汇报提交哈希。
