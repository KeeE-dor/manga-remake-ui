
## Git 提交与推送规范

1. **改动完成后按需提交并推送**：在活跃主仓库 `D:\manga-remake\manga-remake-py` 完成代码、配置、脚本或文档改动并通过对应自检（`pytest` / `tools/verify.py` / `py_compile` 等）后，执行原子 `git commit`；若需同步远端，推送至当前跟踪分支（默认 `origin/python-modular`），除非用户明确要求“暂不提交/暂不推送”或处于只读排查阶段。
2. **精准暂存**：只 `git add` 本次任务明确修改的文件路径，禁止无脑 `git add -A` 带入无关未提交改动、临时产物（`.local/`、`config/cache/`）或大体积模型文件（`models/`）。
3. **规范提交信息**：遵循仓库现有 Conventional Commits 风格（如 `feat(...)`、`fix(...)`、`perf(...)`、`refactor(...)`、`docs(...)`、`chore(...)`），保持原子提交。
4. **安全底线**：自检未通过或存在未解决冲突时不提交、不推送；禁止使用 `push --force` 覆盖共享分支；推送后核对远端分支 SHA 并在回复中汇报提交哈希。
