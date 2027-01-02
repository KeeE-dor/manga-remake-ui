# AGENTS.md — Manga Remake (Pure Python)

**所有 Agent 必须遵守：仅在 `D:\manga-remake\manga-remake-py` 内写入项目文件。临时文件、测试输出和缓存放在项目内 `.local/runs/<任务唯一名>/`，禁止在外层新建目录。启动、恢复、委派任务时先读 `D:\manga-remake\manga-remake-py\.agents\rules\output-paths.md`。**

`manga-remake-py` 是独立运行的纯 Python 桌面应用（**PyQt6 + PyTorch + ONNX Runtime + OpenCV**），负责漫画翻修的自动匹配、几何对齐、版面/蒙版分割、交互式画笔精修与 PNG/PSD/MRP 导出。

## 关键路径与环境

- **仓库根目录**：`D:\manga-remake\manga-remake-py`（所有 `pytest`、Python 验证与 `git` 命令均在此目录执行）
- **本地 Python 环境**：`.\.venv\Scripts\python.exe`
- **独立模型目录**：`D:\manga-remake\manga-remake-py\models\`（共 6 个必需模型文件：`apexD1.safetensors`、`dinov2_vits14.onnx`、`matcher_resnet50.onnx`、`roma.pt`、`xfeat_backbone.onnx`、`xfeat_backbone.onnx.data`）
- **只读测试图集**（已加入 `.gitignore`，严禁修改或写入源文件）：
  - 快速烟雾图集（底图 / 顶图）：`D:\manga-remake\manga-remake-py\测试图集\底图`、`D:\manga-remake\manga-remake-py\测试图集\顶图`
  - **三本完整实测漫画库**（395 页有效配对，日常默认只跑 **L1-Fast 15 页快速哨兵 ~30s**，按改动类型分级触发，禁止每次全跑 60p/138p，严格只读）：详见 [docs/testing/three-manga-benchmark.md](file:///D:/manga-remake/manga-remake-py/docs/testing/three-manga-benchmark.md)
    - Book A：`D:\manga\R18\[でこちんハンマー] 思春期RIOT [DL版]`（183 页，密集拟声词/黑底白字/未改背景日文）
    - Book B：`D:\manga\R18\[さじぺん] イジメられッ娘 [DL版]`（68 页，常规对白与细网点，检验正常图集零误伤）
    - Book C：`D:\manga\R18\[梅田ノーチラス] ぴーすふるふぇいす！ [DL版]`（144 页，高对比线稿与共享汉字对白）
- **桌面启动脚本**：`启动新版.bat`（设置 `PYTHONPATH=%~dp0src`、`PYTHONUTF8=1`、`QT_QPA_PLATFORM=windows` 并启动 `python -m manga_remake gui --models "%CD%\models"`）

## 架构与模块边界

- `src/manga_remake/domain/`：配置 Schema（`ConfigV2`）、错误码与不可变数据类型（禁止提前导入 `PyQt6`/`torch`/`onnxruntime`/`cv2`）。
- `src/manga_remake/pipeline/`：阶段图编排、串行流水线执行器、有界内存缓存与插件加载（保持导入隔离）。
- `src/manga_remake/inference/`：ONNX 会话管理、设备策略、模型清单校验与结构化 stderr 日志（`emit_inference_log`）。
- `src/manga_remake/layout/` & `src/manga_remake/engines/`：配准、版面检测（Koharu / apexD1）、蒙版合成、图像增强与软透明混合。
- `src/manga_remake/storage/` & `src/manga_remake/export/`：原子写盘、设置持久化、`.mrp` 项目读写与 PNG/PSD/分层目录导出。
- `src/manga_remake/ui/` & `src/manga_remake/editor/`：PyQt6 桌面窗口、异步工作进程桥接与交互式蒙版画布编辑器。

## 常用测试与验证命令

在 `D:\manga-remake\manga-remake-py` 下执行（设 `$env:PYTHONPATH = 'src'` 或直接借助 `pyproject.toml` 中的 `pythonpath = ["src"]`）：

```powershell
# 1. 全量单元测试
.\.venv\Scripts\python.exe -m pytest

# 2. 轻量验证（导入隔离 + 全量 pytest + 模型存在与大小检查）
.\.venv\Scripts\python.exe tools/verify.py --profile fast

# 3. 完整验证（含模型 SHA-256 校验、ONNX 会话烟雾测试与测试图集可用性检查）
.\.venv\Scripts\python.exe tools/verify.py --profile full

# 4. 模型与运行环境自检
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m manga_remake doctor --models models
```

## 配套规范（必读）

工作前、修改源码或执行并行任务时，必须阅读并遵守 `.agents/rules/` 下的规范：

- [parallel-development.md](file:///D:/manga-remake/manga-remake-py/.agents/rules/parallel-development.md) — 多代理/Worktree 并行开发、共享文件互斥锁与 GPU 排队（开工与 GPU 测试前必读）
- [coding-constraints.md](file:///D:/manga-remake/manga-remake-py/.agents/rules/coding-constraints.md) — 编码硬约束与投入产出比（ROI）原则
- [logging-integration.md](file:///D:/manga-remake/manga-remake-py/.agents/rules/logging-integration.md) — 结构化 `@INFER_LOG` 日志接入规范
- [health-test-smoke.md](file:///D:/manga-remake/manga-remake-py/.agents/rules/health-test-smoke.md) — 改动后 `pytest` / `tools/verify.py` / 测试图集验证规范
- [three-manga-benchmark.md](file:///D:/manga-remake/manga-remake-py/docs/testing/three-manga-benchmark.md) — 三本实测漫画库分级快测规范（T0–T4 路由、L1-Fast 15 页哨兵、138p CPU 缓存回放与 60p 终验盲测）
- [git-commit-push.md](file:///D:/manga-remake/manga-remake-py/.agents/rules/git-commit-push.md) — Git 原子提交与推送规范

## 本地工作目录

- 新建实验、验收和临时脚本统一放入项目内的 `.local/runs/<任务名>/`，不要在外层目录创建临时副本。
- `.local/benchmarks/` 保存只读基准和交接资料。共享队列使用主仓库的 `.local/parallel_queue/`。这些目录均不提交。
