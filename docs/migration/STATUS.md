# Manga Remake 2.0 迁移总进度表

- **旧版对照仓库 (`$R`)**：由环境变量 `MANGA_RS_ROOT` 指定（分支 `master`，冻结基线 HEAD `9329b39caad6aff336a9d1757b655ce232e84f52`，保持只读不修改生产代码）
- **独立 Python 仓库 (`$P`)**：本项目根目录（分支 `python-modular`，远端 `origin` 指向同一 GitHub 仓库 `https://github.com/KeeE-dor/manga-remake-ui.git`）
- **当前工作区**　原 Python 仓库 `python-modular` 已包含 P3 `1de7f36` 和 P4 `1f1486b`。P3 / P4 交接中的副本路径为历史记录。

| 阶段 | 名称 | 状态 | 验收命令映射 | 交接单 | 备注 |
|---|---|---|---|---|---|
| P0 | 基线冻结与回归样本 | ☑ PASS | `python tools/verify.py --phase P0 --profile fast\|full` | `docs/migration/handoff/P0.md` | 初冻 `5dc0e11`，P2.2 重冻并通过独立非冻结回归（124 项，19 区段 `first_diff=null`）：Rust 真实 CTD + 匹配 + 粗对齐 + 4 组独立 KHL1 |
| P1 | Python 工程与流水线契约 | ☑ PASS | `python tools/verify.py --phase P1 --profile fast\|full` | `docs/migration/handoff/P1.md` | 提交 `73a6899`；领域契约、ConfigV2/v1 严格映射、Stage DAG、分阶段缓存与版本守卫、合成模拟流水线全通（`full` 138 项） |
| P2 | 推理服务与现有 Python 算法接入 | ☑ PASS | `python tools/verify.py --phase P2 --profile fast\|full` | `docs/migration/handoff/P2.md` | 初版 `dc24fa6`，P2.2 补强（153 项）：指纹核验 `005`/`006` + Rust 等价 CTD 4 组 `0 px`、严格子测试 `passed` 汇总、实例级 OOM/设备隔离 |
| P2.1 | P0/P2 首轮复审修复与基线重冻 | ☑ PASS | `python tools/verify.py --phase P0\|P2 --profile full` | `docs/migration/handoff/P2.1.md` | 提交 `0785620`；Rust 匹配探针、黑边+Lanczos3+CLS、强制 CPU、统一 RoMa 生命周期、88 组灰度、缺项退出码 2 |
| P2.2 | 二次复审全项收口（CTD 真先验与全指标门禁） | ☑ PASS | `python tools/verify.py --phase P0\|P1\|P2 --profile full` | `docs/migration/handoff/P2.2.md` | Rust 原版 CTD `global∪local(1024,192)`、`PIL.BILINEAR`（`max_mae=0.20`, `min_iou=0.9928`）、4 组完整套件、19 区段全门禁、79 项单测含全指标反向故障注入、独立非冻结 P0 全通 |
| P3 | 匹配引擎与人工配对 | ☑ PASS | `python tools/verify.py --phase P3 --profile fast\|full` | `docs/migration/handoff/P3.md` | 双模型 CPU / CUDA 各 9 对，人工状态与缓存测试通过 |
| P4 | 对齐引擎与坐标系统 | ☑ PASS | `python tools/verify.py --phase P4 --profile fast\|full` | `docs/migration/handoff/P4.md` | 本地 50 项，40 组固定场与 4 对真实页，顶图、有效区、合并先验零差异 |
| P5 | 蒙版、图像增强与合成 | ☑ PASS | `python tools/verify.py --phase P5 --profile fast\|full` | `docs/migration/handoff/P5.md` | 206 项，5 页 × 6 组合，固定输入逐像素一致。独立 CTD 差异见交接 |
| P5.1 | 缓存、图层快照和单页故障隔离 | ☑ PASS | `python tools/verify.py --phase P5 --profile fast\|full` | `docs/migration/handoff/P5.1.md` | 全仓 289 项，P5 218 项及 30 组固定输入，独立 CPU CTD 补测 12 组 |
| P6 | 工程、导出与纯 Python CLI | ☑ PASS | `python tools/verify.py --phase P6 --profile fast\|full` | `docs/migration/handoff/P6.md` | 46 项，MRP 双向、PSD 独立解析、两种模式及 142 个冲突通过 |
| P7 | Qt 主界面与配置 | ☑ PASS | `python tools/verify.py --phase P7 --profile fast\|full` | `docs/migration/handoff/P7.md` | 57 项，Windows 三档缩放、两种模式与 CLI 像素一致，全仓 315 项通过 |
| P7.1 | 预览身份、输入保护、断点复核和单页隔离 | ☑ PASS | `python -m tools.verify --phase P7 --profile full` | `docs/migration/handoff/P7.1.md` | 329 项测试，复验 P5、P6、P7，CLI 142 页单点故障与双模式差异检查 |
| P8 | 编辑器、批处理与阶段复用 | ☑ PASS | `python tools/verify.py --phase P8 --profile fast\|full` | `docs/migration/handoff/P8.md` | 88 项，全 7 类竞态 + 缓存调用计数 + Windows 三档缩放/画笔/批处理/断点复用通过 |
| P9 | 发布验收与 Rust 退役 | ☑ PASS | `python tools/verify.py --phase P9 --profile fast\|full` | `docs/migration/handoff/P9.md` | 104 项（全仓 382 通过），无模型/含模型独立包、纯净中文路径沙箱、CPU/CUDA 设备矩阵、原生 Qt E2E、Rust/Python 基准与 0 px 回滚演练通过；待负责人决定切换默认入口 |
| P9.1 | 编辑恢复与独立包启动 | 定向复验通过 | `python -m tools.verify --phase P9 --profile fast` | `docs/migration/handoff/P9.1.md` | 全仓 390 项，P8 完整 94 项，P9 快速 112 项。独立包分项验证，完整性能对照未重跑 |
