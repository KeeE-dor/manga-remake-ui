# Manga Remake 2.0 迁移总进度表

- **旧版对照仓库 (`$R`)**：`D:\manga-remake\manga-remake-rs`（分支 `master`，冻结基线 HEAD `9329b39caad6aff336a9d1757b655ce232e84f52`，保持只读不修改生产代码）
- **独立 Python 仓库 (`$P`)**：`D:\manga-remake\manga-remake-py`（分支 `python-modular`，远端 `origin` 指向同一 GitHub 仓库 `https://github.com/KeeE-dor/manga-remake-ui.git`）

| 阶段 | 名称 | 状态 | 验收命令映射 | 交接单 | 备注 |
|---|---|---|---|---|---|
| P0 | 基线冻结与回归样本 | ☑ PASS | `python tools/verify.py --phase P0 --profile fast\|full` | `docs/migration/handoff/P0.md` | 初冻 `5dc0e11`，P2.1 重冻（102 项）：真实 Rust 探针 DINOv2 9/9、ResNet50 8+1、独立 Suite 1/2、0 px 基线比较器门禁、指纹样本识别 |
| P1 | Python 工程与流水线契约 | ☑ PASS | `python tools/verify.py --phase P1 --profile fast\|full` | `docs/migration/handoff/P1.md` | 提交 `73a6899`；领域契约、ConfigV2/v1 严格映射、Stage DAG、分阶段缓存与版本守卫、合成模拟流水线全通（`full` 112 项） |
| P2 | 推理服务与现有 Python 算法接入 | ☑ PASS | `python tools/verify.py --phase P2 --profile fast\|full` | `docs/migration/handoff/P2.md` | 初版 `dc24fa6`，P2.1 补强（147 项）：`layout/` + `vendor_vision/`（算法零改动）、4 ONNX 复用、6 故障演练、110 组 compose 差分、真实双先验 `005`/`006` 4 组 `0 px` |
| P2.1 | P0/P2 验收漏洞修复与基线重冻 | ☑ PASS | `python tools/verify.py --phase P0\|P2 --profile full` | `docs/migration/handoff/P2.1.md` | 9 项审查缺陷全部闭环：Rust 真实匹配/粗对齐基线、独立双套、1 px 失败门禁、指纹识别、黑边+Lanczos3+CLS、强制 CPU 与严格禁回落、统一 RoMa 生命周期、88 组灰度全覆盖、缺项退出码 2 |
| P3 | 匹配引擎与人工配对 | ☐ | `python tools/verify.py --phase P3 --profile fast\|full` | — | 待确认后启动 |
| P4 | 对齐引擎与坐标系统 | ☐ | `python tools/verify.py --phase P4 --profile fast\|full` | — | 待注册 |
| P5 | 蒙版、图像增强与合成 | ☐ | `python tools/verify.py --phase P5 --profile fast\|full` | — | 待注册 |
| P6 | 工程、导出与纯 Python CLI | ☐ | `python tools/verify.py --phase P6 --profile fast\|full` | — | 待注册 |
| P7 | Qt 主界面与配置 | ☐ | `python tools/verify.py --phase P7 --profile fast\|full` | — | 待注册 |
| P8 | 编辑器、批处理与阶段复用 | ☐ | `python tools/verify.py --phase P8 --profile fast\|full` | — | 待注册 |
| P9 | 发布验收与 Rust 退役 | ☐ | `python tools/verify.py --phase P9 --profile fast\|full` | — | 待注册 |
