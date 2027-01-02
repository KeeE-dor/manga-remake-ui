# Manga Remake 2.0.0

![Version](https://img.shields.io/badge/version-2.0.0-blue)
![Platform](https://img.shields.io/badge/platform-Windows%20x64-lightgrey)
![Python](https://img.shields.io/badge/python-3.12-green)
![License](https://img.shields.io/badge/license-MIT%20%2F%20GPL--3.0%20(PyQt6%20Bundle)-orange)

**Manga Remake 2.0** 是纯 Python 架构的漫画翻修桌面工作台（**PyQt6 + PyTorch + ONNX Runtime + OpenCV**），面向「生肉底图 × 汉化/修图顶图」的自动化配准替换、版面文字/拟声词分割、交互式蒙版精修与多格式导出。

## 界面预览

### 1. 自动匹配与批量重嵌
展示底图/顶图自动配对、匹配度评分与逐页锁定/替换/重嵌流程。

![自动匹配与批量重嵌](docs/assets/screenshot-match.jpg)

### 2. 交互式蒙版与成图精修编辑器
展示双栏对照预览、文字/拟声词蒙版叠加与页面队列快速切换。

![交互式蒙版与成图精修编辑器](docs/assets/screenshot-editor.jpg)

### 3. 外观、硬件加速与精细化设置
展示浅色/深色/跟随系统主题、GPU 加速开关与匹配/对齐/蒙版/导出/快捷键分类设置。

![外观、硬件加速与精细化设置](docs/assets/screenshot-settings.jpg)

## 核心能力

- **智能页面匹配**：基于 ResNet50 / DINOv2 视觉特征与匈牙利算法自动配对底图与顶图，支持异常分值告警与交互式候选替换。
- **高精度几何对齐**：融合 XFeat 关键点初配准与 RoMa V2 稠密细化，自动处理跨分辨率、裁切偏移与轻微形变。
- **版面与文字分割**：内置 Koharu Layout 3 `apexD1` 模型识别对话气泡文字与手绘拟声词墨迹，结合差异门控与背景降噪保留原始网点与线稿。
- **交互式画笔精修**：PyQt6 桌面编辑器支持多图层预览、局部画笔涂抹/擦除、快捷键与撤销重做，随时保存为 `.mrp` 项目文件。
- **多格式导出**：支持导出 PNG / JPG / WebP、原生分层 PSD 及分层目录，并支持断点复核与跳过/覆盖/版本化策略。

## 处理流程

```mermaid
flowchart LR
    A["底图 / 顶图目录"] --> B["智能页面匹配 (ResNet50 / DINOv2)"]
    B --> C["高精度几何对齐 (XFeat + RoMa V2)"]
    C --> D["版面与墨迹分割 (Koharu apexD1)"]
    D --> E["交互式画笔精修 (PyQt6 编辑器)"]
    E --> F["多格式导出 (PNG / JPG / WebP / 分层 PSD / MRP)"]
```

<details>
<summary>展开查看编辑器默认快捷键速查表</summary>

#### 可自定义默认快捷键

| 快捷键 | 功能 | 说明 |
|---|---|---|
| `Ctrl+Z` | 撤销 | 撤销上一笔 |
| `Ctrl+Y` | 重做 | 恢复刚撤销的笔画 |
| `Ctrl+Shift+S` | 工程另存为 | 另存为新的 `.mrp` 文件 |
| `X` | 切换画笔黑白 | 在涂白（显示顶图）与涂黑（显示底图）之间切换 |
| `[` | 缩小画笔 | 减小画笔直径 |
| `]` | 放大画笔 | 增大画笔直径 |
| `\` | 显示或隐藏蒙版 | 切换红色蒙版叠加显示 |
| `0` | 适应窗口 | 让整页居中适应视口 |

#### 固定快捷键

| 快捷键 | 功能 |
|---|---|
| `Space` | 切换三图（仅编辑页） |
| `← / → / ↑ / ↓` | 上一页 / 下一页 |
| `Esc` | 返回重嵌页 |

</details>

---

## 下载与快速开始（便携无模型骨架包）

公开发行版提供两种 **Windows x64 便携无模型骨架包**（内含独立 Python 3.12 运行时与全部依赖，无需本机安装 Python 或 CUDA Toolkit）：

| 版本 | 适用设备 | 说明 |
|---|---|---|
| **CUDA 13.0 版 (`cu130`)** | NVIDIA 显卡（支持 CUDA 13.0 驱动） | 首选推荐，推理速度最快；启动时自动探测 GPU 推理可用性，不可用时自动回退 CPU 并在状态栏提示原因，也可通过 `start.cmd --force-cpu` 或界面设置切回 CPU |
| **CPU 版 (`cpu`)** | 无 NVIDIA 独显 / 核显或纯 CPU 环境 | 体积更小，开箱即用 CPU 推理 |

**解压说明**：
- 解压到任意本地目录即可运行，**已完整支持中文路径与空格路径**。
- 便携版将配置、缓存与日志严格隔离在解压目录下的 `config/` 与 `logs/` 中，不会污染系统环境变量或注册表。
- 直接双击 `MangaRemake.exe` 启动桌面工作台（无黑框、带程序图标）；首次缺少模型时会自动弹出**图形化模型管理器**。

---

## 安装必需模型（6 个文件）

由于第三方模型许可边界，公开发行骨架包**不包含模型权重**。请自行获取以下 **6 个必需模型文件**并安装至 `models/` 目录：

| 文件名 | 精确大小（字节 / 约略） | 作用 | SHA-256 |
|---|---|---|---|
| `apexD1.safetensors` | `1,190,095,298`（约 1.11 GiB） | Koharu Layout 3 版面与文字/拟声词分割 | `540bcacd2f185a5427b02cb59c2652b2922eb27a81e6a45f5bc992c9070e54a6` |
| `roma.pt` | `1,095,883,548`（约 1.02 GiB） | RoMa V2 稠密局部配准细化 | `1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7` |
| `matcher_resnet50.onnx` | `93,950,654`（约 89.6 MiB） | 页面级初筛与 ResNet50 匹配特征 | `5a3b21b18feffe13ab2e939c16eae694236e9699e64046f3ea606ee017214bdb` |
| `dinov2_vits14.onnx` | `88,513,997`（约 84.4 MiB） | DINOv2 ViT-S/14 语义匹配特征 | `6266c3cd72db6953cecdcbfeab9422a9f783d96f1a4e296ba70ffbac43b54a18` |
| `xfeat_backbone.onnx` | `187,433`（约 183 KiB） | XFeat 轻量关键点特征主干 | `86d7d549b380405f208933efb5202e1584d9762f3a72e06e7ed81ca1436972e0` |
| `xfeat_backbone.onnx.data` | `2,632,324`（约 2.51 MiB） | `xfeat_backbone.onnx` 外部权重（须同目录存放） | `d4498528d37bf7c737cce9c135f9b0340d828bab7dc808339e50553ac8c1b7d9` |

### 安装方式

1. **方式一（图形化模型管理器，推荐）**：双击 `MangaRemake.exe` 启动，若模型缺失会自动弹出模型管理器（后续也可在设置页随时打开）：
   - 支持一键下载经过核实的原作者源 `apexD1.safetensors` 与 `roma.pt`，并支持**断点续传**；
   - 支持「导入文件夹」一键校验并导入本地模型，或填写自定义 HTTPS 镜像地址（多个地址用分号隔开）；
   - 所有文件均须通过精确大小与 SHA-256 校验后才原子写入 `models\`。
2. **方式二（手动复制）**：将上述 6 个文件直接复制到解压目录的 `models\` 文件夹下。
3. **方式三（命令行原子安装与校验）**：使用便携包内置命令行自动校验大小与 SHA-256 并原子写入：

```cmd
:: 从本地目录安装（支持扁平目录或含 models\ 子目录）
start.cmd install-models --from "D:\path\to\your\models"

:: 或从兼容的 HTTPS 镜像基地址拉取安装（支持断点续传与原作者源自动回退）
start.cmd install-models --url "https://your-mirror.example/models"
```

### 校验与启动

```cmd
:: 首选桌面启动（无黑框、带程序图标，缺失模型时自动弹出模型管理器）
MangaRemake.exe

:: 校验 6 个模型完整性与版本信息
start.cmd doctor

:: 如需在桌面创建带程序图标的快捷方式，可双击运行：
create-shortcut.cmd

:: 如需保留控制台窗口查看实时日志（排障用），可双击或运行：
start-debug.cmd
```

- 直接双击 **`MangaRemake.exe`**（或运行无参数的 `start.cmd`）会通过独立 `pythonw.exe` 无黑框启动桌面工作台；启动时会检查模型缓存，并自动探测 GPU 推理可用性，若无可用 GPU 或驱动不兼容则自动回退 CPU 并在底部状态栏持久化提示原因。
- 通过 `start.cmd` 带命令行参数（如 `doctor`、`install-models`、`--force-cpu`）会自动切换为同步控制台执行。
- 双击 `create-shortcut.cmd` 可一键在桌面生成指向 `MangaRemake.exe` 的带图标 `Manga Remake 2.0.lnk` 快捷方式（传入 `--here` 可生成在当前目录）。
- 遇到异常需查看完整终端输出时，请运行 `start-debug.cmd`。

---

## 平台与设备支持矩阵

| 平台 / 推理后端 | 状态 | 说明 |
|---|---|---|
| **Windows x64 · NVIDIA CUDA 13.0** | 已验证 | 官方主推环境，完整支持 `cu130` PyTorch + ONNX Runtime GPU |
| **Windows x64 · CPU** | 已验证 | 独立 CPU 运行时及 `--force-cpu` 回退模式均已验证 |
| **Windows · DirectML** | 未验证（已移除） | 2.0 纯 Python 版已移除旧版 `DirectML.dll` 路线 |
| **macOS / Linux** | 未验证 | 代码保留基础路径与 CoreML/CPU 选择逻辑，暂未提供构建产物与实机回归 |

---

## 实测性能参考

以下数据来自 `Windows 11 x64 · NVIDIA GeForce RTX 5070 Ti Laptop GPU` 独立便携包的真实回归测算（详见 [`docs/migration/release-matrix.md`](docs/migration/release-matrix.md)）：

| 场景 / 指标 | CUDA 13.0 (`cu130`) | CPU (`--force-cpu`) | 说明 |
|---|---:|---:|---|
| 单页冷计算 | `~1.5–1.6 s`（约 `40 页/分`） | `~31 s` | 禁用阶段缓存的完整配准 + 分割耗时 |
| 阶段缓存命中 | `1.35 ms` | `1.21 ms` | 复核/微调外扩/重导出时直接命中内存阶段缓存 |
| 模式切换（中位数） | `1.13 ms` | `1.09 ms` | 切换导出或蒙版视图模式 |
| 画笔交互（P95） | `16.20 ms`（`60 FPS`） | — | 编辑器画笔实时涂抹/擦除响应 |

---

## 从 1.x (Rust) 升级说明

- **项目文件兼容**：支持打开并继续编辑 1.x 导出的 `.mrp` 工程文件。
- **配置与目录完全隔离**：2.0 便携版配置保存在自身目录 `config/` 下，不读取也不修改 1.x 的全局配置或旧版二进制文件。
- **架构变化**：2.0 已全面迁移至纯 Python 运行时，移除旧版 Rust 可执行文件与 `DirectML.dll`。

---

## 常见问题 FAQ

**1. 启动弹出模型管理窗口或「缺少或损坏必需模型文件」提示？**
- 说明 `models\` 目录缺少文件或文件校验未通过。可在弹出的图形化模型管理器中点击下载 `apexD1` / `roma.pt`、填写自定义 HTTPS 镜像或点击「导入文件夹」导入本地模型；也可手动放入全部 6 个文件或运行 `start.cmd install-models --from <目录>`，再执行 `start.cmd doctor` 确认 `"ok": true`。

**2. 没有 NVIDIA 独立显卡，或 CUDA 版本不匹配怎么办？**
- 建议直接下载 **CPU 版**骨架包；若已下载 CUDA 版，便携启动器会自动探测 GPU 推理，若不可用将自动回退 CPU 并在状态栏提示原因，也可通过 `start.cmd --force-cpu` 或设置页手动关闭 GPU 加速。

**3. 遇到闪退或推理异常去哪里看日志？**
- 请检查便携包目录下的 `logs\app.log` 与 `logs\events.jsonl`，反馈 Issue 时连同日志与 `start.cmd doctor` 输出一并附上。

---

## 开发者源码运行与打包构建

仓库使用 `uv` 与 **Python 3.12** 管理开发环境（在 `manga-remake-py/` 目录执行）。

### 1. 安装开发依赖（二选一，互斥）

```powershell
# NVIDIA CUDA 13.0
uv sync --locked --no-install-project --extra desktop --extra inference-cu130 --extra dev

# CPU
uv sync --locked --no-install-project --extra desktop --extra inference --extra dev
```

### 2. 源码运行与测试验证

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m manga_remake --version
.\.venv\Scripts\python.exe -m manga_remake doctor --models models
.\.venv\Scripts\python.exe -m manga_remake gui --models models

# 单元测试与工程校验
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe tools/verify.py --profile fast
```

### 3. 双版便携打包构建（CUDA 13.0 & CPU）

```powershell
# 1) 构建独立嵌入式 Python 运行时（二选一或分别构建）
.\packaging\build_runtime.ps1 -Backend cu130
.\packaging\build_runtime.ps1 -Backend cpu

# 2) 组装无模型骨架包并自动审计、生成 SHA256SUMS.txt 与归档校验（推荐使用 --archive 7z，cu130 .7z 约 1.9 GiB，可直接上传至 GitHub Releases 2 GiB 单文件上限内）
.\.venv\Scripts\python.exe packaging\build.py --dest .local\dist\manga-remake-2.0.0-win-x64-cu130 --runtime .local\runtime-cache\cu130 --backend cu130 --archive 7z
.\.venv\Scripts\python.exe packaging\build.py --dest .local\dist\manga-remake-2.0.0-win-x64-cpu --runtime .local\runtime-cache\cpu --backend cpu --archive 7z
```

---

## 开源许可与第三方声明

- **仓库原创源码**：采用 **MIT License**（详见 [`LICENSE`](LICENSE)）。
- **Windows 便携发行包**：因内置 **PyQt6** 运行时，完整便携发行包整体按 **GPL-3.0** 协议再分发（商业 PyQt6/Qt 授权除外）。
- **第三方组件与模型**：公开发行版不包含模型权重；各推理库与上游模型许可详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
