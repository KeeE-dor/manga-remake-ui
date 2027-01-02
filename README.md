# Manga Remake 2.0.0

![Version](https://img.shields.io/badge/version-2.0.0-blue)
![Platform](https://img.shields.io/badge/platform-Windows%20x64-lightgrey)
![Python](https://img.shields.io/badge/python-3.12-green)
![License](https://img.shields.io/badge/license-MIT%20%2F%20GPL--3.0%20(PyQt6%20Bundle)-orange)

Manga Remake 2.0 是一个纯 Python 的漫画重嵌桌面工具（基于 PyQt6、PyTorch、ONNX Runtime 和 OpenCV）。它负责把生肉底图和汉化顶图自动配对、对齐，抠出顶图里的文字与拟声词贴回高清底图，并提供画笔编辑器用来微调蒙版，最后导出为图片、分层 PSD 或 `.mrp` 工程文件。

## 界面预览

### 1. 自动匹配与批量重嵌

按文件名或画面特征自动配对底图和顶图，列出匹配分数，支持逐页锁定、替换候选页和批量重嵌。

![自动匹配与批量重嵌](docs/assets/screenshot-match.jpg)

### 2. 编辑器蒙版画笔精修

在放大视图下用画笔实时涂抹或擦除蒙版，直接对照底图与顶图修补局部文字细节。

![编辑器蒙版画笔精修](docs/assets/demo-editor.gif)

### 3. 设置页

支持浅色、深色和跟随系统三种主题，提供 GPU 加速开关，以及匹配、对齐、蒙版、导出和快捷键的分类配置。

![设置页](docs/assets/screenshot-settings.jpg)

## 主要功能

- 页面匹配：用 ResNet50 和 DINOv2 提取画面特征，配合匈牙利算法自动配对底图与顶图；分数偏低时给出提醒，支持手动替换候选页。
- 几何对齐：先由 XFeat 做关键点粗配准，再用 RoMa V2 做稠密细化，处理底图和顶图之间的分辨率差异、裁切偏移和轻微形变。
- 文字与拟声词分割：通过 Koharu Layout 3 的 `apexD1` 模型识别对话文字和手绘拟声词，结合像素差异门控与降噪，尽量保留原始网点和线稿。
- 交互式蒙版编辑：内置 PyQt6 画布编辑器，支持多图层切换、画笔涂抹与擦除、撤销重做以及自定义快捷键，结果可保存为 `.mrp` 工程文件。
- 多格式导出：支持导出 PNG、JPG、WebP、原生分层 PSD 和分层目录，提供跳过、覆盖和版本化命名策略，中断后也可从断点继续。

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

## 下载与快速开始

公开发行版提供两个 Windows x64 便携骨架包，包内自带独立的 Python 3.12 运行时和全部依赖，不需要在本机预先安装 Python 或 CUDA Toolkit。发行包默认提供图形化自解压 `.exe`（无需安装 7-Zip，双击后选择解压目录，完成后运行里面的 `MangaRemake.exe`），同时也提供 `.7z` 压缩包供手动解压。

| 版本 | 适用设备 | 说明 |
|---|---|---|
| CUDA 13.0 版 (`cu130`) | 支持 CUDA 13.0 驱动的 NVIDIA 显卡 | 推理速度最快。启动时会实测 GPU 推理是否可用，不可用时自动切回 CPU 并在状态栏说明原因；也可以用 `start.cmd --force-cpu` 或在设置页里手动关闭 GPU |
| CPU 版 (`cpu`) | 没有 NVIDIA 独显或纯 CPU 环境 | 压缩包约 206 MiB，不带 CUDA 运行库 |

解压到任意本地目录就能直接运行，路径里有中文、空格或方括号都可以。便携版的配置、缓存和日志全部保存在解压目录的 `config/` 和 `logs/` 里，不会改动系统环境变量或注册表。

## 安装必需模型（共 6 个文件）

受第三方模型许可条款限制，公开骨架包里不附带模型权重。使用前需要准备下面这 6 个文件并放到 `models/` 目录中：

| 文件名 | 精确大小（字节 / 约略） | 作用 | SHA-256 |
|---|---|---|---|
| `apexD1.safetensors` | `1,190,095,298`（约 1.11 GiB） | Koharu Layout 3 版面与文字/拟声词分割 | `540bcacd2f185a5427b02cb59c2652b2922eb27a81e6a45f5bc992c9070e54a6` |
| `roma.pt` | `1,095,883,548`（约 1.02 GiB） | RoMa V2 稠密局部配准细化 | `1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7` |
| `matcher_resnet50.onnx` | `93,950,654`（约 89.6 MiB） | 页面级初筛与 ResNet50 匹配特征 | `5a3b21b18feffe13ab2e939c16eae694236e9699e64046f3ea606ee017214bdb` |
| `dinov2_vits14.onnx` | `88,513,997`（约 84.4 MiB） | DINOv2 ViT-S/14 语义匹配特征 | `6266c3cd72db6953cecdcbfeab9422a9f783d96f1a4e296ba70ffbac43b54a18` |
| `xfeat_backbone.onnx` | `187,433`（约 183 KiB） | XFeat 轻量关键点特征主干 | `86d7d549b380405f208933efb5202e1584d9762f3a72e06e7ed81ca1436972e0` |
| `xfeat_backbone.onnx.data` | `2,632,324`（约 2.51 MiB） | `xfeat_backbone.onnx` 外部权重（须同目录存放） | `d4498528d37bf7c737cce9c135f9b0340d828bab7dc808339e50553ac8c1b7d9` |

### 安装方式

1. 图形化模型管理器（推荐）：直接双击 `MangaRemake.exe`。检测到缺少或损坏的模型时，程序会自动打开模型管理窗口（平时也可以从设置页进入）。点击「下载缺失模型」即可一键自动下载全部 6 个必需模型，支持断点续传。如果访问 GitHub 或 Hugging Face 较慢，也可以点「导入文件夹」从本地导入，或者填写自定义 HTTPS 镜像地址（多个地址用分号隔开）。所有文件都会先核对字节数和 SHA-256，校验通过才写入 `models\`。
2. 手动复制：把这 6 个文件直接复制到解压目录下的 `models\` 文件夹。
3. 命令行安装：在解压目录执行以下命令，同样会做大小与 SHA-256 校验并原子替换：

```cmd
:: 从本地目录安装（支持扁平目录或含 models\ 子目录）
start.cmd install-models --from "D:\path\to\your\models"

:: 从兼容的 HTTPS 镜像基地址拉取安装（支持断点续传）
start.cmd install-models --url "https://your-mirror.example/models"
```

### 启动与校验命令

```cmd
:: 桌面启动（无黑框、带程序图标，缺模型时自动打开模型管理器）
MangaRemake.exe

:: 校验 6 个模型完整性与版本号
start.cmd doctor

:: 在桌面创建带程序图标的快捷方式（加 --here 则生成在当前目录）
create-shortcut.cmd

:: 保留控制台窗口查看实时输出（排障用）
start-debug.cmd
```

双击 `MangaRemake.exe` 或不带参数运行 `start.cmd` 时，程序会走内置 `pythonw.exe` 无黑框启动；如果 6 个模型都命中本地校验缓存，会直接进主界面，不再弹出模型窗口。给 `start.cmd` 传子命令（如 `doctor`、`install-models`、`--force-cpu`）则会留在控制台同步执行。

## 平台与设备支持

| 平台 / 推理后端 | 状态 | 说明 |
|---|---|---|
| Windows x64 · NVIDIA CUDA 13.0 | 已验证 | 支持 `cu130` PyTorch 与 ONNX Runtime GPU |
| Windows x64 · CPU | 已验证 | 独立 CPU 包及 `--force-cpu` 回退模式均已验证 |
| Windows · DirectML | 已移除 | 2.0 纯 Python 版不再使用旧版 `DirectML.dll` |
| macOS / Linux | 未验证 | 源码保留了基础路径判断，但暂未实机测试，也没有提供构建包 |

## 实测性能参考

以下数据来自 `Windows 11 x64`、`NVIDIA GeForce RTX 5070 Ti Laptop GPU` 上独立便携包的实测记录（完整对比见 [`docs/migration/release-matrix.md`](docs/migration/release-matrix.md)）：

| 场景 / 指标 | CUDA 13.0 (`cu130`) | CPU (`--force-cpu`) | 说明 |
|---|---:|---:|---|
| 单页冷计算 | `1.5 ~ 1.6 s`（约 `40 页/分`） | `约 31 s` | 禁用阶段缓存的完整配准 + 分割耗时 |
| 阶段缓存命中 | `1.35 ms` | `1.21 ms` | 复核、调整外扩或重导出时直接命中内存缓存 |
| 模式切换（中位数） | `1.13 ms` | `1.09 ms` | 切换导出或蒙版视图模式 |
| 画笔交互（P95） | `16.20 ms`（`60 FPS`） | 未单测 | 编辑器画笔实时涂抹与擦除响应 |

## 从 1.x (Rust) 升级

2.0 换成了纯 Python 运行时，移除了旧版 Rust 可执行文件和 `DirectML.dll`。1.x 导出的 `.mrp` 工程文件可以直接在 2.0 里打开并继续编辑；便携版的配置存在自身目录 `config/` 下，不会读写 1.x 的旧配置。

## 常见问题

### 启动时弹出模型管理窗口，或者提示缺少或损坏模型

说明 `models\` 目录下的文件不齐或校验未通过。可以在模型管理窗口里一键下载全部 6 个必需模型，如果访问 GitHub 或 Hugging Face 较慢，也可以填写自定义 HTTPS 镜像地址或点「导入文件夹」导入本地文件，或者手动复制后运行 `start.cmd doctor`，确认输出里有 `"ok": true`。

### 没有 NVIDIA 独显，或者显卡驱动太旧

建议直接下载 CPU 版骨架包。如果已经下了 CUDA 版，启动器会自动探测 GPU 推理，不可用时自动切回 CPU 并在状态栏说明原因；也可以用 `start.cmd --force-cpu` 或在设置页关闭 GPU 加速。

### 程序闪退或推理报错怎么反馈

日志文件在解压目录的 `logs\app.log` 和 `logs\events.jsonl`。提 Issue 时把这两个文件和 `start.cmd doctor` 的输出一起附上即可。

## 从源码运行与打包

开发环境使用 `uv` 和 Python 3.12，以下命令都在 `manga-remake-py/` 目录下执行。

### 1. 安装开发依赖（CUDA 与 CPU 二选一）

```powershell
# NVIDIA CUDA 13.0
uv sync --locked --no-install-project --extra desktop --extra inference-cu130 --extra dev

# CPU
uv sync --locked --no-install-project --extra desktop --extra inference --extra dev
```

### 2. 源码启动与测试

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m manga_remake --version
.\.venv\Scripts\python.exe -m manga_remake doctor --models models
.\.venv\Scripts\python.exe -m manga_remake gui --models models

# 单元测试与验证
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe tools/verify.py --profile fast
```

### 3. 构建双版便携骨架包

```powershell
# 1) 构建独立嵌入式 Python 运行时（按需二选一或全部构建）
.\packaging\build_runtime.ps1 -Backend cu130
.\packaging\build_runtime.ps1 -Backend cpu

# 2) 组装无模型骨架包，自动编译 MangaRemake.exe、执行审计并生成校验文件（cu130 包约 1.9 GiB，在 GitHub Releases 2 GiB 单文件限制内）
#    --archive sfx 生成图形化自解压 .exe（目标机器无需 7-Zip），--archive 7z 生成常规 .7z 压缩包
.\.venv\Scripts\python.exe packaging\build.py --dest dist\v2.0.0\MangaRemake-2.0.0-win-x64-cu130 --runtime .local\runtime-cache\cu130 --backend cu130 --archive sfx
.\.venv\Scripts\python.exe packaging\build.py --dest dist\v2.0.0\MangaRemake-2.0.0-win-x64-cpu --runtime .local\runtime-cache\cpu --backend cpu --archive sfx
.\.venv\Scripts\python.exe packaging\build.py --dest dist\v2.0.0\MangaRemake-2.0.0-win-x64-cu130 --runtime .local\runtime-cache\cu130 --backend cu130 --archive 7z
.\.venv\Scripts\python.exe packaging\build.py --dest dist\v2.0.0\MangaRemake-2.0.0-win-x64-cpu --runtime .local\runtime-cache\cpu --backend cpu --archive 7z

# 3) 如果已有 .7z 压缩包，也可以直接包装为图形化自解压 .exe
.\.venv\Scripts\python.exe packaging\build.py --wrap-sfx dist\v2.0.0\MangaRemake-2.0.0-win-x64-cu130.7z
```

## 开源许可与第三方声明

本仓库的原创源码使用 MIT License（见 [`LICENSE`](LICENSE)）。Windows 便携发行包因为内置了 PyQt6 运行时，整体再分发适用 GPL-3.0（拥有商业 PyQt6/Qt 授权的情况除外）。公开发行包不包含模型权重，所有第三方依赖与上游模型条款详见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
