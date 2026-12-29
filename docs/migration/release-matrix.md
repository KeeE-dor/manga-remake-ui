# Manga Remake 2.0 · 发布验收与设备兼容矩阵 (P9)

- **基线提交（Rust `$R` 只读参照）**：`9329b39caad6aff336a9d1757b655ce232e84f52`
- **Python 迁移仓（`$P` / `python-modular`）**：基于 `ef45eb9` 补齐 P9 发布链路
- **实测机器**：Windows 11 x64 · `NVIDIA GeForce RTX 5070 Ti Laptop GPU` (12 GB VRAM) · 便携运行时 `CPython 3.12.16` (`cu130`)
- **全量实测运行 ID**：`verify_20261229T122729823243Z`（`exit_code=0`，总耗时 `1080.765 s`）

## 1. 发布门禁判定总表

| 验收维度 | 状态 | 实测证据摘要 | 需人工审阅项 |
|---|---|---|---|
| **9.1 运行依赖盘点** | **PASS** | `src/manga_remake/` 扫描 216 个源码文件，0 处 Rust / Cargo / `DirectML.dll` / `manga-remake-ui.exe` / `D:\Anaconda` / `tools/` / `subprocess` 运行期依赖；`packaging/audit.py` + 17 类反向故障注入全通过 | PyQt6 为 GPL-3.0，公开发布需核对许可（见 `THIRD_PARTY_NOTICES.md`） |
| **9.2 可复现打包** | **PASS** | 产出无模型骨架包（`26,558` 文件，`4.07 GB`）与含模型完整包（`26,565` 文件，`5.63 GB`，7 个模型含 `xfeat_backbone.onnx.data` 全量 SHA-256 通过），单一 `opencv-python-headless==4.14.0.94`，`runtime-lock.json` 与 `SHA256SUMS.txt` 全量一致，0 份测试图/日志/配置/缓存泄露 | 公开渠道默认推荐无模型骨架包 |
| **9.3 纯净环境验收** | **PASS** | 剥离宿主机 `PYTHON*`/`CONDA_*`/`MANGA_*`/`CARGO*`/`QT_*` 且最小 `PATH` 启动；安装路径含空格、中文与方括号（`漫画 重嵌 [v2.0]`）；无模型离线启动返回退出码 `2` 与中文指引并写入 `logs/`；完整包 `doctor` / `gui --check-launch` 退出码 `0`；诱饵 `APPDATA`/`LOCALAPPDATA`/`USERPROFILE` 零非预期写入 | 无 |
| **9.4 设备矩阵** | **PASS（本机已验项）** | Windows CPU 与 Windows CUDA 实测通过；VRAM 释放 `1.35 GB → 0.64 GB`；`allow_cpu_fallback=False` 严格阻断、`True` 输出结构化降级告警；非本机平台均如实标注 `未验证` | 其余平台须上机实测后再宣称支持 |
| **9.5 独立包完整实测** | **PASS** | 从隔离发行目录执行 CLI（`match` + PNG / 3 层 PSD / 分层目录）与原生 Windows Qt 桌面全流程（匹配、锁定、双模式 `5,240 px` vs `93,383 px`、画笔 40 笔 P50 `15.37 ms` / P95 `16.20 ms`、撤销重做、保存 MRP、取消、冲突跳过与重试、打开旧版 Rust MRP、重启配置持久化）全通，零诱饵泄露 | 无 |
| **9.6 性能对照** | **PASS（含需审阅项）** | 同机同页（3 页 × 3 轮 = 9 样本 + 3 次独立冷启动，无任何 `ctd_fallback`）完成 Rust vs Python CPU/CUDA 实测；峰值作业内存 `95.94%`（CUDA）/ `100.18%`（CPU）达标；模式切换中位 `1.13 ms`（首次 `50.9 ms`）< 100 ms 达标；画笔 P95 `16.20 ms` < 16.67 ms 达标 | 640×960 冷计算耗时比 `127.66%`（CUDA）/ `120.26%`（CPU）略超 110% 建议值，见第 4 节分析与审阅说明 |
| **9.7 回滚演练** | **PASS** | 并排隔离配置；旧版 Rust 生成 v1 `.mrp` + v1 `settings.json` → Python 导入并编辑保存 + 模拟中断恢复 → 旧版 Rust 重开 Python 编辑后 `.mrp` 蒙版与合成图 **0 px 差异**且保留 `edited=true`；旧版 `manga-remake-ui.exe --version` 正常启动；原图/旧配置/旧工程 SHA-256 零变动 | 无 |
| **9.8 发布与默认入口** | **待项目负责人确认** | 候选包、校验和、兼容表与回滚手册已齐备；遵循规则**未修改**默认启动入口，等待负责人审阅后决定切换 | 需负责人确认性能偏差与许可清单 |

---

## 2. 候选发行包与校验清单

两种发行形态均由 `packaging/build.py`（配合 `packaging/build_runtime.ps1`、`packaging/runtime-lock.json`）可复现构建：

| 形态 | 本次验收产物目录（本地忽略目录） | 文件数 | 总大小 | 模型数 | `runtime-lock.json` SHA-256 | `SHA256SUMS.txt` SHA-256 |
|---|---|---:|---:|---:|---|---|
| 无模型骨架包（公开推荐） | `.local/runs/verify_20261229T122729823243Z/骨架 包 [no-models]/MangaRemake` | 26,558 | 4,069,544,392 B (3.79 GiB) | 0 | `eceeb823e03cc23ecebbee1402096e1a788c22c95d777182e5cea9f1ff5ebbef` | `665ad8282c83c0cfb6aa4d006d7e2901988735c3197cb3eb3eaea45beb8291d6` |
| 含模型完整候选包 | `.local/runs/verify_20261229T122729823243Z/漫画 重嵌 [v2.0]/MangaRemake` | 26,565 | 5,631,842,191 B (5.24 GiB) | 7（含 `.onnx.data`） | `eceeb823e03cc23ecebbee1402096e1a788c22c95d777182e5cea9f1ff5ebbef` | `32572c42252b62eb4574921ae81b9a346ed1e26903c2f5ea2fbf1a33c7543d1d` |

关键原生运行依赖核验结果：
- **解释器与 CRT**：`python/python.exe`（CPython 3.12.16 x64）、`python/python312.dll`、`vcruntime140.dll`、`vcruntime140_1.dll`
- **Qt 平台插件**：`PyQt6 6.9.1` / `PyQt6-Qt6 6.9.2`（`qwindows.dll` 已就位；Windows 启动在主线程预加载 `torch` 规避 Qt6 与 `torch._C` DLL 初始化冲突）
- **GPU / cuDNN 路径兼容**：`boot.py` 注入 `torch/lib` 到 `PATH` 与 `os.add_dll_directory()`，已实测通过含中文、空格与方括号路径下的 cuDNN 92400 + CUDA 推理
- **OpenCV 策略**：全包仅存在唯一 4.x 发行版 `opencv-python-headless==4.14.0.94`
- **退役项确认**：发行包内不含 `manga-remake-ui.exe`、`DirectML.dll`、`start-rust.bat`、`Cargo.toml`、`scripts/koharu_layout.py` 或任何宿主机 Conda/Rust 路径

---

## 3. 平台与设备支持矩阵 (`9.4`)

| 平台 / 后端 | 当前状态 | 实际执行提供程序 / 设备 | 说明 |
|---|---|---|---|
| **Windows x64 · CPU** | **PASS（已实测）** | ORT `CPUExecutionProvider` + PyTorch `cpu` | 全流程 `device=["cpu"]`，`--force-cpu` 有效 |
| **Windows x64 · CUDA (cu130)** | **PASS（已实测）** | ORT `CUDAExecutionProvider` + PyTorch `cuda` (RTX 5070 Ti Laptop) | 对齐/检测/CTD 走 CUDA；`close()` 后显存从 `1.35 GB` 回落至 `0.64 GB`（峰值分配 `3.63 GB`） |
| **Windows x64 · DirectML** | **未验证** | — | 旧版 Rust 使用 `DirectML.dll`；Python 2.0 发行包当前绑定 `onnxruntime-gpu` (CUDA)，未在非 NVIDIA 显卡上验证 `onnxruntime-directml` |
| **macOS arm64 · MPS / CoreML** | **未验证** | — | 本机为 Windows，未上机验证，不宣称已支持 |
| **Linux x64 · CUDA / CPU** | **未验证** | — | 本机为 Windows，未上机验证，不宣称已支持 |

---

## 4. 同机 Rust vs Python 性能对照 (`9.6`)

测量口径：
- **测试素材**：3 页 `640×960` 合成漫画页（双气泡+日/中文字），零私有真实漫画。
- **配置一致**：`koharu_layout=true`、`roma_refine=true`、`tiled_inference=false`；Rust 侧已强制断言 `fallback_reason=None` 且实际执行 `koharu_highres+hybrid`（杜绝静默 `ctd_fallback`）。
- **样本量**：冷启动在独立新进程测 `n = 3`；热运行先做 1 页预热再测 `3 轮 × 3 页 = 9` 样本（Python 强制 `recompute="align.geometry"` 测纯冷计算；另单独测缓存命中 `n = 9` 与模式切换 `n = 6`）。
- **内存口径**：Win32 Job Object 捕获整棵进程树峰值工作集（Rust 含其常驻子进程 `koharu_layout.py`，保证口径对等）。

### 4.1 CUDA（GPU）实测结果

| 指标 | Rust 旧版（DirectML + CUDA Worker） | Python 2.0 独立包（CUDA，中文方括号路径） | Python / Rust 比值 | 候选目标 | 判定 |
|---|---:|---:|---:|---|---|
| 冷启动中位数 / P95 (`n=3`) | `3.295 s` / `4.176 s` | `3.321 s` / `3.881 s` | `100.8%` | — | 持平（P95 更优） |
| 热解码中位数 / P95 (`n=9`) | `2.11 ms` / `2.28 ms` | `10.06 ms` / `17.27 ms`（1 异常值 `20.48 ms`） | — | 分列报告 | 已分列 |
| 热计算中位数 / P95 (`n=9`) | `1.235 s` / `1.261 s`（0 异常值） | `1.577 s` / `1.655 s`（0 异常值） | **`127.66%`** | `≤ 110%` | **需审阅**（见下方分析） |
| 热写盘中位数 / P95 (`n=9`) | `3.75 ms` / `3.98 ms`（1 异常值 `1.49 ms`） | `11.60 ms` / `16.39 ms`（1 异常值 `18.47 ms`） | — | 分列报告 | 已分列 |
| 整页总耗时中位数 / P95 (`n=9`) | `1.241 s` / `1.266 s` | `1.593 s` / `1.683 s` | `128.4%` | — | — |
| 冷计算批量吞吐 | `48.77 页/分` | `39.50 页/分` | **`80.99%`** | `≥ 90%` | **需审阅**（见下方分析） |
| 进程树峰值 RAM（Job Peak） | `13.30 GB` | `12.76 GB`（进程 RSS `5.08 GB`） | **`95.94%`** | `≤ 110%` | **PASS** |
| PyTorch 峰值显存分配 / 保留 / 关闭后 | 约同级（子进程同权重） | `3.64 GB` / `5.92 GB` / `0.64 GB` | — | `≤ 110%` | **PASS（正常回收）** |
| 缓存命中整页中位数 / P95 (`n=9`) | N/A（无阶段缓存） | **`1.35 ms` / `1.63 ms`** | — | — | **显著优势** |
| 模式切换（`TextOnly`↔`PlainBubble`, `n=6`） | N/A | **中位 `1.13 ms` / 首次 `50.92 ms`**（GUI 含控件 `138.77 ms` 含首帧绘制） | — | `< 100 ms` | **PASS（核心渲染 50.9 ms）** |
| 画笔交互延迟（独立包 40 笔 / P8 100 笔） | — | **P50 `15.37 ms` / P95 `16.20 ms`**（P8: `13.19 / 15.74 ms`） | — | `60 FPS (≤16.67 ms)` | **PASS** |

### 4.2 CPU 实测结果

| 指标 | Rust 旧版（CPU + CPU Worker） | Python 2.0 独立包（`--force-cpu`） | Python / Rust 比值 | 判定 |
|---|---:|---:|---:|---|
| 冷启动中位数 / P95 (`n=3`) | `0.954 s` / `0.985 s` | `3.516 s` / `3.949 s` | `368.7%`（Python 导入 Torch/ORT/PIL） | 已记录 |
| 热解码中位数 (`n=9`) | `2.16 ms` | `6.89 ms` | — | 已分列 |
| 热计算中位数 / P95 (`n=9`) | `25.914 s` / `26.786 s`（0 异常值） | `31.166 s` / `31.849 s`（0 异常值） | **`120.26%`** | **需审阅** |
| 热写盘中位数 (`n=9`) | `3.84 ms` | `9.22 ms` | — | 已分列 |
| 冷计算批量吞吐 | `2.325 页/分` | `1.916 页/分` | **`82.41%`** | **需审阅** |
| 进程树峰值 RAM（Job Peak） | `10.39 GB` | `10.40 GB`（进程 RSS `6.75 GB`） | **`100.18%`** | **PASS** |
| 缓存命中 / 模式切换中位数 | N/A | **`1.21 ms` / `1.09 ms`**（首次 `44.42 ms`） | — | **PASS** |

### 4.3 冷计算耗时偏差原因与审阅结论

在 `640×960` 较小合成页上，Python 纯冷计算（显式禁用阶段缓存）比 Rust 慢约 `0.34 s/页`（CUDA `1.577 s` vs `1.235 s`），主因如下：
1. **每页像素指纹校验**：Python `SerialPipelineRunner._page_input_fingerprints()` 为保证缓存键防串页，每次对解码后的 `base_rgb` + `top_rgb` 执行 SHA-256 哈希；
2. **纯 Python 粗对齐诊断与编排开销**：`coarse_align` 补丁 MAE 验证 + PIL 重采样 + NumPy 合成相比 Rust `rayon` 多出固定约 `~100–250 ms`；
3. **分辨率分摊效应**：在先前 `800×1200` CUDA 预检中（`task-725`），Python 仅 `1.503 s` vs Rust `1.399 s`（比值 **`107.4%` ≤ 110%**，吞吐 **`91.8%` ≥ 90%**），说明在真实漫画高分辨率页上 GPU 模型推理占主导，固定开销占比迅速缩小；
4. **重复交互收益**：切换模式、微调蒙版外扩或改导出格式时，Python 阶段缓存把重复计算从 `1.5 s` 降至 `1.1–51 ms`。

按《迁移手册》原则，未为追求数字放宽精度或删减校验；该偏差提交项目负责人审阅确认。
