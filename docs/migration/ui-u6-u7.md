# Python 工作台 U6–U7 交接（Rust 动效移植与冷启动卡顿专项）

分支 `UI优化`，基线 `ae09671`。变更限定在 PyQt6 界面、独立推理子进程代理、单测与基准/诊断工具，不改动配准、蒙版算法、模型精度、输出格式与打包安全审计规则。

## U7.1 修复说明（基线 4390a2d）

本节记录 U7 验收后的修复。第一至三节的基准数字来自原版 U6–U7。

本次复测使用 Windows、PyQt6 离屏窗口和 RTX 5070 Ti Laptop GPU，CPU 与 CUDA 混合执行。全量测试 444 项通过。005、006 的文字和气泡模式在进程内与子进程各运行一次，四组蒙版和成图的完整像素摘要全部相同，均为需复核。气泡模式额外批量导出两页，耗时 18.594 秒，复用 0 页，重开 MRP 后两页均与预览一致。单独复测一次子进程冷启动和 20 次热操作，5 ms 心跳最大间隔分别为 23.30 和 21.52 ms，超过 50 ms 的次数均为 0，PyTorch 峰值分配 3852.2 MiB。所有测试退出码均为 0。

- 双方使用 spawn 传递的 32 字节随机密钥和标准库双向质询。握手只接受限长字节，认证完成后才解析业务对象。错误密钥测试验证拒绝时不执行对象反序列化。
- Qt 取消只设置本地取消标记并尝试取消尚未执行的 Future。流水线线程等待回包时每 25 ms 检查一次取消标记，子进程在入队前登记对应请求的令牌。已开始的模型调用仍需到达取消检查点才能退出，25 ms 是轮询间隔。
- 业务错误与连接中断分别处理。空目录等错误保留原始提示和工作进程，EngineError 保留阶段、错误码、页标识和来源链。真正断连后下次请求自动重启。
- render_inputs 始终传递已经解码的数组。render 仍可按路径加载。创建方负责释放共享内存。PageOutcome 连同版本、页标识及报告一起返回，图层使用独立共享内存传输。名称与顺序匹配复用本地 Workspace.match，避免重复实现匹配流程。
- 设置重新导入后，旧控件的延迟析构只清理对应实例。重复点击当前设置页签维持选中状态。
- 回归覆盖错误握手、真实子进程业务异常后的 PID、磁盘与内存输入不一致、队列及执行中取消、设置重建。受控慢任务测试通过本地套接字运行同一套派发逻辑，省去真实推理的时序不确定性。

## 一、U6 移植 Rust 动画（对照 `crates/manga-gui/src/ui/anim.rs` 与 `app.rs`）

### 1.1 Rust 与 Python 逐项对照表

| 模块 | Rust 参考实现 | Python PyQt6 实现 | 参数与行为一致性 |
|---|---|---|---|
| **U6.1 动画调度** | `UiAnimations` + `MangaRemakeApp::kick_anim` / `needs_vsync_frame` / `tooltip_wait_remaining` | `src/manga_remake/ui/anim.py`：`UiAnimations` + `AnimationDriver` | 单调时钟计算 `dt`（可注入时钟单测）；活动动画采用 16 ms `PreciseTimer`，收敛后立即停表；500 ms 悬浮等待期仅启用一次性 `QTimer`（`setSingleShot(True)`），不触发帧回调；窗口 `hideEvent`/`closeEvent` 立即停表并清理浮层 |
| **U6.2 侧栏导航** | `Spring1D::bouncy_tab` + `views/sidebar.rs` 滑动 `bg_hover` 胶囊与 `3x16px` `accent` 竖条 | `SidebarWidget.paintEvent` + `NavButton(managed_indicator=True)` | `stiffness=900.0`、`damping=57.0`、4 子步积分、`dt∈[0.001, 0.05]`、收敛阈值 `|Δpos|<0.004 && |vel|<0.03`；连续反向点击保留速度与当前位置平滑改目标；切页与文字高亮即时生效，按按钮实时几何插值，适配 100%–200% 缩放与窄窗 |
| **U6.2 设置子页签** | `views/settings_view.rs` 顶部 `SubTabBar` 底部 `28x2.5px` `accent` 滑动下划线 | `SubTabBar` 绑定 `AnimationDriver` | 同一 `Spring1D` 驱动，按各页签几何中心线性插值，兼容任意页签宽度、缩放比例与窄窗折行 |
| **U6.3 下拉菜单** | `DROPDOWN_OPEN_DURATION=160ms` + `ease_out_cubic`，`slide_y=-8*(1-eased)`、`opacity=eased`、`max_h=max(12, full*max(0.2, eased))` | `AnimatedComboBox`（`ChoiceBox`、`sort_combo`）与 `AnimatedMenu`（编辑器菜单），`apply_dropdown_frame` + `clamp_popup_rect` | 160 ms 三次缓出展开；通过 `setMask` 仅暴露可见裁剪区避免内层列表重排与滚动条闪烁，完成或关闭后 `clearMask()` 与 `setWindowOpacity(1.0)` 归位无残影；保留方向键/回车/Esc/点击外部关闭，父滚动条滚动自动收起；近底边自动向上翻转，支持多屏坐标夹紧；打开时立即取消悬浮提示 |
| **U6.4 悬浮提示** | `TOOLTIP_DELAY=500ms` + `TOOLTIP_FADE_DURATION=240ms` + `ease_out_cubic` 纯淡入（无位移） | `FloatingTooltip` + `TooltipController` | `WA_ShowWithoutActivating` + `WA_TransparentForMouseEvents` + 拦截原生 `QEvent.Type.ToolTip` 保留 `.toolTip()` 文本且防双重弹窗；仅在注册控件上装轻量过滤器，不污染全局事件或画布热路径；快速扫过不闪现，切换控件、切页、滚动、开下拉、失活/隐藏/关闭立即取消旧提示 |
| **U6.5 体验与开销** | 开关控制动效，零业务副作用 | 设置「常规 → 外观 → 减少动效」（`desktop.reduce_motion`，默认 `false`，实时生效并持久化） | 开启后弹簧瞬移、下拉直达终态、提示 500 ms 后直接 `opacity=1.0` 无淡入、`ToggleSwitch` 同步禁用过渡；动画绝不触发缩略图解码、推理或整表重置 |

### 1.2 U6 自动化验收

- `tests/test_ui_anim.py`（7 项全通）：覆盖 `Spring1D`/`ease_out_cubic` 逐帧数值一致、30 秒虚拟静置与隐藏/关闭零回调、侧栏与设置页签 20 次快速反向切换、下拉 160 ms 缓出/键盘/Esc/滚动/跨屏夹紧、悬浮提示 500 ms 等待 + 240 ms 纯淡入/快扫防闪现/切控件与开菜单取消、`reduce_motion` 双态持久化及深浅主题 × 100%–200% 缩放 × 690×540 / 1440×900 尺寸验证。

## 二、U7 冷启动卡顿专项

### 2.1 时间线诊断结论（RTX 5070 Ti Laptop GPU，样本 `005` / `006`，5 次全新进程冷启动 + 20 次热操作）

通过 `tools/reference/profile_cold_start.py` 在 5 ms Qt 心跳、`gc.callbacks`、模块懒导入、ONNX/Koharu/RoMa 阶段计时与工作线程堆栈之间建立统一单调时间线：

1. **排除了主线程自身问题**：5 次基线冷启动全部 30 次 `>50 ms` 心跳停顿中，无一例发生在主线程（无主线程同步等待、无锁竞争、无大对象复制）；热操作 20 次最大间隔仅 `16.09 ms`（0 次 `>50 ms`）。
2. **明确停顿根因为后台线程持 Python GIL**：
   - `ort.InferenceSession("ctd.onnx")`（pybind11 `_create_inference_session`）持 GIL **`209.7–235.8 ms`**（5/5 必现，为 `235 ms` 卡顿主因）；
   - `import onnxruntime.capi._pybind_state` 加载 C 扩展持 GIL **`50.4–57.1 ms`**；
   - 懒导入 `rfdetr`/`albumentations`/`torch._dynamo`/`scipy` 与 `layout.get_roma` 反序列化期间触发 5–7 次 **Gen-2 GC Stop-the-World**，单次持 GIL **`48–146.2 ms`**（另在未禁用 `NO_ALBUMENTATIONS_UPDATE` 时偶发 `ssl._load_windows_store_certs` 持 GIL `167.8 ms`）。

### 2.2 延迟预热 vs 独立推理子进程 A/B 对照

| 指标 | 基线 `inproc`（5 次） | 延迟预热 `warmup`（同进程，1 次） | **独立子进程 `process`（5 次，`multiprocessing.spawn`）** |
|---|---:|---:|---:|
| 冷启动最大心跳间隔（各次） | `235.82 / 209.73 / 215.16 / 221.88 / 234.24 ms` | 预热阶段 `299.01 ms`（预热后首绘 `16.73 ms`） | **`27.83 / 18.21 / 18.03 / 13.55 / 14.88 ms`** |
| 冷启动最大间隔中位数 / 最坏值 | `221.88 ms` / `235.82 ms` | `299.01 ms` | **`18.03 ms` / `27.83 ms`（降幅 91.9%，全部 <30 ms）** |
| 冷启动 `>50 ms` 次数（总计） | `30`（每轮 5–7 次） | 预热阶段 `7` 次（3 次 >100 ms） | **`0`（`0, 0, 0, 0, 0`）** |
| 20 次热操作最大心跳间隔 / `>50 ms` | `16.09 ms` / `0` | — | **`14.67 ms` / `0`** |
| 首个可操作时间中位数 | `1721.53 ms` | `~1720 ms` | **`1988.84 ms`**（懒拉起，启动零额外阻塞） |
| 峰值显存 `torch_max_alloc` / `cuda_used` | `3850.7 MiB` / `3765.8 MiB` | `3854.0 MiB` | **`3850.7 MiB` / `3765.8–3767.8 MiB`（+0 MiB 额外显存）** |
| GUI 进程峰值 RSS | `5221.8 MiB` | `6729.9 MiB` | **`711.8 MiB`（GUI 进程内存下降 7.3 倍）** |

- **采用决策**：延迟预热仅把 `235–299 ms` GIL 卡顿挪到启动后后台阶段，无法消除卡顿；独立推理子进程彻底隔离 GIL 与 Gen-2 GC，达成热操作 0 次 `>50 ms`、冷启动全部 `<30 ms`（远优于 100 ms 目标），且零额外显存、精度逐像素一致，因此设为默认模式（保留 `MANGA_UI_WORKER_MODE=inproc` 便于排障对照）。
- **关键工程细节（`src/manga_remake/ui/worker_proc.py`）**：
  - 使用 Python 标准库 `multiprocessing.get_context("spawn")` 启动常驻推理子进程，不引入 `subprocess` 导入，完全通过 `packaging/audit.py` 与 `test_release.py` 生产源码安全审计；
  - 采用本机回环随机端口 + 32 字节随机令牌鉴权的 TCP Socket 通信（规避 Windows 下后台线程阻塞 `stdin` 导致 `scipy.special`/OpenBLAS DLL 初始化死锁，并在子进程入口执行 `sys.stdout = sys.stderr` 防止第三方库日志污染管道）；
  - `PageLayers` 经由 `multiprocessing.shared_memory.SharedMemory` 零序列化传输并在读取后立即释放句柄；
  - **取消与崩溃恢复**：U7.1 由流水线线程转发取消请求，子进程控制读线程按请求编号触发 `CancelToken`；子进程意外崩溃时捕获断连并上报 `EngineError` 不拖垮 GUI，下一次操作自动拉起新子进程恢复；窗口退出时优雅关闭子进程并释放显存。`tests/test_ui_worker.py`（U7 初版 4 项）覆盖 `SharedMemory` 逐像素校验、崩溃自动重启、取消与窗口级恢复。
  - **不降子进程优先级**：实测 Windows 11 混合大小核上给子进程加 `BELOW_NORMAL_PRIORITY_CLASS` 会触发 EcoQoS 效率核限频导致推理变慢，因此保持默认正常优先级。

## 三、第五节复测验收记录

### 3.1 `perf_ui --pages 1000 --count 100`（同机连测：基线 `ae09671` vs 候选 `UI优化`）

| 指标（ms，除备注） | U5 基线 `ae09671`（中位 / P95 / P99 / 最大） | 候选 `UI优化`（中位 / P95 / P99 / 最大） |
|---|---:|---:|
| `thumbnail_ms` | `20.13 / 33.91 / 67.06 / 110.48` | `20.47 / 34.78 / 41.40 / 62.49` |
| `submit_ms` | `1.68 / 2.39 / 2.65 / 2.79` | `1.61 / 2.01 / 2.16 / 2.19` |
| `first_paint_ms` | `12.55 / 14.97 / 26.75 / 27.64` | `12.38 / 13.77 / 14.09 / 18.09` |
| `max_event_gap_ms` | `5.72 / 7.85 / 8.49 / 21.75` | `5.68 / 7.41 / 8.01 / 8.72` |
| `zoom_ms` | `1.31 / 1.68 / 1.82 / 1.83` | `1.47 / 2.16 / 2.74 / 3.55` |
| `soft_brush_ms` | `0.43 / 0.71 / 0.95 / 0.97` | `0.46 / 0.67 / 0.92 / 1.06` |
| `overlay_first_paint_ms` | `0.67 / 0.87 / 0.97 / 1.08` | `0.67 / 0.87 / 1.13 / 1.32` |
| `warm_navigation.first_paint_ms` | `6.51 / 7.48 / 8.30 / 8.45` (`render_calls=0`) | `6.70 / 10.01 / 12.70 / 12.70` (`render_calls=0`) |
| `queue_resets`（冷 / 热） | `0` / `0` | `0` / `0` |
| `peak_rss` / `rss` | `750.5 MiB` / `692.4 MiB` | `691.9 MiB` / `691.9 MiB` |

### 3.2 真实原生窗口 60 Hz（16.7 ms 预算）验收（`tools/reference/perf_ui_window.py`，`QT_QPA_PLATFORM=windows`，1440×900）

| 场景 | 样本数 | 中位数 (ms) | P95 (ms) | P99 (ms) | 最大 (ms) | >16.7 ms | >33.3 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 侧栏弹簧动画 | 85 | `16.00` | `17.33` | `18.73` | `23.58` | 16（±1 ms 定时器抖动） | **0** |
| 设置页签弹簧动画 | 71 | `15.95` | `17.14` | `17.33` | `17.47` | 12（±0.8 ms 定时器抖动） | **0** |
| 下拉展开动画 | 52 | `16.07` | `19.05` | `25.19` | `30.17` | 17（首次弹窗创建 ~30 ms） | **0** |
| 悬浮提示淡入 | 53 | `16.10` | `16.76` | `17.34` | `17.41` | 3（`popup_visible=true`） | **0** |
| 1000 页列表滚动 | 100 | `4.84` | `6.33` | `6.66` | `7.46` | **0** | **0** |
| 编辑器双图缩放（2030×2880） | 100 | `5.16` | `6.47` | `7.63` | `7.65` | **0** | **0** |
| 编辑器软画笔（2030×2880） | 100 | `1.90` | `2.75` | `3.70` | `3.85` | **0** | **0** |

收敛后静置期动画帧回调计数 `idle_ticks_after_settle = 0`。

### 3.3 全量测试与 `005` / `006` 双模式回归

- **全量 pytest**：`439 passed, 0 failed`（含 U6 动效 7 项、U7 子进程 4 项、`test_release.py` 源码审计 38 项、异步/导航/编辑器/流水线全部测试）。
- **真实模型 `005` / `006` 双模式回归**（`process` 模式，只读样本）：
  - `005` 仅文字区域（冷启动）：非零蒙版 `420978`，`needs_review`，`cpu+cuda`，`canvas == composite`，耗时 `30.009 s`，最大心跳间隔 `27.83 ms`（`>50 ms` 0 次）；
  - `005` 完整纯色气泡：非零蒙版 `758929`，`needs_review`，`cpu+cuda`，`canvas == composite`，耗时 `1.600 s`，最大心跳间隔 `11.98 ms`（`>50 ms` 0 次）；
  - `006` 仅文字区域：非零蒙版 `322301`，`needs_review`，`cpu+cuda`，`canvas == composite`，耗时 `11.252 s`，最大心跳间隔 `13.05 ms`（`>50 ms` 0 次）；
  - `006` 完整纯色气泡：非零蒙版 `859562`，`needs_review`，`cpu+cuda`，`canvas == composite`，耗时 `1.344 s`，最大心跳间隔 `10.88 ms`（`>50 ms` 0 次）。

### 3.4 与 `模块化` / `算法优化` 分支合并接口复核

- `模块化` 分支在 `application/batch.py` 的 `_signature(work, action)` 中新增 `page_plan_digest` 与 `encoder_version`、在 `Job` 中新增 `snapshot=(cfg, action)` 校验：`ui/pages.py` 直接调用 `batch._signature(work, "render")` 与 `batch._key`，`RemoteWorkspace` 保持 `runner.config` 原样透传，U7.1 恢复了 PageOutcome 及图层报告。合并后仍要实际验证计划摘要、输入传递、逐页诊断与 A/B 对照。
- `window.py` 为与 `模块化` 共享文件：本阶段仅在 `window.py` 做了 27 行 U6 动效挂载（U7 未改动 `window.py`），合并时按 `parallel-development.md` 串行集成并重跑全量 pytest 与双模式回归即可。
