# 三本实测漫画基准与回归测试指南

本文档面向所有参与 `manga-remake-py` 开发的 Agent 与维护者，说明本机**三本只读真实漫画测试库**的位置、测试分层、评测指标、当前生产基线与标准执行方法，用于在修改匹配、对齐、版面/蒙版分割（`apexD1` / 旧版混合方案）、增强或性能优化后，**验证真实效果并防止对单一画风或问题页过拟合**。

---

## 一、三本只读测试漫画库（严禁修改源文件）

> **红线**：以下三本漫画目录及辅助基准缓存目录均为**严格只读**。禁止修改、重命名、覆盖或向其目录内写入任何文件；临时脚本、输出图片与中间日志必须写入独立临时目录（如 `.local/` 或 `D:\manga-remake\temp_*`），且禁止在对话、文档或提交中暴露整页漫画原图。

| 代号 | 漫画目录 | 有效配对页数 | 底图（日文/原文） | 顶图（汉化） | 参考 `.mrp` 工程（含已对齐顶图与参考蒙版） | 画风/测试特征 |
|---|---|---:|---|---|---|---|
| **Book A** | `D:\manga\R18\[でこちんハンマー] 思春期RIOT [DL版]` | 183 | `...\日文` | `...\汉化` | `...\输出\remake\remake_projects` | 大量黑底白字、密集手绘拟声词、未改动背景日文、复杂网点与出框笔画（压力最大） |
| **Book B** | `D:\manga\R18\[さじぺん] イジメられッ娘 [DL版]` | 68 | `...\原文` | `...\汉化\[さじぺん] いじめられっ娘 (イジメられッ娘) [中国翻訳]` | `...\原文\remake\remake_projects` | 正常对白气泡为主、细网点/背景图案多，用于检验“正常图集零误伤”与对白召回稳定性 |
| **Book C** | `D:\manga\R18\[梅田ノーチラス] ぴーすふるふぇいす！ [DL版]` | 144 | `...\原文` | `...\汉化` | `...\原文\remake\remake_projects` | 高对比线稿与多汉字共享对白气泡，用于检验对白不过滤误杀与背景/框线稳定性 |

每本书底图目录下均有 `remake\match_state.json`（记录原图与汉化图的配对关系）及对应的 `*.mrp` 参考工程文件（二进制 `MRP1` 格式，内含已对齐顶图和参考蒙版）。

### 配套只读基准数据目录（本机已沉淀）

- **138 页开发基准清单**：`D:\manga-remake\mask-handoff-b46ce\Mask-138.csv`（115 A + 9 B + 14 C，共 138 页）
- **138 页全页检测缓存与工具**：
  - `D:\manga-remake\temp_d1_b46ce\`（`d1.py` 读取三书配对/MRP，`study.py` 指标定义，`mix4/` 参考掩码）
  - `D:\manga-remake\temp_kcompare_2dc9\`（`common_k.py`、`judge.py` 特殊 ROI 定义、`l{key}.npz`/`j{key}.npz` 138 页全页候选与框缓存）
- **60 页三书分层盲测清单**：`D:\manga-remake\temp_mask_blind_holdout\holdout_manifest.json` 与 `Holdout-60.csv`（每书 20 页，固定随机种子 `20270102`，与 138 页 **0 重叠**）
- **9 页问题页跟踪与参考脚本**：`D:\manga-remake\temp_trace_9pages\`（`A24..A93.npz`、`verify_5b_all_gpu.py`、`val_w5_138.py` 等）

---

## 二、测什么：三层防过拟合基准体系

修改**版面检测、蒙版算法、对齐、增强、推理加速或无损重构**时，不能只拿单页肉眼验证，必须按下面三层分工测：

| 层级 | 数据集 | 规模 | 测什么 | 核心作用 |
|---|---|---|---|---|
| **L0 烟雾** | `manga-remake-py\测试图集` | 3–6 页 | 端到端 `Workspace.render_inputs`、新旧方案热切换、模型完整性与导入隔离 | 确认流水线不崩、显存释放与缓存键正确 |
| **L1 定向问题页** | Book A 9 页问题页 | 9 页 | 精准复现并回归 9 类典型疑难缺陷（见下表） | 确保历史上已修好的疑难页绝不回退 |
| **L2 开发基准集** | `Mask-138.csv`（115 A + 9 B + 14 C） | 138 页 | 全量 `Risk`、`+Add`、`+Era`、`Frm12`（12 框线）、`JP4`（4 处未改日文）、疑难窗 `A155/A161/A171/A127/A104` | 开发期快速迭代、消融对比（可复用缓存，仅跑局部裁图/后处理） |
| **L3 三书盲测集** | `Holdout-60`（20 A + 20 B + 20 C） | 60 页 | 与 138 页零重叠的跨书端到端实跑，**重点检查 B 书、C 书正常图集是否零退化** | **最终防过拟合闸门**——任何只在 L1/L2 好看、在 L3（尤其 B/C 书）变差的方案必须拒绝 |

### L1：Book A 9 页定向回归 ROI 清单

| 页码 | 问题类型 | 关键 ROI `(x0, y0, x1, y1)` | 验收标准 |
|---|---|---|---|
| **A24** | 黑底白粗字漏检（`啪噗啪噗`） | `(450, 1580, 720, 2000)` | 白字完整覆盖（`~21,313 px`），周围黑底不乱涂 |
| **A33** | 气泡左侧残留日文（`掀開` 旁） | `(1135, 1510, 1170, 1565)` | 左侧残留笔画完整覆盖（`~211 px`） |
| **A39** | 黑底白字复杂笔画（`雷…顫動`，`動` 左细笔画） | `(580, 1950, 710, 2100)`；左侧 `(615, 2020, 650, 2070)` | `P_wob` 覆盖率 ≥ 99%（`1440/1441`），`動` 左侧 `345/345` |
| **A40** | 未改动背景日文 SFX 误涂（3 处） | `(881,2086,1213,2484)` / `(1786,2257,1995,2627)` / `(1930,2613,1996,2789)` | 3 处均为 `0 px` |
| **A41** | 拟声词出框 4 处白笔画尖端未擦净（`咕啾`/`ぎち`） | 主框 `(205, 2140, 345, 2350)`；4 尖端 `[2150:2195,305:328]`、`[2185:2210,210:238]`、`[2255:2285,312:338]`、`[2312:2345,285:320]` | 4 尖端全部覆盖（约 `[309, 256, 142, 130]`），ROI 外零误增 |
| **A42** | 贴气泡未改动 SFX 误涂（`ダッ` 粘连上方气泡） | `ダッ` `(104, 2289, 324, 2805)`；上方气泡 `(104, 2033, 324, 2289)` | `ダッ` 保持低残留（`~534 px`），上方气泡完整保留（`~10,060 px`） |
| **A81** | 未改动背景日文 SFX 误涂（3 处） | `(22,22,128,156)` / `(150,54,241,163)` / `(95,163,172,326)` | 接近全清（`0 / 0 / <=3 px`） |
| **A86** | 未改动背景日文 SFX 误涂（`キッ`） | `(1873, 199, 2010, 410)` | 接近全清（`<=5 px`） |
| **A93** | 未改动背景日文 SFX 误涂（3 处） | `(786,756,1250,1365)` / `(19,2359,113,2637)` / `(31,2576,77,2729)` | 接近全清（`<=22 / 0 / 0 px`） |

---

## 三、核心评测指标与当前生产基线

### 1. 指标定义（与 `study.py` / `common_k.py` 严格一致）

设 `B`、`P` 为对齐后的底图与顶图灰度图（`uint8`），`M` 为 `.mrp` 参考蒙版，`m` 为待测算法输出的布尔蒙版：

- **`Risk`（边界/框线误伤像素，越低越好）**：
  ```python
  dil3 = lambda z: cv2.dilate(z.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
  risk_map = (m & (B < 145) & (P > 190) & dil3((B < 145) & ~m)) | (m & dil3(~m) & (P < 145) & (B > 190))
  ```
  衡量蒙版边缘切穿黑框线/线条或误涂背景暗线的风险像素数。
- **`S_add`（译文新增笔画召回，越高越好）**：
  `S_add = M & (P < 140) & (cv2.erode(B, ellipse7) > 200)`，统计 `count(S_add & m)`（以及相对旧基准 `g_ref` 的 `+Add` / `-Add`）。
- **`S_era`（原文擦除笔画召回，越高越好）**：
  `S_era = M & (B < 140) & (cv2.erode(P, ellipse7) > 200)`，统计 `count(S_era & m)`（以及 `+Era` / `-Era`）。
- **`outM`（参考蒙版外溢出像素，越低越稳）**：`count(m & ~M)`，用于捕获大块未改动背景日文或画面误涂（如某单页暴涨数千像素即提示明显幻觉）。
- **`Frm12` / `JP4`**（138 页专属）：`judge.regions` 中 12 处框线风险总和（越低越好）与 4 处未改动日文误涂像素（越低越好）。
- **无损优化专项指标（若改动宣称“质量零影响”）**：必须对输出 `mask` / `flattened` 做 **`np.array_equal(old, new)` 逐像素全等校验**（或记录最大绝对误差与不一致像素数）。

### 2. 当前生产基线（`apexD1 + 强制局部放大复检`，`python-modular` `e8fcce7`）

| 基准集 | Risk（↓） | 召回 / 收益（↑） | 关键安全指标 | 说明 |
|---|---:|---|---|---|
| **L1：9 页问题页** | — | `A39=1440/1441`（左 `345/345`）；`A41` 4 尖端 `[309,256,142,130]` | `A40/81/86/93` 全部清零，`A42 ダッ=534` | 9/9 全部通过 |
| **L3：60 页三书盲测** | **`5,185`**（CTD 为 `7,107`，降 **27.0%**） | 相对无复检 `dAdd=+1,097`, `dEra=+1`（0 页掉召回） | **B 书 `Risk=246, outM=11,895`**；**C 书 `Risk=1,148, outM=135,853`** | B/C 两本正常图集 0 负影响，热态均耗 ~`1.34s/页`（RTX 5070 Ti） |
| **L2：138 页开发集** | **`24,474`**（CTD 为 `32,952`） | `+Add=32,221`, `+Era=30,386`, `-Add=47`, `-Era=13` | `Frm12=9`, `JP4=1,383`, `ROI[20]=549`, `calls=151` | 疑难 ROI 全保住 |

### 3. 验收准入门槛（Gate）

- **算法/模型/后处理改动**：
  1. L1（9 页）：不得破坏任意已修 ROI；
  2. L3（60 页盲测）：总 `Risk` 不得恶化，**B 书 / C 书不得出现明显 `Risk`、`outM` 暴涨或 `Add`/`Era` 掉点**；
  3. L2（138 页）：`Risk`、`Frm12`、`JP4` 不得回退，`+Add`/`+Era` 不得明显下滑。
- **纯性能/无损重构改动**：抽样覆盖三书（至少各 5–10 页或全 60 页盲测）验证 `mask` 与 `flattened` 逐像素一致，同时记录冷/热态耗时与峰值显存（`torch.cuda.max_memory_allocated`）。

---

## 四、如何测（标准流程与示例）

### 步骤 0：环境与 GPU 排队锁（必守）

所有 GPU 推理与实图基准前，**必须**先按 [parallel-development.md](file:///D:/manga-remake/manga-remake-py/.agents/rules/parallel-development.md) 申请 `@('gpu')` 票据，测试完成并在 `finally` 中核对 `id` 和 `owner` 后释放；**严禁同时持有文件锁等待 GPU**。

- Python 解释器：`D:\Anaconda\envs\manga-env\python.exe`
- 模型目录：`D:\manga-remake\manga-remake-py\models`
- 模块路径：`$env:PYTHONPATH = 'D:\manga-remake\manga-remake-py\src'`

### 方式 1：快速加载三本漫画的配对与 `.mrp` 对齐底图/顶图

```python
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\manga-remake\temp_d1_b46ce")
import d1

# 1. 遍历三本书（A=183页, B=68页, C=144页）
for bk in ("A", "B", "C"):
    print(bk, len(d1.allpairs[bk]))

# 2. 读取单页：原图路径 a_path、汉化图路径 b_path、参考工程 m_path
a_path, b_path, m_path = d1.allpairs["A"][39]
base_rgb = d1.rgb(a_path)                  # 原图 uint8 RGB
aligned_top_rgb, ref_mask, edited = d1.prior(m_path, top_only=False)  # 已对齐顶图 + 参考蒙版
```

### 方式 2：端到端实跑 `Workspace`（测匹配/对齐/分割/增强/混合完整链路）

当改动涉及**对齐、增强、混合、流水线缓存或配置切换**（不只是蒙版后处理）时，直接走真实 `Workspace.render_inputs`：

```python
from pathlib import Path
from manga_remake.application.workflow import Pair, Workspace
from manga_remake.domain.config import AlgorithmId as Id, ConfigV2, MaskConfig
from manga_remake.domain.types import CropRegion, PageRef, PairDecision
from manga_remake.pipeline import CancelToken

models_dir = Path(r"D:\manga-remake\manga-remake-py\models")
cfg = ConfigV2(mask=MaskConfig(model_id=Id.MASK_APEX_D1, roma_refine=True))

work = Workspace(cfg, models=models_dir)
try:
    rref = PageRef("raw", a_path.name, a_path.stem, "raw_39", CropRegion.FULL, path=a_path)
    tref = PageRef("top", b_path.name, b_path.stem, "top_39", CropRegion.FULL, path=b_path)
    pair = Pair(rref, tref, PairDecision.manual(rref.page_id, tref.page_id))
    out = work.render_inputs(pair, CancelToken(), dict(base_rgb=base_rgb, top_rgb=d1.rgb(b_path)))
    assert out.error is None and out.layers is not None
    mask_bool = out.layers.mask > 0
finally:
    work.close()
```

> 切换测试旧版混合方案时，只需修改 `work.runner.config = ConfigV2(mask=MaskConfig(model_id=Id.MASK_HYBRID_TEXT_BUBBLE, roma_refine=True))`，即可在同进程内验证双方案互不干扰。

### 方式 3：直接复用/派生已有三书基准脚本

本机 `D:\manga-remake\temp_trace_9pages\` 下已有可直接参考的基准脚本（运行前请先核对脚本内 `MODELS_DIR = Path(r"D:\manga-remake\manga-remake-py\models")`）：

- **`verify_5b_all_gpu.py`**：一次跑完 **60 页三书盲测（分 A/B/C 汇总） + 9 页问题页端到端 `Workspace` + `测试图集` 3 页烟雾与新旧方案切换**（约 2–3 分钟）。
- **`bench_route_a_gpu.py`**：同一批全页检测下做多候选消融（含 **9 页 + 60 页盲测 + 138 页开发集**全套指标与 `judge.regions` 疑难 ROI 输出）。
- **`val_w5_138.py`**：纯 CPU 快速复用 `temp_kcompare_2dc9` 全页缓存，在 ~10 秒内遍历 **138 页开发集**评估纯后处理/过滤逻辑改动。

新实验请复制为独立临时脚本运行（不要改坏已有基线脚本），并在最终汇报中如实列出：**测试范围（9p / 60p / 138p）、设备与后端、基线 vs 候选的关键指标（Risk / Add / Era / outM / 耗时 / 显存）及退出码**。
