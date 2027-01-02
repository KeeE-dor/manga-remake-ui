# 三本实测漫画基准与回归测试指南

本文档面向所有参与 `manga-remake-py` 开发的 Agent 与维护者，说明本机**三本只读真实漫画测试库**的位置、测试分层、评测指标、当前生产基线与标准执行方法，用于在修改匹配、对齐、版面/蒙版分割（`apexD1`）、增强或性能优化后，**验证真实效果并防止对单一画风或问题页过拟合**。

---

## 一、三本只读测试漫画库（严禁修改源文件）

> **红线**：以下三本漫画目录及辅助基准缓存目录均为**严格只读**。禁止修改、重命名、覆盖或向其目录内写入任何文件；临时脚本、输出图片与中间日志必须写入独立临时目录（如 `.local/runs/<任务名>/`，不要写入 `.local/benchmarks/`），且禁止在对话、文档或提交中暴露整页漫画原图。

| 代号 | 漫画目录 | 有效配对页数 | 底图（日文/原文） | 顶图（汉化） | 参考 `.mrp` 工程（含已对齐顶图与参考蒙版） | 画风/测试特征 |
|---|---|---:|---|---|---|---|
| **Book A** | `D:\manga\R18\[でこちんハンマー] 思春期RIOT [DL版]` | 183 | `...\日文` | `...\汉化` | `...\输出\remake\remake_projects` | 大量黑底白字、密集手绘拟声词、未改动背景日文、复杂网点与出框笔画（压力最大） |
| **Book B** | `D:\manga\R18\[さじぺん] イジメられッ娘 [DL版]` | 68 | `...\原文` | `...\汉化\[さじぺん] いじめられっ娘 (イジメられッ娘) [中国翻訳]` | `...\原文\remake\remake_projects` | 正常对白气泡为主、细网点/背景图案多，用于检验“正常图集零误伤”与对白召回稳定性 |
| **Book C** | `D:\manga\R18\[梅田ノーチラス] ぴーすふるふぇいす！ [DL版]` | 144 | `...\原文` | `...\汉化` | `...\原文\remake\remake_projects` | 高对比线稿与多汉字共享对白气泡，用于检验对白不过滤误杀与背景/框线稳定性 |

每本书底图目录下均有 `remake\match_state.json`（记录原图与汉化图的配对关系）及对应的 `*.mrp` 参考工程文件（二进制 `MRP1` 格式，内含已对齐顶图和参考蒙版）。

### 配套只读基准数据目录（本机已沉淀）

- **138 页开发基准清单**：`D:\manga-remake\manga-remake-py\.local\benchmarks\mask-handoff-b46ce\Mask-138.csv`（115 A + 9 B + 14 C，共 138 页）
- **138 页全页检测缓存与工具**：
  - `D:\manga-remake\manga-remake-py\.local\benchmarks\temp_d1_b46ce\`（`d1.py` 读取三书配对/MRP，`study.py` 指标定义，`mix4/` 参考掩码）
  - `D:\manga-remake\manga-remake-py\.local\benchmarks\temp_kcompare_2dc9\`（`common_k.py`、`judge.py` 特殊 ROI 定义、`l{key}.npz`/`j{key}.npz` 138 页全页候选与框缓存）
- **60 页三书分层盲测清单**：`D:\manga-remake\manga-remake-py\.local\benchmarks\temp_mask_blind_holdout\holdout_manifest.json` 与 `Holdout-60.csv`（每书 20 页，固定随机种子 `20270102`，与 138 页 **0 重叠**）
- **9 页问题页跟踪与参考脚本**：`D:\manga-remake\manga-remake-py\.local\benchmarks\temp_trace_9pages\`（`A24..A93.npz`、`verify_5b_all_gpu.py`、`val_w5_138.py` 等）

---

## 二、怎么测最快：按改动类型分级触发（严禁每次全跑 207 页）

> **核心原则**：**禁止把 9p + 60p + 138p（207 页）当成所有改动的默认必跑项。** 每次只跑与当前改动风险匹配的最小层级，并严格遵守 **Fail-Fast 早停**（前一层不通过直接打回，绝不继续烧 GPU）。

### 1. 改动类型 → 必跑/禁跑速查表

| 改动类型 | 典型场景 | 必跑验证 | 明确**无需/禁止**跑 | 典型耗时 |
|---|---|---|---|---|
| **T0：纯文档/规则** | `docs/`、`.agents/rules/`、注释 | 无（回复注明未改源码） | 全部单测与 GPU 实图 | 0s |
| **T1：工程/UI/IO/配置** | `ui/`、`editor/`、`export/`、`storage/`、`domain/`、流水线调度 | `pytest` + `verify.py --profile fast`（若改导出格式，加 2–3 页实图解码校验） | **禁止跑三书 GPU 基准** | ~25–35s（纯 CPU） |
| **T2：无损性能/显存优化/等价重构/Bug 修复** | 宣称**逐像素零变化**的 `layout/`、`engines/`、`inference/` 改动（如张量释放、缓存复用、设备检查、修竞态） | `pytest` + `verify.py --profile full` + **L1-Fast 快速哨兵（15 页）** 逐像素 A/B 全等（`0/0/0`） | **默认不跑 60p / 138p**（15 页全 `0/0/0` 即放行；仅在出现任意 `>0` 像素差时才升级为 T3/T4） | **~25–35s GPU** |
| **T3：纯后处理/过滤/蒙版规则迭代** | 仅改 CPU 蒙版过滤/形态学/恢复逻辑，未改模型前向与对齐几何 | 1. **L1-Fast（15 页）** GPU 端到端（~30s）；<br>2. **138 页缓存纯 CPU 回放**（复用 `temp_kcompare_2dc9`，**~10s，不用 GPU**） | **日常迭代不重跑 60p/138p GPU**；仅在规则定稿、准备合入主线时按需补一次 60p 盲测 | **~40s**（GPU 30s + CPU 10s） |
| **T4：模型权重/推理数值路径/核心对齐大改/发版终验** | 换模型、改矩阵乘形状（如 ROI `addmm`）、改 RoMa/对齐几何、跨书泛化大改或用户明确要求全测 | **两段式早停**：<br>① 先跑 **L1-Fast（15 页，~30s）**；<br>② ① 通过后再跑 **L3 60 页三书盲测**（~90–120s）；<br>③ 仅在需查 `Frm12`/`JP4` 或发版终验时补 **L2 138 页**（能用 CPU 缓存绝不重跑 GPU） | **禁止未经 L1-Fast 早停直接开跑 60p/138p**；禁止同一轮实验重复跑多遍 138p GPU | 日常 ~30s，终验 ~2 分钟 |

### 2. 四层基准体系（从快到全）

| 层级 | 数据集 | 规模 | 测什么 | 触发时机 |
|---|---|---|---|---|
| **L0 烟雾** | `manga-remake-py\测试图集` | 3–6 页 | `verify.py --profile full` 端到端可用性、模型校验与导入隔离 | T2 / T3 / T4 |
| **L1-Fast 快速哨兵（日常默认）** | **Book A 9 页问题页 + Book B 3 页 + Book C 3 页** | **15 页（~25–35s GPU）** | 覆盖全部 9 类历史疑难 ROI、zoom 复检全分支及 B/C 两书正常画风代表页（与 60p 盲测集 **0 污染**） | **T2 / T3 / T4 必跑首道闸门** |
| **L2 开发基准集（优先 CPU 缓存）** | `Mask-138.csv`（115 A + 9 B + 14 C） | 138 页（**CPU 缓存 ~10s**） | 全量 `Risk`、`+Add`、`+Era`、`Frm12`、`JP4` 与疑难窗 | T3 纯后处理用 CPU 缓存跑；GPU 全跑仅限 T4 终验/查 `Frm12`/`JP4` |
| **L3 三书盲测集（终验闸门）** | `Holdout-60`（20 A + 20 B + 20 C） | 60 页（~90–120s GPU） | 与 138 页零重叠的跨书端到端泛化，**重点检查 B/C 书正常图集零退化** | **仅 T4 重大数值/模型改动或发版终验**（且须先通过 L1-Fast） |

### 3. L1-Fast 快速哨兵集固定名单（15 页，不污染 60p 盲测集）

- **Book A 9 页定向问题页**：`A24, A33, A39, A40, A41, A42, A81, A86, A93`（见下表 ROI 清单）
- **Book B 3 页非盲测代表页**（取自 `Mask-138.csv`，与 `Holdout-60` **0 重叠**）：
  - `B5`（稀疏轻量页，`F_area=4,906, F_risk=5`）
  - `B47`（高密度对白页，`F_area=54,341, F_risk=31`）
  - `B151`（细网点高风险页，`F_area=45,612, F_risk=44`）
- **Book C 3 页非盲测代表页**（取自 `Mask-138.csv`，与 `Holdout-60` **0 重叠**）：
  - `C28`（大面积干净对白页，`F_area=325,915, F_risk=0`）
  - `C65`（Book C 最高风险压力页，`F_area=95,193, F_risk=2,227`）
  - `C77`（中大面积带局部复检代表页，`F_area=205,678, F_risk=294`）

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

- **T2 无损优化 / 等价重构 / 工程 Bug 修复（零像素差即止）**：
  1. 在 **L1-Fast（15 页）** 上对比基线与候选的 `aligned_top`、`mask`、`flattened`，确认 **15/15 页全部 `0/0/0` 像素差**，并记录耗时与峰值显存（`torch.cuda.max_memory_allocated`）；
  2. 通过即放行，**无需再跑 60 页盲测或 138 页开发集**；仅当出现任意非零像素差异时，才升级按 T3/T4 扩大排查。
- **T3 纯后处理 / 蒙版规则迭代**：
  1. **L1-Fast（15 页）**：9 页问题页 ROI 均不回退，6 页 B/C 哨兵无 `Risk`/`outM` 暴涨；
  2. **L2 138 页纯 CPU 缓存回放**（`~10s`）：`Risk`、`Frm12`、`JP4` 不恶化，`+Add`/`+Era` 不下滑；
  3. 日常迭代到此即止；重大规则定稿合入前再按需跑一次 **L3 60 页盲测**。
- **T4 模型/推理数值路径/核心对齐大改或发版终验**：
  1. 先跑 **L1-Fast（15 页）早停**：任一问题页回退或 B/C 哨兵恶化直接打回，不启动 60p/138p；
  2. 通过后再跑 **L3（60 页盲测）**：总 `Risk` 不恶化，**B/C 书无明显 `Risk`/`outM` 暴涨或 `Add`/`Era` 掉点**；
  3. 仅在涉及 `Frm12`/`JP4` 或发版终验时补跑 **L2（138 页）**（优先 CPU 缓存）。

---

## 四、如何测（标准流程与示例）

### 步骤 0：环境与 GPU 排队锁（必守）

所有 GPU 推理与实图基准前，**必须**先按 [parallel-development.md](file:///D:/manga-remake/manga-remake-py/.agents/rules/parallel-development.md) 申请 `@('gpu')` 票据，测试完成并在 `finally` 中核对 `id` 和 `owner` 后释放；**严禁同时持有文件锁等待 GPU**。

- Python 解释器：`.\.venv\Scripts\python.exe`
- 模型目录：`D:\manga-remake\manga-remake-py\models`
- 模块路径：`$env:PYTHONPATH = 'D:\manga-remake\manga-remake-py\src'`

### 方式 1：快速加载三本漫画的配对与 `.mrp` 对齐底图/顶图

```python
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\manga-remake\manga-remake-py\.local\benchmarks\temp_d1_b46ce")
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


### 方式 3：快速提速技巧与已有脚本选用

**日常快速测试 4 条提速准则**：
1. **单进程热模型 A/B 对照**：对比基线 vs 候选（尤其 T2 无损优化）时，在同一个 Python 进程里复用已加载的 `apexD1` / `RoMa` 模型实例，省掉每次 6–10 秒冷加载。
2. **持久化基线，只跑候选**：将基线 `baseline.json` 与输出数组/SHA-256 保存在独立临时目录（如 `.local/`），后续多次改动只跑候选对比，避免重复重跑基线。
3. **批测关闭阶段缓存**：在基准脚本中设 `work.runner.cache = NoopCache()`，避免多页批测对每页白算像素 SHA-256。
4. **纯后处理优先 CPU 缓存**：改 `apex_evidence` / `apex_recovery` / `apex_filter` 等纯 CPU 逻辑时，先跑 `val_w5_138.py` 复用 `temp_kcompare_2dc9` 全页缓存（~10 秒跑完 138 页），不要空烧 GPU。

本机 `D:\manga-remake\manga-remake-py\.local\benchmarks\temp_trace_9pages\` 下已有可直接参考的基准脚本（运行前请先核对脚本内 `MODELS_DIR = Path(r"D:\manga-remake\manga-remake-py\models")`）：

- **`val_w5_138.py`**（**T3 首选，~10 秒纯 CPU**）：复用 `temp_kcompare_2dc9` 全页缓存，快速评估纯后处理/过滤逻辑在 138 页上的全量指标。
- **`verify_5b_all_gpu.py`**（**仅 T4 终验用，约 2–3 分钟 GPU**）：跑完 **60 页三书盲测（分 A/B/C 汇总） + 9 页问题页端到端 `Workspace` + `测试图集` 3 页烟雾**（注意移除旧脚本的双模型切换部分）。
- **`bench_route_a_gpu.py`**（**仅 T4 全量消融/发版用**）：同一批全页检测下做多候选消融（含 **9 页 + 60 页盲测 + 138 页开发集**全套指标与 `judge.regions` 疑难 ROI 输出）。

新实验请复制为独立临时脚本运行（不要改坏已有基线脚本），并在最终汇报中如实列出：**改动分级（T0–T4）、测试范围（L1-Fast 15p / 138p CPU / 60p 盲测等）、设备与后端、基线 vs 候选关键指标（像素差 / Risk / Add / Era / outM / 耗时 / 显存）及退出码**。
