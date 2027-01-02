
## 改动后测试图集实跑规范

1. **按改动类型分级触发（严禁每次都跑几百页）**：凡修改影响实际运行链路的代码，按实际风险级别选择最小闭环，遵守 **Fail-Fast 早停**（详见 [docs/testing/three-manga-benchmark.md](file:///D:/manga-remake/manga-remake-py/docs/testing/three-manga-benchmark.md)）：
   - **T0 纯文档 / 注释 / 规则**：跳过实跑，在回复中注明未修改源码即可。
   - **T1 常规工程 / UI / 编辑器 / IO / 导出 / 配置 / 调度**：执行全量 `pytest` 与 `tools/verify.py --profile fast`（若涉及导出格式变更，补充 2–3 页实图解码校验）；**禁止跑三书 GPU 基准**。
   - **T2 无损性能优化 / 显存优化 / 等价重构 / 工程 Bug 修复**（涉及 `inference/`、`layout/`、`engines/` 但宣称**逐像素零变化**）：执行 `tools/verify.py --profile full` + **L1-Fast 快速哨兵（15 页：9 页问题页 + `B5/B47/B151` + `C28/C65/C77`，~30s GPU）** 做 `0/0/0` 逐像素 A/B 验证。**15 页全 0 像素差即直接放行，不要再跑 60p 盲测或 138p 开发集**；仅当出现非零像素差时才升级排查。
   - **T3 纯蒙版后处理 / 过滤规则迭代**（未改模型前向与对齐几何）：跑 **L1-Fast（15 页，~30s GPU）** + **138 页缓存纯 CPU 回放（`~10s`，复用 `temp_kcompare_2dc9`，不烧 GPU）**；日常迭代不重跑 60p/138p GPU，仅在重大规则定稿合入前按需补一次 60p 盲测。
   - **T4 模型权重切换 / 推理数值路径 / 核心对齐大改 / 发版终验**：采用两段式早停——先跑 **L1-Fast（15 页）**，通过后再跑 **60 页三书盲测**；仅在需查 `Frm12`/`JP4` 或用户明确要求/发版终验时补跑 **138 页全量**（能用 CPU 缓存绝不重跑 GPU）。GPU 测试前须按 `parallel-development.md` 申请 `gpu` 锁。
2. **标准测试图集路径（已加入 `.gitignore`，严禁入库或修改源文件）**：
   - 快速烟雾图集底图：`D:\manga-remake\manga-remake-py\测试图集\底图`
   - 快速烟雾图集顶图：`D:\manga-remake\manga-remake-py\测试图集\顶图`
   - 三本只读漫画库（Book A 183 页 / Book B 68 页 / Book C 144 页）及 **L1-Fast 15 页快速哨兵** / 138p CPU 缓存 / 60p 盲测触发规则：详见 `docs/testing/three-manga-benchmark.md`。
   - 严禁修改或污染源测试图集与三本漫画目录，临时输出仅写入 `.local/` 或独立临时目录。
3. **标准自检命令**：
   在 `D:\manga-remake\manga-remake-py` 目录执行：
   ```powershell
   D:\Anaconda\envs\manga-env\python.exe -m pytest
   D:\Anaconda\envs\manga-env\python.exe tools/verify.py --profile fast   # T2/T3/T4 改用 --profile full
   ```
4. **验收与汇报要求**：
   - 核对测试通过数、退出码与关键阶段无异常报错或意外降级。
   - 在最终回复中如实汇报改动分级（T0–T4）、实际执行的命令与测试范围、通过用例数及退出码；若环境缺少模型或 `测试图集`，必须明确告知未执行原因，严禁静默跳过。
