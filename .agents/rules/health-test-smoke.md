
## 改动后测试图集实跑规范

1. **触发条件与分层策略**：凡修改影响实际运行链路的代码（`src/manga_remake/` 下的匹配、对齐、分割、混合、导出、存储、UI/编辑器或推理服务），在提交代码前，必须执行对应级别的回归验证：
   - **常规工程 / UI / IO / 配置改动**：执行全量 `pytest` 与轻量校验 `tools/verify.py --profile fast`（覆盖导入隔离、单测与模型清单校验）。
   - **模型推理 / 对齐 / 蒙版算法改动**（`src/manga_remake/inference/`、`layout/`、`engines/`）：执行完整校验 `tools/verify.py --profile full`（含模型 SHA-256、ONNX 会话烟雾与 `测试图集` 检查），并按 [docs/testing/three-manga-benchmark.md](file:///D:/manga-remake/manga-remake-py/docs/testing/three-manga-benchmark.md) 使用**三本只读漫画库**执行分层定量回归（9 页问题页 + 60 页三书盲测 + 138 页开发集，确保问题页不回退且 B/C 正常图集零负影响；GPU 测试前须按 `parallel-development.md` 申请 `gpu` 锁）。
   - 仅改动文档、注释或 `.agents/rules/` 且未修改源码时可跳过实跑，但须在回复中明确说明。
2. **标准测试图集路径（已加入 `.gitignore`，严禁入库或修改源文件）**：
   - 快速烟雾图集底图：`D:\manga-remake\manga-remake-py\测试图集\底图`
   - 快速烟雾图集顶图：`D:\manga-remake\manga-remake-py\测试图集\顶图`
   - 三本完整实测漫画库（Book A `思春期RIOT` 183 页 / Book B `イジメられッ娘` 68 页 / Book C `ぴーすふるふぇいす！` 144 页）及 9p / 60p 盲测 / 138p 基准跑法：详见 `docs/testing/three-manga-benchmark.md`。
   - 严禁修改或污染源测试图集与三本漫画目录，临时输出仅写入 `.local/` 或独立临时目录。
3. **标准自检命令**：
   在 `D:\manga-remake\manga-remake-py` 目录执行：
   ```powershell
   D:\Anaconda\envs\manga-env\python.exe -m pytest
   D:\Anaconda\envs\manga-env\python.exe tools/verify.py --profile fast   # 算法/推理改动改用 --profile full
   ```
4. **验收与汇报要求**：
   - 核对测试通过数、退出码与关键阶段无异常报错或意外降级。
   - 在最终回复中如实汇报实际执行的命令、模式（`fast` / `full`）、通过用例数与退出码；若环境缺少模型或 `测试图集`，必须明确告知未执行原因，严禁静默跳过。
