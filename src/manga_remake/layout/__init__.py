"""布局分析、模型运行、图像增强、几何对齐与 apexD1 蒙版合成核心包。

无环依赖分层（由底向上）：
1. 基础契约与几何层：`protocol`（选项常量与日志）、`geometry`（紧凑 ROI 几何原语）
2. 运行时与增强层：`runtime`（RoMa 加载与显存调度）、`apex_model` / `apex_runtime`（apexD1 模型与运行时）、`enhance`（色阶、锐化与越界清理）
3. 算法编排层：`align`（RoMa 对齐、单应性/非刚性/分格仿射）、`apex_evidence` / `apex_filter` / `apex_recovery` / `apex_recheck` / `apex_mask`（单模型双图变化蒙版与局部放大复检）
"""
