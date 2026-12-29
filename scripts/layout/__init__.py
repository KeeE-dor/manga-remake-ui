"""布局分析、模型运行、图像增强、几何对齐与合成蒙版核心包。

无环依赖分层（由底向上）：
1. 基础契约与几何层：`protocol`（KHL1 协议、常量与日志）、`geometry`（紧凑 ROI 几何原语）
2. 运行时与增强层：`runtime`（RF-DETR / RoMa 模型加载与显存调度）、`enhance`（色阶、锐化与越界清理）
3. 算法编排层：`align`（RoMa 对齐、单应性/非刚性/分格仿射）、`mask`（变更墨迹证据与气泡蒙版合成）
4. 常驻入口层：`scripts/koharu_layout.py`（环境引导、预检、KHL1 stdio 循环与对外符号重导出）
"""
