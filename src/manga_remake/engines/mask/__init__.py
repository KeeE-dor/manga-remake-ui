"""Post-alignment stages consume one geometric result across coverage strategies."""
from .engine import DetectionStage, MaskEngine, EnhancementStage

__all__ = ["DetectionStage", "MaskEngine", "EnhancementStage", "build_page_graph"]


def build_page_graph(manager, layout):
    """One bound P4/P5 graph, shared across preview and batch renders."""
    from ..align import AlignmentEngine
    from ..blend import BlendEngine
    from ...pipeline.stage import PipelineGraph

    stages = [AlignmentEngine(manager, layout), DetectionStage(manager, layout),
              MaskEngine(), EnhancementStage(), BlendEngine()]
    return PipelineGraph(stages, frozenset({"base_rgb", "top_rgb"}))
