"""Post-alignment stages consume one geometric result across coverage strategies."""
from .engine import DetectionStage, MaskEngine, EnhancementStage

__all__ = ["DetectionStage", "MaskEngine", "EnhancementStage", "build_page_graph"]


def build_page_graph(manager, layout):
    """One bound P4/P5 graph, shared across preview and batch renders."""
    from ...domain.config import ConfigV2
    from ...pipeline.plan import compile_plan
    # Direct callers may switch coverage and sharpen without rebuilding the graph.
    return compile_plan(ConfigV2()).build(manager, layout, None)
