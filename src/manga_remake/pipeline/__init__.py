"""Pipeline stage contracts, cache backends, runner, and deterministic fakes."""

from .cache import (
    BoundedMemoryCache,
    CacheBackend,
    NoopCache,
    StageCacheKey,
    align_params_fingerprint,
    export_params_fingerprint,
    mask_params_fingerprint,
    match_params_fingerprint,
)
from .fakes import (
    FakeAlignStage,
    FakeBlendStage,
    FakeExportStage,
    FakeMaskStage,
    FakeMatchStage,
    build_fake_page_graph,
)
from .runner import SerialPipelineRunner, VersionedCommitSink
from .stage import CancelToken, PipelineGraph, Stage, StageContext, StageSpec

__all__ = [
    "BoundedMemoryCache",
    "CacheBackend",
    "CancelToken",
    "FakeAlignStage",
    "FakeBlendStage",
    "FakeExportStage",
    "FakeMaskStage",
    "FakeMatchStage",
    "NoopCache",
    "PipelineGraph",
    "SerialPipelineRunner",
    "Stage",
    "StageCacheKey",
    "StageContext",
    "StageSpec",
    "VersionedCommitSink",
    "align_params_fingerprint",
    "build_fake_page_graph",
    "export_params_fingerprint",
    "mask_params_fingerprint",
    "match_params_fingerprint",
]
