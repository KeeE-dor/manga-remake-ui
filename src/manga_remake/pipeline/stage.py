"""Stage protocol, cancellation token, execution context, and static DAG validator."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import threading
from typing import Any, Protocol

from ..domain.config import ConfigV2
from ..domain.errors import EngineError, ErrorCode, PipelineStage
from ..domain.types import PageId, VersionGuard
from .cache import CacheBackend, NoopCache


class CancelToken:
    """Thread-safe cancellation token raising stage-attributed `EngineError`."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def check_cancelled(self, stage: PipelineStage, page_id: PageId | None = None) -> None:
        if self._event.is_set():
            raise EngineError(stage, ErrorCode.CANCELLED, "operation cancelled", page_id=page_id)


@dataclass(frozen=True)
class StageSpec:
    """Static declaration of a pipeline stage's contract and dependencies."""

    stage_id: str
    version: str
    pipeline_stage: PipelineStage
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    optional: bool = False
    has_passthrough: bool = False
    device_requirement: str = "cpu"
    enabled: bool = True


@dataclass
class StageContext:
    """Read-only execution context passed into each stage."""

    config: ConfigV2
    cancel_token: CancelToken = field(default_factory=CancelToken)
    cache: CacheBackend = field(default_factory=NoopCache)
    version_guard: VersionGuard | None = None
    simulated: bool = False
    diagnostics: list[str] = field(default_factory=list)
    cache_hits: int = 0


class Stage(Protocol):
    spec: StageSpec

    def run(self, inputs: dict[str, Any], ctx: StageContext) -> dict[str, Any]: ...


class PipelineGraph:
    """Validated DAG of stages ordered deterministically by topology."""

    def __init__(self, stages: list[Stage] | tuple[Stage, ...], initial_inputs: frozenset[str] = frozenset()) -> None:
        self.stages: dict[str, Stage] = {}
        self.initial_inputs = initial_inputs
        for stage in stages:
            sid = stage.spec.stage_id
            if sid in self.stages:
                raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG, f"duplicate stage_id: {sid}")
            self.stages[sid] = stage
        self.ordered_specs: tuple[StageSpec, ...] = self.validate_and_sort()

    def validate_and_sort(self) -> tuple[StageSpec, ...]:
        producers: dict[str, str] = {}
        for stage in self.stages.values():
            spec = stage.spec
            if not spec.enabled:
                if not spec.optional or not spec.has_passthrough:
                    raise EngineError(
                        PipelineStage.CONFIG,
                        ErrorCode.INVALID_CONFIG,
                        f"stage '{spec.stage_id}' cannot be disabled (optional={spec.optional}, has_passthrough={spec.has_passthrough})",
                    )
            for out_name in spec.outputs:
                if out_name in producers:
                    raise EngineError(
                        PipelineStage.CONFIG,
                        ErrorCode.INVALID_CONFIG,
                        f"duplicate output producer for '{out_name}': '{producers[out_name]}' and '{spec.stage_id}'",
                    )
                producers[out_name] = spec.stage_id

        deps: dict[str, set[str]] = {sid: set() for sid in self.stages}
        for stage in self.stages.values():
            for inp in stage.spec.inputs:
                if inp in self.initial_inputs:
                    continue
                if inp not in producers:
                    raise EngineError(
                        PipelineStage.CONFIG,
                        ErrorCode.INVALID_CONFIG,
                        f"stage '{stage.spec.stage_id}' missing input dependency '{inp}'",
                    )
                deps[stage.spec.stage_id].add(producers[inp])

        indegree = {sid: len(req) for sid, req in deps.items()}
        rev: dict[str, list[str]] = {sid: [] for sid in self.stages}
        for sid, req in deps.items():
            for parent in req:
                rev[parent].append(sid)

        queue = deque(sorted(sid for sid, deg in indegree.items() if deg == 0))
        ordered: list[StageSpec] = []
        while queue:
            sid = queue.popleft()
            ordered.append(self.stages[sid].spec)
            for child in sorted(rev[sid]):
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)

        if len(ordered) != len(self.stages):
            raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG, "pipeline graph contains a dependency cycle")
        return tuple(ordered)
