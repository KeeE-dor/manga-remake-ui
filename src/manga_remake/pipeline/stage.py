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
    passthrough: tuple[tuple[str, str], ...] = ()
    nullable: tuple[str, ...] = ()
    port_types: tuple[tuple[str, str], ...] = ()
    coord_space: str = "base_aligned"
    reorder_group: str = ""
    serial_port: tuple[str, str] | None = None
    lock_reason: str = ""

    def validate_ports(self):
        if not set(self.nullable).issubset(self.outputs):
            raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG, f"{self.stage_id}: unknown nullable port")
        types = dict(self.port_types)
        if self.serial_port is not None:
            if (not isinstance(self.serial_port, tuple) or len(self.serial_port) != 2
                    or self.serial_port[0] not in self.inputs or self.serial_port[1] not in self.outputs):
                raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG,
                                  f"{self.stage_id}: invalid serial_port {self.serial_port!r}")
            in_p, out_p = self.serial_port
            if (in_p in types or out_p in types) and types.get(in_p) != types.get(out_p):
                raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG,
                                  f"{self.stage_id}: incompatible serial_port types for {in_p} -> {out_p}")
        if self.enabled and not self.passthrough:
            return
        routes = dict(self.passthrough)
        if any(types.get(src) != types.get(dst) for dst, src in routes.items()):
            raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG, "Incompatible bypass types")
        valid = (self.optional and self.has_passthrough and bool(routes)
                 and len(routes) == len(self.passthrough) and routes.keys() == set(self.outputs)
                 and set(routes.values()).issubset(self.inputs))
        if not valid:
            raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG,
                              f"{self.stage_id}: incomplete or invalid bypass mapping")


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
    refresh: bool = False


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
            spec.validate_ports()
            for out_name in spec.outputs:
                if out_name in producers or out_name in self.initial_inputs:
                    raise EngineError(
                        PipelineStage.CONFIG,
                        ErrorCode.INVALID_CONFIG,
                        f"duplicate output producer for '{out_name}': '{producers.get(out_name, 'input')}' and '{spec.stage_id}'",
                    )
                producers[out_name] = spec.stage_id

        types = {}
        for stage in self.stages.values():
            for port, kind in stage.spec.port_types:
                if port not in stage.spec.inputs + stage.spec.outputs or types.setdefault(port, kind) != kind:
                    raise EngineError(PipelineStage.CONFIG, ErrorCode.INVALID_CONFIG, f"Incompatible port {port}")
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
