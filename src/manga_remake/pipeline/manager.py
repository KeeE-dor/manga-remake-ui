"""Pure-Python pipeline manager: stage inspection, reordering, cost planning, presets, A/B diff, and diagnostics."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple, Sequence

import numpy as np

from ..domain.config import AlgorithmId as Id, ConfigV2
from ..domain.errors import PipelineStage, warning_requires_review
from ..domain.types import PageBusinessStatus, PageLayers, PageOutcome, PairDecision, StageReport
from ..inference.device import emit_inference_log as log
from ..paths import app_root_dir, portable_config_dir
from ..storage.files import atomic, digest, json_bytes, read_json
from .cache import StageCacheKey, export_params_fingerprint, match_params_fingerprint
from .operations import OWNERS, SLOTS
from .plan import BUILTINS, Registry, TEMPLATE, apply_preset, compile_plan, export_preset, rebind_serial_chain
from .runner import _params_hash_for_stage
from .stage import StageSpec

PIPELINE_GROUPS: tuple[tuple[str, str, str], ...] = (
    ("matching", "匹配", "Matching"),
    ("align", "对齐", "Alignment"),
    ("mask", "蒙版", "Masking"),
    ("enhance", "增强", "Enhancement"),
    ("output", "合成与导出", "Blend & Export"),
)

_STAGE_META: dict[str, tuple[str, str, str, str]] = {
    "match.pages": ("matching", "页面匹配", "Page Matching", "必需的页面匹配阶段，决定底图与译图的配对关系"),
    "align.geometry": ("align", "几何对齐", "Geometry Alignment", "必需的几何对齐阶段，为后续分割和合成提供底图坐标系输入"),
    "mask.detect_top": ("align", "译图版面检测", "Top Layout Detection", "必需的译图版面检测阶段，为蒙版生成提供对齐后文本/气泡证据"),
    "mask.coverage": ("mask", "蒙版覆盖生成", "Mask Coverage", "必需的蒙版生成阶段，决定替换区域与保留底图边界"),
    "enhance.top": ("enhance", "顶图源选择", "Select Top Source", "必需的顶图源选择阶段，统一正常与回退路径的增强输入"),
    "enhance.sharpen": ("enhance", "译图锐化", "Top Sharpen", ""),
    "enhance.filter": ("enhance", "串行增强滤镜", "Serial Filter", ""),
    "enhance.clean_oob": ("enhance", "越界像素清理", "Clean Out-of-Bounds", "必需的越界像素清理阶段，防止对齐越界区域出现异常边缘"),
    "blend.soft_alpha": ("output", "柔和 Alpha 合成", "Soft Alpha Blend", "必需的图层合成阶段，负责生成最终拼合结果与可编辑图层"),
    "export": ("output", "导出编码", "Export Encoder", "必需的导出编码阶段，负责输出图像或工程文件"),
}

_INVALID_NAME_CHARS = frozenset('<>:"/\\|?*')


class SubOperationSummary(NamedTuple):
    op_slot: str
    current_impl: str
    current_ver: str
    available_impls: tuple[str, ...]
    last_op_record: dict[str, Any] | None


class InputSourceInfo(NamedTuple):
    port_name: str
    producer: str
    port_type: str
    coord_space: str
    effective_bypass_source: str | None


class OutputConsumerInfo(NamedTuple):
    port_name: str
    consumers: tuple[str, ...]


@dataclass(frozen=True)
class StageSummary:
    group: str
    slot: str
    title_cn: str
    title_en: str
    enabled: bool
    optional: bool
    required_locked: bool
    lock_reason: str
    implementation: str
    available_implementations: tuple[str, ...]
    params_summary: str
    last_elapsed_ms: float | None
    last_device: str | None
    cache_status: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    passthrough: tuple[tuple[str, str], ...]
    coord_space: str
    reorder_group: str
    serial_port: tuple[str, str] | None
    sub_operations: list[SubOperationSummary]


@dataclass(frozen=True)
class DependencyInfo:
    slot: str
    input_sources: list[InputSourceInfo]
    output_consumers: list[OutputConsumerInfo]
    downstream_slots: tuple[str, ...]
    affected_pages_count: int
    affected_summary_cn: str
    affected_summary_en: str


@dataclass(frozen=True)
class ReorderDecision:
    allowed: bool
    reason_cn: str
    reason_en: str
    new_order: tuple[str, ...]


@dataclass(frozen=True)
class RecomputePlan:
    reused_stages: tuple[str, ...]
    recompute_stages: tuple[str, ...]
    bypassed_stages: tuple[str, ...]
    export_only: bool
    match_affected: bool
    plan_digest_before: str
    plan_digest_after: str


@dataclass(frozen=True)
class PresetEntry:
    preset_id: str
    name: str
    source: str
    readonly: bool
    path: Path | None
    data: dict[str, Any]
    digest: str


@dataclass(frozen=True)
class ABStageRow:
    slot: str
    algorithm_a: str
    algorithm_b: str
    device_a: str
    device_b: str
    elapsed_ms_a: float | None
    elapsed_ms_b: float | None
    cache_hit_a: bool | None
    cache_hit_b: bool | None
    differs: bool


@dataclass(frozen=True)
class ABComparison:
    label_a: str
    label_b: str
    total_px: int
    mask_px_a: int
    mask_px_b: int
    coverage_pct_a: float
    coverage_pct_b: float
    mask_diff_px: int
    only_a_px: int
    only_b_px: int
    result_diff_px: int
    elapsed_ms_a: float
    elapsed_ms_b: float
    cache_hits_a: int
    cache_hits_b: int
    stage_rows: tuple[ABStageRow, ...]
    first_diff_stage: str | None


@dataclass(frozen=True)
class PageDiagnostics:
    actual_route: str | None
    align_route: str | None
    raw_objs: int | None
    top_objs: int | None
    prior_used: bool | None
    prior_px: int | None
    prior_in_valid_px: int | None
    valid_pct: float | None
    mask_px: int | None
    oob_px: int | None
    rooms: int | None
    recovered_ink_px: int | None
    oob_plain_px: int | None
    is_empty_mask: bool
    reason_code: str
    reason_cn: str
    reason_en: str
    missing_stats: tuple[str, ...]
    needs_review: bool
    pair_status: str


def _probe_service(cfg: ConfigV2) -> SimpleNamespace:
    return SimpleNamespace(requested_device="auto" if cfg.resource.use_gpu_directml else "cpu")


def _build_lightweight(cfg: ConfigV2, registry: Registry = BUILTINS):
    plan = compile_plan(cfg, registry=registry)
    svc = _probe_service(cfg)
    return plan, plan.build(svc, svc, cfg)


def _report_slot(report: StageReport) -> str:
    st = report.stage
    if st == PipelineStage.MATCH:
        return "match.pages"
    if st == PipelineStage.ALIGN:
        return "align.geometry"
    if st == PipelineStage.BLEND:
        return "blend.soft_alpha"
    if st == PipelineStage.EXPORT:
        return "export"
    if st == PipelineStage.SEGMENT:
        if report.actual_algorithm in ("detect_top", "skip_top") or report.requested_algorithm == "mask.detect_top":
            return "mask.detect_top"
        return "mask.coverage"
    if st == PipelineStage.ENHANCE:
        if report.actual_algorithm == "sharpen" or report.requested_algorithm == "enhance.sharpen":
            return "enhance.sharpen"
        if (report.actual_algorithm == "clean_oob" or report.requested_algorithm == "enhance.clean_oob"
                or "sharpen" in report.details):
            return "enhance.clean_oob"
        if report.requested_algorithm == "enhance.top" and report.actual_algorithm == "enhance.top":
            return "enhance.top"
        return report.requested_algorithm
    return report.requested_algorithm


def _index_reports_by_slot(reports: Sequence[StageReport] | None) -> dict[str, StageReport]:
    indexed: dict[str, StageReport] = {}
    for rep in reports or ():
        indexed[_report_slot(rep)] = rep
    return indexed


def _available_impls(registry: Registry, slot: str, *, include_builtin: bool = False) -> tuple[str, ...]:
    items = [m["implementation"] for m in registry.describe() if m["slot"] == slot]
    if include_builtin:
        ordered = ["builtin", *(i for i in items if i != "builtin")]
        return tuple(dict.fromkeys(ordered))
    return tuple(dict.fromkeys(items))


def _params_summary(cfg: ConfigV2, slot: str) -> str:
    if slot == "match.pages":
        return f"{cfg.matching.matcher_id} / thr={cfg.matching.similar_threshold:.2f} / hungarian={'on' if cfg.matching.use_hungarian_matching else 'off'}"
    if slot == "align.geometry":
        return f"{cfg.align.algorithm_id} / warp={cfg.align.roma_warp_mode.name} / roma={'on' if cfg.mask.roma_refine else 'off'}"
    if slot == "mask.detect_top":
        return f"koharu={'on' if cfg.mask.koharu_layout else 'off'} / roma={'on' if cfg.mask.roma_refine else 'off'}"
    if slot == "mask.coverage":
        mode = cfg.mask.coverage_impl or cfg.mask.mask_coverage.name
        return f"{cfg.mask.model_id} / {mode} / expand={cfg.mask.mask_expand.name}"
    if slot == "enhance.sharpen":
        return cfg.align.top_sharpen.name.lower()
    if slot == "enhance.clean_oob":
        return "base_aligned_oob_clean"
    if slot == "blend.soft_alpha":
        return cfg.output.blend_id
    if slot == "export":
        return f"{cfg.output.exporter_id} / {cfg.output.output_format.value} / q={cfg.output.jpeg_quality}"
    return ""


def _sub_operations(slot: str, cfg: ConfigV2, registry: Registry, report: StageReport | None) -> list[SubOperationSummary]:
    selected = {r[0]: (r[1], r[2]) for r in cfg.operations}
    records = {rec["slot"]: rec for rec in (report.details.get("operations", ()) if report else ()) if isinstance(rec, dict) and "slot" in rec}
    out: list[SubOperationSummary] = []
    for op_slot in SLOTS.get(slot, ()):
        cur_impl, cur_ver = selected.get(op_slot, ("builtin", "1"))
        out.append(SubOperationSummary(
            op_slot=op_slot,
            current_impl=cur_impl,
            current_ver=cur_ver,
            available_impls=_available_impls(registry, op_slot, include_builtin=True),
            last_op_record=records.get(op_slot),
        ))
    return out


def _cache_status(enabled: bool, slot: str, report: StageReport | None, recompute: RecomputePlan | None) -> str:
    if not enabled:
        return "bypass"
    if recompute is not None and slot in recompute.recompute_stages:
        return "recompute"
    if report is not None:
        return "hit" if report.cache_hit else "computed"
    return "idle"


def _make_summary(
    slot: str,
    spec: StageSpec,
    impl: str,
    cfg: ConfigV2,
    registry: Registry,
    report: StageReport | None,
    recompute: RecomputePlan | None,
) -> StageSummary:
    group, title_cn, title_en, default_lock = _STAGE_META.get(slot, ("enhance", slot, slot, ""))
    lock_reason = spec.lock_reason or ("" if spec.optional else default_lock)
    return StageSummary(
        group=group,
        slot=slot,
        title_cn=title_cn,
        title_en=title_en,
        enabled=spec.enabled,
        optional=spec.optional,
        required_locked=not spec.optional,
        lock_reason=lock_reason,
        implementation=impl,
        available_implementations=_available_impls(registry, slot),
        params_summary=_params_summary(cfg, slot),
        last_elapsed_ms=float(report.elapsed_ms) if report is not None else None,
        last_device=report.device if report is not None else None,
        cache_status=_cache_status(spec.enabled, slot, report, recompute),
        inputs=spec.inputs,
        outputs=spec.outputs,
        passthrough=spec.passthrough,
        coord_space=spec.coord_space,
        reorder_group=spec.reorder_group,
        serial_port=spec.serial_port,
        sub_operations=_sub_operations(slot, cfg, registry, report),
    )


def inspect_pipeline(
    cfg: ConfigV2,
    *,
    reports: Sequence[StageReport] | None = None,
    baseline_cfg: ConfigV2 | None = None,
    registry: Registry = BUILTINS,
) -> list[StageSummary]:
    """Build ordered grouped summaries across matching, align, mask, enhance, and output."""
    plan, graph = _build_lightweight(cfg, registry)
    recompute = plan_recompute_cost(baseline_cfg, cfg, registry=registry) if baseline_cfg is not None else None
    by_slot = _index_reports_by_slot(reports)
    impl_by_slot = {m.slot: m.implementation for m in plan.modules}

    match_spec = StageSpec("match.pages", "1", PipelineStage.MATCH, ("raw_pages", "top_pages"),
                           ("pair_decisions",), coord_space="batch", lock_reason=_STAGE_META["match.pages"][3])
    export_spec = StageSpec("export", "1", PipelineStage.EXPORT, ("layers",), ("exported_files",),
                            coord_space="base_aligned", lock_reason=_STAGE_META["export"][3])

    summaries = [_make_summary("match.pages", match_spec, cfg.matching.matcher_id, cfg, registry,
                               by_slot.get("match.pages"), recompute)]
    for spec in graph.ordered_specs:
        summaries.append(_make_summary(spec.stage_id, spec, impl_by_slot[spec.stage_id], cfg, registry,
                                       by_slot.get(spec.stage_id), recompute))
    summaries.append(_make_summary("export", export_spec, cfg.output.exporter_id, cfg, registry,
                                   by_slot.get("export"), recompute))
    return summaries


def _resolve_bypass_source(port: str, producers: dict[str, StageSpec]) -> str | None:
    prod = producers.get(port)
    if prod is None or prod.enabled:
        return None
    cur_port = port
    visited: set[str] = set()
    while cur_port in producers and not producers[cur_port].enabled and cur_port not in visited:
        visited.add(cur_port)
        routes = dict(producers[cur_port].passthrough)
        if cur_port not in routes:
            break
        cur_port = routes[cur_port]
    upstream = producers.get(cur_port)
    return f"{upstream.stage_id}:{cur_port}" if upstream is not None else f"external:{cur_port}"


def _count_affected_pages(pairs: Sequence[Any], slot: str) -> int:
    if slot == "match.pages":
        return len(pairs)
    count = 0
    for item in pairs:
        dec = getattr(item, "decision", item)
        if isinstance(dec, PairDecision) and dec.matched_page is not None and not dec.excluded:
            count += 1
    return count


def _downstream_slots(all_specs: list[StageSpec], by_id: dict[str, StageSpec],
                      consumers_by_port: dict[str, list[str]], slot: str) -> tuple[str, ...]:
    if slot == "match.pages":
        return tuple(s.stage_id for s in all_specs[1:])
    seen: set[str] = set()
    queue = deque([slot])
    while queue:
        cur = queue.popleft()
        for out in by_id[cur].outputs:
            for nxt in consumers_by_port.get(out, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
    return tuple(s.stage_id for s in all_specs if s.stage_id in seen)


def _impact_summary(slot: str, affected: int, edited_count: int) -> tuple[str, str]:
    if slot == "export":
        return (f"仅影响 {affected} 页导出编码，无需重算前序推理阶段",
                f"Export only for {affected} paired page(s); no upstream recompute")
    if slot == "match.pages":
        return (f"将影响 {affected} 页匹配关系及后续全部页面渲染",
                f"Affects matching for {affected} page(s) and all downstream renders")
    if edited_count > 0:
        return (f"将影响 {affected} 页渲染（其中 {edited_count} 页含手动编辑，重嵌前需确认）",
                f"Affects {affected} paired page(s) ({edited_count} manually edited)")
    return f"将影响 {affected} 页渲染", f"Affects {affected} paired page(s)"


def describe_dependencies(
    cfg: ConfigV2,
    slot: str,
    *,
    pairs: Sequence[Any] = (),
    edited_count: int = 0,
    registry: Registry = BUILTINS,
) -> DependencyInfo:
    """Inspect input producers, output consumers, downstream stages, and page impact for `slot`."""
    _, graph = _build_lightweight(cfg, registry)
    match_spec = StageSpec("match.pages", "1", PipelineStage.MATCH, ("raw_pages", "top_pages"),
                           ("pair_decisions",), coord_space="batch")
    export_spec = StageSpec("export", "1", PipelineStage.EXPORT, ("layers",), ("exported_files",),
                            coord_space="base_aligned")
    all_specs = [match_spec, *graph.ordered_specs, export_spec]
    by_id = {s.stage_id: s for s in all_specs}
    if slot not in by_id:
        raise ValueError(f"Unknown pipeline slot: {slot}")

    producers = {out: s for s in all_specs for out in s.outputs}
    port_types = {p: t for s in all_specs for p, t in s.port_types}
    consumers_by_port: dict[str, list[str]] = {}
    for s in all_specs:
        for inp in s.inputs:
            consumers_by_port.setdefault(inp, []).append(s.stage_id)

    target = by_id[slot]
    input_sources = [
        InputSourceInfo(
            port_name=inp,
            producer=producers[inp].stage_id if inp in producers else "external",
            port_type=port_types.get(inp, "any"),
            coord_space=producers[inp].coord_space if inp in producers else target.coord_space,
            effective_bypass_source=_resolve_bypass_source(inp, producers),
        )
        for inp in target.inputs
    ]
    output_consumers = [OutputConsumerInfo(out, tuple(consumers_by_port.get(out, ()))) for out in target.outputs]
    downstream = _downstream_slots(all_specs, by_id, consumers_by_port, slot)
    affected = _count_affected_pages(pairs, slot)
    cn, en = _impact_summary(slot, affected, edited_count)
    return DependencyInfo(slot, input_sources, output_consumers, downstream, affected, cn, en)


class _SpecOnlyStage:
    def __init__(self, spec: StageSpec) -> None:
        self.spec = spec

    def run(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        return {k: None for k in self.spec.outputs}


def _stream_type(spec: StageSpec) -> tuple[bool, str | None]:
    if spec.serial_port is None:
        return False, None
    in_p, out_p = spec.serial_port
    pt = dict(spec.port_types)
    if pt.get(in_p) != pt.get(out_p):
        return False, None
    return True, pt.get(in_p)


def _check_crossed_stage(src: StageSpec, src_pt: str | None, other: StageSpec) -> ReorderDecision | None:
    sid = src.stage_id
    if other.coord_space != src.coord_space:
        return ReorderDecision(
            False,
            f"坐标空间不匹配：'{sid}' ({src.coord_space}) 与 '{other.stage_id}' ({other.coord_space})",
            f"Coordinate space mismatch: '{sid}' ({src.coord_space}) vs '{other.stage_id}' ({other.coord_space})",
            (),
        )
    if other.serial_port is not None:
        ok, other_pt = _stream_type(other)
        if not ok or other_pt != src_pt:
            return ReorderDecision(
                False,
                f"端口类型不匹配：'{sid}' ({src_pt}) 与 '{other.stage_id}' ({other_pt})",
                f"Port type mismatch: '{sid}' ({src_pt}) vs '{other.stage_id}' ({other_pt})",
                (),
            )
    if other.reorder_group != src.reorder_group:
        return ReorderDecision(
            False,
            f"违反依赖顺序：'{sid}' 只能在串行组 '{src.reorder_group}' 内移动，不能越过 '{other.stage_id}'",
            f"Dependency order violation: '{sid}' cannot cross '{other.stage_id}' outside '{src.reorder_group}'",
            (),
        )
    if other.serial_port is None:
        return ReorderDecision(
            False,
            f"端口类型不匹配：'{other.stage_id}' 缺少串行端口声明",
            f"Port type mismatch: '{other.stage_id}' missing serial_port",
            (),
        )
    return None


def analyze_reorder(specs: Sequence[StageSpec], stage_id: str, target_index: int) -> ReorderDecision:
    """Evaluate whether moving `stage_id` to `target_index` is valid, with specific conflict reasons."""
    spec_list = list(specs)
    src_index = next((i for i, s in enumerate(spec_list) if s.stage_id == stage_id), None)
    if src_index is None:
        return ReorderDecision(False, f"未找到阶段 '{stage_id}'", f"Unknown stage '{stage_id}'", ())
    if not (0 <= target_index < len(spec_list)):
        return ReorderDecision(
            False,
            f"目标位置 {target_index} 超出范围 (0..{len(spec_list) - 1})",
            f"Target index {target_index} out of range (0..{len(spec_list) - 1})",
            (),
        )
    src = spec_list[src_index]
    if not src.reorder_group:
        cn = f"必需阶段 '{stage_id}' 不可调整顺序（{src.lock_reason or '固定拓扑边界'}）" if not src.optional else f"阶段 '{stage_id}' 未声明可重排串行组"
        return ReorderDecision(False, cn, f"Stage '{stage_id}' is non-reorderable", ())
    src_ok, src_pt = _stream_type(src)
    if src.serial_port is None or not src_ok:
        return ReorderDecision(False, f"阶段 '{stage_id}' 缺少有效串行端口声明", f"Stage '{stage_id}' has invalid serial_port", ())

    group_ids = tuple(s.stage_id for s in spec_list if s.reorder_group == src.reorder_group)
    if target_index == src_index:
        return ReorderDecision(True, "位置未变化", "Position unchanged", group_ids)

    lo, hi = min(src_index, target_index), max(src_index, target_index)
    for idx in range(lo, hi + 1):
        if idx != src_index:
            conflict = _check_crossed_stage(src, src_pt, spec_list[idx])
            if conflict is not None:
                return conflict

    candidate = list(spec_list)
    candidate.insert(target_index, candidate.pop(src_index))
    new_group_order = tuple(s.stage_id for s in candidate if s.reorder_group == src.reorder_group)
    try:
        rebind_serial_chain([_SpecOnlyStage(s) for s in spec_list], new_group_order)
    except ValueError as exc:
        return ReorderDecision(False, f"依赖顺序冲突：{exc}", f"Dependency order violation: {exc}", ())
    return ReorderDecision(True, f"允许移动 '{stage_id}' 至位置 {target_index}", f"Allowed moving '{stage_id}' to index {target_index}", new_group_order)


def legal_reorder_positions(specs: Sequence[StageSpec], stage_id: str) -> tuple[int, ...]:
    """Return only target indices where moving `stage_id` passes all reorder checks."""
    return tuple(i for i in range(len(specs)) if analyze_reorder(specs, stage_id, i).allowed)


def apply_reorder(
    cfg: ConfigV2,
    stage_id: str,
    target_index: int,
    *,
    specs: Sequence[StageSpec] | None = None,
    registry: Registry = BUILTINS,
) -> ConfigV2:
    """Validate and apply a legal stage reorder to `cfg.stage_order`."""
    active_specs = list(specs) if specs is not None else list(_build_lightweight(cfg, registry)[1].ordered_specs)
    decision = analyze_reorder(active_specs, stage_id, target_index)
    if not decision.allowed:
        raise ValueError(decision.reason_en)
    updated = replace(cfg, stage_order=decision.new_order)
    if specs is None:
        compile_plan(updated, registry=registry)
    return updated


def changes_geometry_or_mask(old_cfg: ConfigV2, new_cfg: ConfigV2, *, registry: Registry = BUILTINS) -> bool:
    """Return True iff the immutable render plan digest changed between configs."""
    return compile_plan(old_cfg, registry=registry).digest != compile_plan(new_cfg, registry=registry).digest


def _graph_stage_keys(graph: Any, cfg: ConfigV2) -> dict[str, str]:
    producers: dict[str, str] = {}
    keys: dict[str, str] = {}
    for spec in graph.ordered_specs:
        stage = graph.stages[spec.stage_id]
        fp = getattr(stage, "params_fingerprint", None)
        parents = tuple(f"{name}:{producers.get(name, 'input')}" for name in spec.inputs)
        cache_key = StageCacheKey(
            stage_id=spec.stage_id,
            stage_version=repr((spec.version, spec.enabled, spec.passthrough, spec.outputs, spec.nullable, spec.port_types)),
            input_fingerprints=("base", "top"),
            crop_region="full",
            coord_space=spec.coord_space,
            model_digest=spec.stage_id,
            params_hash=fp(cfg) if fp else _params_hash_for_stage(spec.pipeline_stage, cfg),
            upstream_keys=parents,
            device_key=spec.device_requirement,
        )
        key_digest = cache_key.digest()
        keys[spec.stage_id] = key_digest
        producers.update(dict.fromkeys(spec.outputs, key_digest))
    return keys


def plan_recompute_cost(
    baseline_cfg: ConfigV2,
    candidate_cfg: ConfigV2,
    *,
    registry: Registry = BUILTINS,
) -> RecomputePlan:
    """Predict exact reused, recomputed, and bypassed stages matching `SerialPipelineRunner._stage_key`."""
    plan_before, graph_before = _build_lightweight(baseline_cfg, registry)
    plan_after, graph_after = _build_lightweight(candidate_cfg, registry)
    keys_before = _graph_stage_keys(graph_before, baseline_cfg)
    keys_after = _graph_stage_keys(graph_after, candidate_cfg)

    match_ops_before = sorted(r for r in baseline_cfg.operations if OWNERS.get(r[0]) == "match.pages")
    match_ops_after = sorted(r for r in candidate_cfg.operations if OWNERS.get(r[0]) == "match.pages")
    match_affected = (
        match_params_fingerprint(baseline_cfg) != match_params_fingerprint(candidate_cfg)
        or match_ops_before != match_ops_after
    )

    reused: list[str] = []
    recompute: list[str] = []
    bypassed: list[str] = []
    (recompute if match_affected else reused).append("match.pages")

    page_recomputed = False
    for spec in graph_after.ordered_specs:
        if not spec.enabled:
            bypassed.append(spec.stage_id)
        elif keys_after[spec.stage_id] != keys_before.get(spec.stage_id):
            recompute.append(spec.stage_id)
            page_recomputed = True
        else:
            reused.append(spec.stage_id)

    export_changed = export_params_fingerprint(baseline_cfg) != export_params_fingerprint(candidate_cfg)
    if export_changed or page_recomputed:
        recompute.append("export")
    else:
        reused.append("export")

    export_only = (not match_affected) and (not page_recomputed) and export_changed
    return RecomputePlan(
        reused_stages=tuple(reused),
        recompute_stages=tuple(recompute),
        bypassed_stages=tuple(bypassed),
        export_only=export_only,
        match_affected=match_affected,
        plan_digest_before=plan_before.digest,
        plan_digest_after=plan_after.digest,
    )


def _validate_preset_name(name: str) -> str:
    cleaned = name.strip() if isinstance(name, str) else ""
    if not cleaned or cleaned in (".", "..") or any(ord(c) < 32 or c in _INVALID_NAME_CHARS for c in cleaned):
        raise ValueError(f"Invalid preset name: {name!r}")
    return cleaned


def _fallback_builtin_presets() -> dict[str, dict[str, Any]]:
    return {
        "text": {
            "schema_version": 1,
            "template": TEMPLATE,
            "name": "text",
            "overrides": [
                {"slot": "mask.coverage", "implementation": "builtin.text_only", "version": "1"},
                {"slot": "enhance.sharpen", "enabled": False},
            ],
        },
        "bubble": {
            "schema_version": 1,
            "template": TEMPLATE,
            "name": "bubble",
            "overrides": [
                {"slot": "mask.coverage", "implementation": "builtin.plain_bubble", "version": "1"},
                {"slot": "enhance.sharpen", "enabled": False},
            ],
        },
    }


class PresetStore:
    """Built-in and portable user preset manager with atomic validated persistence."""

    def __init__(self, user_dir: Path | None = None, *, builtin_dir: Path | None = None) -> None:
        root = app_root_dir()
        cfg_dir = portable_config_dir(root) if root is not None else None
        self.user_dir = Path(user_dir) if user_dir is not None else ((cfg_dir / "presets") if cfg_dir else Path("config/presets"))
        self.builtin_dir = Path(builtin_dir) if builtin_dir is not None else ((root / "presets") if root is not None else None)

    def _entry_from_data(self, preset_id: str, data: dict[str, Any], source: str, path: Path | None) -> PresetEntry:
        normalized = apply_preset(ConfigV2(), data)
        plan = compile_plan(normalized)
        name = str(data.get("name") or (path.stem if path is not None else preset_id))
        return PresetEntry(preset_id, name, source, source == "builtin", path, dict(data), plan.digest)

    def list_presets(self) -> list[PresetEntry]:
        entries: list[PresetEntry] = [
            self._entry_from_data("builtin:compat_default", export_preset(ConfigV2(), "兼容默认", include_params=True), "builtin", None)
        ]
        found_builtin: set[str] = set()
        if self.builtin_dir is not None and self.builtin_dir.is_dir():
            for path in sorted(self.builtin_dir.glob("*.json")):
                try:
                    data = read_json(path)
                    entries.append(self._entry_from_data(f"builtin:{path.stem}", data, "builtin", path))
                    found_builtin.add(path.stem)
                except (OSError, ValueError) as exc:
                    log("warning", "builtin_preset_skipped", file=path.name, error=str(exc))
        for stem, fallback in _fallback_builtin_presets().items():
            if stem not in found_builtin:
                entries.append(self._entry_from_data(f"builtin:{stem}", fallback, "builtin", None))
        if self.user_dir.is_dir():
            for path in sorted(self.user_dir.glob("*.json")):
                try:
                    data = read_json(path)
                    entries.append(self._entry_from_data(f"user:{path.stem}", data, "user", path))
                except (OSError, ValueError) as exc:
                    log("warning", "user_preset_skipped", file=path.name, error=str(exc))
        return entries

    def load_preset(self, path_or_id: str | Path) -> PresetEntry:
        if isinstance(path_or_id, Path) or (isinstance(path_or_id, str) and Path(path_or_id).is_file()):
            path = Path(path_or_id)
            return self._entry_from_data(f"file:{path.stem}", read_json(path), "user", path)
        key = str(path_or_id)
        for entry in self.list_presets():
            if entry.preset_id == key or entry.name == key or entry.preset_id in (f"builtin:{key}", f"user:{key}"):
                return entry
        raise FileNotFoundError(f"Preset not found: {path_or_id}")

    def save_preset(self, name: str, cfg: ConfigV2, *, overwrite: bool = False, include_params: bool = True) -> PresetEntry:
        safe = _validate_preset_name(name)
        data = export_preset(cfg, name=safe, include_params=include_params)
        plan = compile_plan(apply_preset(ConfigV2(), data))
        path = self.user_dir / f"{safe}.json"
        if path.exists() and not overwrite:
            raise FileExistsError(path.name)
        previous = digest(path) if overwrite and path.exists() else None
        atomic(path, json_bytes(data), previous)
        log("info", "preset_saved", name=safe, digest=plan.digest[:12])
        return PresetEntry(f"user:{path.stem}", safe, "user", False, path, data, plan.digest)

    def duplicate_preset(self, source_preset: PresetEntry | dict[str, Any] | str | Path, new_name: str, *, overwrite: bool = False) -> PresetEntry:
        safe = _validate_preset_name(new_name)
        if isinstance(source_preset, PresetEntry):
            src_data = dict(source_preset.data)
        elif isinstance(source_preset, dict):
            src_data = dict(source_preset)
        else:
            src_data = dict(self.load_preset(source_preset).data)
        src_data["name"] = safe
        plan = compile_plan(apply_preset(ConfigV2(), src_data))
        path = self.user_dir / f"{safe}.json"
        if path.exists() and not overwrite:
            raise FileExistsError(path.name)
        previous = digest(path) if overwrite and path.exists() else None
        atomic(path, json_bytes(src_data), previous)
        log("info", "preset_duplicated", name=safe, digest=plan.digest[:12])
        return PresetEntry(f"user:{path.stem}", safe, "user", False, path, src_data, plan.digest)

    @staticmethod
    def apply_entry(entry: PresetEntry, base_cfg: ConfigV2) -> ConfigV2:
        cfg = apply_preset(base_cfg, entry.data)
        compile_plan(cfg)
        return cfg

    def import_preset(self, path: str | Path, base_cfg: ConfigV2) -> tuple[ConfigV2, dict[str, Any]]:
        data = read_json(Path(path))
        cfg = apply_preset(base_cfg, data)
        compile_plan(cfg)
        log("info", "preset_imported", name=str(data.get("name", Path(path).stem)))
        return cfg, data

    def export_preset_file(self, path: str | Path, name: str, cfg: ConfigV2, *, overwrite: bool = False, include_params: bool = True) -> Path:
        safe = _validate_preset_name(name)
        target = Path(path)
        data = export_preset(cfg, name=safe, include_params=include_params)
        compile_plan(apply_preset(ConfigV2(), data))
        if target.exists() and not overwrite:
            raise FileExistsError(target.name)
        previous = digest(target) if overwrite and target.exists() else None
        atomic(target, json_bytes(data), previous)
        return target

    @staticmethod
    def default_config(base_cfg: ConfigV2) -> ConfigV2:
        default = ConfigV2()
        matching = replace(
            default.matching,
            raw_dir=base_cfg.matching.raw_dir,
            candidate_dir=base_cfg.matching.candidate_dir,
            recursive=base_cfg.matching.recursive,
            raw_recursive=base_cfg.matching.raw_recursive,
            top_recursive=base_cfg.matching.top_recursive,
        )
        output = replace(default.output, output_root=base_cfg.output.output_root)
        return replace(default, matching=matching, output=output)


def _effective_mask_bool(layers: PageLayers | None) -> np.ndarray | None:
    if layers is None:
        return None
    if layers.mask is None:
        return np.ones(layers.base.shape[:2], dtype=bool)
    return layers.mask > 0


def _report_signature(report: StageReport | None) -> tuple[Any, ...]:
    if report is None:
        return ()
    ops = tuple((r.get("slot"), r.get("implementation"), r.get("version"))
                for r in report.details.get("operations", ()) if isinstance(r, dict))
    keys = ("mask_px", "oob_px", "rooms", "coverage", "expand", "sharpen", "route")
    vals = tuple((k, report.details.get(k)) for k in keys if k in report.details)
    return (report.requested_algorithm, report.actual_algorithm, report.fallback_reason, report.warning_codes, ops, vals)


def _compare_layer_metrics(la: PageLayers | None, lb: PageLayers | None) -> tuple[int, int, int, int, int, int]:
    mask_a, mask_b = _effective_mask_bool(la), _effective_mask_bool(lb)
    if mask_a is not None and mask_b is not None:
        if mask_a.shape != mask_b.shape:
            raise ValueError(f"A/B mask dimensions differ: {mask_a.shape} vs {mask_b.shape}")
        flat_a = la.flattened if la.flattened is not None else la.base
        flat_b = lb.flattened if lb.flattened is not None else lb.base
        return (
            int(mask_a.size),
            int(np.count_nonzero(mask_a)),
            int(np.count_nonzero(mask_b)),
            int(np.count_nonzero(mask_a & ~mask_b)),
            int(np.count_nonzero(mask_b & ~mask_a)),
            int(np.count_nonzero(np.any(flat_a != flat_b, axis=2))),
        )
    total_px = int(mask_a.size) if mask_a is not None else (int(mask_b.size) if mask_b is not None else 0)
    px_a = int(np.count_nonzero(mask_a)) if mask_a is not None else 0
    px_b = int(np.count_nonzero(mask_b)) if mask_b is not None else 0
    return total_px, px_a, px_b, px_a, px_b, 0


def _compare_stage_rows(reports_a: Sequence[StageReport], reports_b: Sequence[StageReport]) -> tuple[tuple[ABStageRow, ...], str | None]:
    rep_a, rep_b = _index_reports_by_slot(reports_a), _index_reports_by_slot(reports_b)
    rows: list[ABStageRow] = []
    first_diff: str | None = None
    for slot in dict.fromkeys([*rep_a.keys(), *rep_b.keys()]):
        ra, rb = rep_a.get(slot), rep_b.get(slot)
        differs = _report_signature(ra) != _report_signature(rb)
        if differs and first_diff is None:
            first_diff = slot
        rows.append(ABStageRow(
            slot=slot,
            algorithm_a=ra.actual_algorithm if ra else "-",
            algorithm_b=rb.actual_algorithm if rb else "-",
            device_a=ra.device if ra else "-",
            device_b=rb.device if rb else "-",
            elapsed_ms_a=float(ra.elapsed_ms) if ra else None,
            elapsed_ms_b=float(rb.elapsed_ms) if rb else None,
            cache_hit_a=ra.cache_hit if ra else None,
            cache_hit_b=rb.cache_hit if rb else None,
            differs=differs,
        ))
    return tuple(rows), first_diff


def compare_ab_outcomes(
    outcome_a: PageOutcome,
    outcome_b: PageOutcome,
    label_a: str = "A",
    label_b: str = "B",
) -> ABComparison:
    """Compare two page outcomes read-only across masks, pixels, timings, and first differing stage."""
    total_px, px_a, px_b, only_a, only_b, res_diff = _compare_layer_metrics(outcome_a.layers, outcome_b.layers)
    stage_rows, first_diff = _compare_stage_rows(outcome_a.reports, outcome_b.reports)
    return ABComparison(
        label_a=label_a,
        label_b=label_b,
        total_px=total_px,
        mask_px_a=px_a,
        mask_px_b=px_b,
        coverage_pct_a=round(100.0 * px_a / max(1, total_px), 3),
        coverage_pct_b=round(100.0 * px_b / max(1, total_px), 3),
        mask_diff_px=only_a + only_b,
        only_a_px=only_a,
        only_b_px=only_b,
        result_diff_px=res_diff,
        elapsed_ms_a=round(sum(float(r.elapsed_ms) for r in outcome_a.reports), 3),
        elapsed_ms_b=round(sum(float(r.elapsed_ms) for r in outcome_b.reports), 3),
        cache_hits_a=sum(1 for r in outcome_a.reports if r.cache_hit),
        cache_hits_b=sum(1 for r in outcome_b.reports if r.cache_hit),
        stage_rows=stage_rows,
        first_diff_stage=first_diff,
    )


def _tint_rgb(canvas: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
    if not mask.any():
        return
    c = np.array(color, dtype=np.float32)
    blended = canvas[mask].astype(np.float32) * (1.0 - alpha) + c * alpha
    canvas[mask] = np.clip(blended, 0, 255).astype(np.uint8)


def build_ab_diff_overlay(layers_a: PageLayers, layers_b: PageLayers, mode: str = "diff") -> np.ndarray:
    """Render a new RGB8 overlay comparing A/B masks without mutating input layers."""
    if mode not in ("overlay_a", "overlay_b", "diff"):
        raise ValueError(f"Unsupported A/B overlay mode: {mode!r}")
    if layers_a.base.shape != layers_b.base.shape:
        raise ValueError(f"Layer shapes differ: {layers_a.base.shape} vs {layers_b.base.shape}")
    mask_a = _effective_mask_bool(layers_a)
    mask_b = _effective_mask_bool(layers_b)
    assert mask_a is not None and mask_b is not None
    if mode == "overlay_a":
        canvas = (layers_a.flattened if layers_a.flattened is not None else layers_a.base).copy()
        _tint_rgb(canvas, mask_a, (239, 68, 68), 0.40)
        return canvas
    if mode == "overlay_b":
        canvas = (layers_b.flattened if layers_b.flattened is not None else layers_b.base).copy()
        _tint_rgb(canvas, mask_b, (16, 185, 129), 0.40)
        return canvas
    canvas = layers_a.base.copy()
    _tint_rgb(canvas, mask_a & mask_b, (99, 102, 241), 0.22)
    _tint_rgb(canvas, mask_a & ~mask_b, (245, 101, 48), 0.55)
    _tint_rgb(canvas, mask_b & ~mask_a, (6, 182, 212), 0.55)
    return canvas


def _pair_status(pair: Any) -> str:
    if pair is None:
        return "unknown"
    dec = getattr(pair, "decision", pair)
    if not isinstance(dec, PairDecision):
        return "unknown"
    if dec.excluded:
        return "excluded"
    if dec.matched_page is None:
        return "unpaired"
    return dec.status.value


def _classify_empty_mask(
    *,
    actual_route: str | None,
    mask_px: int | None,
    valid_px: int | None,
    raw_objs: int | None,
    top_objs: int | None,
    prior_px: int | None,
    prior_in_valid_px: int | None,
    objs_in_valid: int | None,
    has_error: bool,
    has_fallback: bool,
    cfg: ConfigV2 | None,
) -> tuple[bool, str, str, str, tuple[str, ...]]:
    if has_error:
        return (mask_px == 0 if mask_px is not None else True), "inference_failure", "推理/对齐阶段异常失败", "Inference or alignment failed", ()
    if actual_route == Id.MASK_FULL_TOP or (mask_px is not None and mask_px > 0):
        return False, "non_empty", "蒙版非空", "Non-empty mask", ()
    if actual_route == Id.MASK_BLANK_PROJECT or (cfg is not None and (cfg.mask.manual_mode or cfg.mask.model_id == Id.MASK_BLANK_PROJECT)):
        return True, "manual_blank", "手动空白工程模式（预期空蒙版）", "Manual blank project mode (expected empty mask)", ()
    if has_fallback:
        return True, "inference_failure", "检测或版面推理发生降级/失败导致空蒙版", "Fallback or detection failure produced empty mask", ()

    if mask_px is None:
        missing = [k for k, v in (("mask_px", mask_px), ("raw_objs", raw_objs), ("top_objs", top_objs), ("prior_px", prior_px)) if v is None]
        return True, "undetermined", "原因未确定", "Undetermined (missing diagnostic stats)", tuple(missing)
    if valid_px is not None and valid_px == 0:
        return True, "outside_valid_bounds", "对齐有效区为空，候选全部位于有效边界外", "No valid aligned bounds; all candidates outside bounds", ()
    missing = [k for k, v in (("raw_objs", raw_objs), ("top_objs", top_objs), ("prior_px", prior_px)) if v is None]
    if missing:
        return True, "undetermined", "原因未确定", "Undetermined (missing detection/prior stats)", tuple(missing)
    assert raw_objs is not None and top_objs is not None and prior_px is not None
    if raw_objs == 0 and top_objs == 0 and prior_px == 0:
        return True, "no_detections", "底图/译图均无文本气泡检测且无先验信号", "No text/bubble detections and no prior signal", ()

    if prior_px > 0 and prior_in_valid_px is None:
        missing.append("prior_in_valid_px")
    if (raw_objs > 0 or top_objs > 0) and objs_in_valid is None:
        missing.append("objs_in_valid")
    if missing:
        return True, "undetermined", "原因未确定", "Undetermined (missing in-bounds overlap stats)", tuple(missing)
    in_prior = prior_in_valid_px or 0
    in_objs = objs_in_valid or 0
    if in_prior == 0 and in_objs == 0:
        return True, "outside_valid_bounds", "检测目标与先验均落在对齐有效区外", "Detections and prior lie outside aligned valid bounds", ()
    return True, "candidates_filtered", "存在有效区内候选但未检出显著改字或已被过滤", "In-bounds candidates found but filtered as unchanged", ()


def _first_present(*values: Any) -> Any:
    for v in values:
        if v is not None:
            return v
    return None


def _unpack_outcome(outcome_or_reports: PageOutcome | Sequence[StageReport] | None):
    if isinstance(outcome_or_reports, PageOutcome):
        return (outcome_or_reports.reports, outcome_or_reports.error, outcome_or_reports.status,
                outcome_or_reports.layers, outcome_or_reports.warnings)
    reports = tuple(outcome_or_reports or ())
    return reports, None, None, None, tuple(w for r in reports for w in r.warning_codes)


def _extract_diag_fields(by_slot: dict[str, StageReport], layers: PageLayers | None) -> dict[str, Any]:
    align_rep, detect_rep = by_slot.get("align.geometry"), by_slot.get("mask.detect_top")
    mask_rep, blend_rep = by_slot.get("mask.coverage"), by_slot.get("blend.soft_alpha")
    md, ad, dd = (r.details if r else {} for r in (mask_rep, align_rep, detect_rep))
    ref_d = ad.get("refinement") if isinstance(ad.get("refinement"), dict) else {}
    actual_route = mask_rep.actual_algorithm if mask_rep else (
        blend_rep.actual_algorithm if blend_rep and blend_rep.actual_algorithm in (Id.MASK_FULL_TOP, Id.MASK_BLANK_PROJECT) else None
    )
    mask_px = md.get("mask_px")
    if mask_px is None and layers is not None and layers.mask is not None:
        mask_px = int(np.count_nonzero(layers.mask))
    return dict(
        actual_route=actual_route,
        align_route=_first_present(md.get("route"), ref_d.get("mode"), align_rep.actual_algorithm if align_rep else None),
        raw_objs=_first_present(md.get("raw_objs"), ad.get("raw_objs")),
        top_objs=_first_present(md.get("top_objs"), dd.get("top_objs")),
        prior_used=_first_present(md.get("prior_used"), ad.get("prior_used")),
        prior_px=_first_present(md.get("prior_px"), ad.get("prior_px")),
        prior_in_valid_px=md.get("prior_in_valid_px"),
        valid_px=_first_present(md.get("valid_px"), ad.get("valid_px")),
        valid_pct=_first_present(md.get("in_bounds_pct"), ad.get("in_bounds_pct"), ref_d.get("in_bounds_pct")),
        mask_px=mask_px,
        oob_px=md.get("oob_px"),
        rooms=md.get("rooms"),
        recovered_ink_px=md.get("recovered_ink_px"),
        oob_plain_px=md.get("oob_plain_px"),
        objs_in_valid=md.get("objs_in_valid"),
    )


def diagnose_page_outcome(
    pair: Any,
    outcome_or_reports: PageOutcome | Sequence[StageReport] | None,
    cfg: ConfigV2 | None = None,
) -> PageDiagnostics:
    """Produce structured per-page and empty-mask root-cause diagnostics without guessing."""
    reports, error, status, layers, warnings = _unpack_outcome(outcome_or_reports)
    f = _extract_diag_fields(_index_reports_by_slot(reports), layers)
    has_error = error is not None or status == PageBusinessStatus.FAILED
    has_fallback = (
        f["actual_route"] == "ctd_fallback"
        or "segment.koharu_fallback_ctd" in warnings
        or any(r.fallback_reason for r in reports if r.stage in (PipelineStage.ALIGN, PipelineStage.SEGMENT))
    )
    is_empty, code, reason_cn, reason_en, missing = _classify_empty_mask(
        actual_route=f["actual_route"], mask_px=f["mask_px"], valid_px=f["valid_px"],
        raw_objs=f["raw_objs"], top_objs=f["top_objs"], prior_px=f["prior_px"],
        prior_in_valid_px=f["prior_in_valid_px"], objs_in_valid=f["objs_in_valid"],
        has_error=has_error, has_fallback=has_fallback, cfg=cfg,
    )
    auto_empty = is_empty and code != "manual_blank"
    needs_review = (
        status == PageBusinessStatus.NEEDS_REVIEW
        or has_error
        or auto_empty
        or any(warning_requires_review(w) for w in warnings)
    )
    return PageDiagnostics(
        actual_route=f["actual_route"], align_route=f["align_route"],
        raw_objs=f["raw_objs"], top_objs=f["top_objs"],
        prior_used=f["prior_used"], prior_px=f["prior_px"], prior_in_valid_px=f["prior_in_valid_px"],
        valid_pct=f["valid_pct"], mask_px=f["mask_px"], oob_px=f["oob_px"],
        rooms=f["rooms"], recovered_ink_px=f["recovered_ink_px"], oob_plain_px=f["oob_plain_px"],
        is_empty_mask=is_empty, reason_code=code, reason_cn=reason_cn, reason_en=reason_en,
        missing_stats=missing, needs_review=needs_review, pair_status=_pair_status(pair),
    )
