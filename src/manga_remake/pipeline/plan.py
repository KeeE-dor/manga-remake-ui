"""Compile trusted built-ins without importing models or executing preset code."""
from dataclasses import dataclass, replace
from functools import lru_cache, partial
import math
from types import SimpleNamespace
from typing import Any, Callable, Sequence

from ..domain.config import (
    AlgorithmId as Id,
    AlignResampleFilter,
    ConfigV2,
    ConflictPolicy,
    MaskCoverageMode,
    MaskExpandLevel,
    NonRigidStrength,
    OutputConfig,
    OutputFormat,
    RomaWarpMode,
    SUPPORTED_ALIGN_IDS,
    SUPPORTED_EXPORTER_IDS,
    SUPPORTED_MASK_IDS,
    SUPPORTED_MATCHER_IDS,
    TopDenoiseLevel,
    TopSharpenLevel,
    TopToneMatchMode,
    _MASK_ID_ALIASES,
    _WIRE_SERDE_NAMES,
    _parse_str_enum,
    _parse_wire_enum,
)
from ..domain.errors import EngineError
from .cache import _stable_hash, align_params_fingerprint, mask_params_fingerprint
from .operations import OWNERS, resolve_operations
from .stage import PipelineGraph

TEMPLATE = "builtin.compat.v1"
COVERAGE = {"builtin.text_only": MaskCoverageMode.TEXT_ONLY,
            "builtin.plain_bubble": MaskCoverageMode.PLAIN_BUBBLE}
_WIRE_TO_NAME = {cls: {val: name for name, val in mapping.items()} for cls, mapping in _WIRE_SERDE_NAMES.items()}

_PARAM_ALLOWLIST: dict[str, frozenset[str]] = {
    "align.geometry": frozenset({
        "algorithm_id", "roma_warp_mode", "roma_nonrigid_strength",
        "align_resample_filter", "top_tone_match", "align_review_mae_threshold",
        "roma_refine", "koharu_layout", "local_alignment",
    }),
    "mask.coverage": frozenset({
        "model_id", "mask_expand", "mask_expand_px", "manual_mode",
        "small_text_enhancement", "tiled_inference", "tile_size", "tile_overlap",
        "apex_zoom_recheck",
    }),
    "match.pages": frozenset({"similar_threshold", "use_hungarian_matching"}),
    "export": frozenset({"output_format", "jpeg_quality", "png_compress_level", "conflict_policy"}),
}


@dataclass(frozen=True)
class Module:
    slot: str
    implementation: str
    factory: Callable
    version: str = "1"
    api: int = 1
    verify: Callable | None = None


class Registry:
    def __init__(self):
        self._items = {}

    def register(self, module):
        key = module.slot, module.implementation
        if key in self._items or module.api != 1 or not module.version or not callable(module.factory):
            raise ValueError(f"Duplicate or incompatible module: {key}")
        self._items[key] = module

    def resolve(self, slot, implementation, version=None):
        module = self._items.get((slot, implementation))
        if not module or (version is not None and version != module.version):
            if isinstance(implementation, str) and implementation.startswith("local."):
                raise ValueError(f"插件缺失或指纹不符 {implementation} ({version})。请核对后用 --trust-plugin 重新启用，或选择兼容预设另存。")
            raise ValueError(f"Unknown module/version: {slot} / {implementation} / {version}")
        return module

    def describe(self):
        return [dict(slot=m.slot, implementation=m.implementation, version=m.version, api=m.api)
                for m in self._items.values()]


def _encoder(implementation, layers, output):
    from ..export import encode, layered, psd
    if implementation == Id.EXPORT_NATIVE_PSD:
        yield "psd", psd(layers)
    elif implementation == Id.EXPORT_LAYERED_DIR:
        yield from layered(layers, output)
    else:
        yield "image", encode(layers.flattened, output.output_format.value.lower(), output)


def _match(*args, **kwargs):
    from ..engines.match import MatchEngine
    return MatchEngine(*args, **kwargs)


def _builtins():
    from ..engines.align import AlignmentEngine
    from ..engines.blend import BlendEngine
    from ..engines.mask.engine import CleanBounds, DetectionStage, MaskEngine, SelectTop, Sharpen
    registry = Registry()
    for name in sorted(SUPPORTED_MATCHER_IDS | {"name", "order"}):
        registry.register(Module("match.pages", name, _match))
    for name in sorted(SUPPORTED_EXPORTER_IDS):
        registry.register(Module("export", name, partial(_encoder, name)))
    registry.register(Module("align.geometry", "builtin.geometry", lambda m, l, c: AlignmentEngine(m, l)))
    registry.register(Module("mask.detect_top", "builtin.detect", lambda m, l, c: DetectionStage(m, l)))
    for name in COVERAGE:
        registry.register(Module("mask.coverage", name, lambda m, l, c: MaskEngine(l)))
    registry.register(Module("enhance.top", "builtin.source", lambda m, l, c: SelectTop()))
    registry.register(Module("enhance.sharpen", "builtin.sharpen", lambda m, l, c: Sharpen(
        c is None or bool(c.align.top_sharpen or c.align.top_denoise))))
    registry.register(Module("enhance.clean_oob", "builtin.bounds", lambda m, l, c: CleanBounds()))
    registry.register(Module("blend.soft_alpha", Id.BLEND_SOFT_ALPHA, lambda m, l, c: BlendEngine()))
    from ..engines.mask.engine import SerialFilter, contrast
    registry.register(Module("enhance.filter", "builtin.contrast", lambda *_: SerialFilter(contrast)))
    return registry


BUILTINS = _builtins()


class _ReboundSerialStage:
    """Adapter rewiring one serial filter's stream ports without mutating its class."""

    def __init__(self, inner: Any, spec: Any, orig_in: str, orig_out: str, new_in: str, new_out: str) -> None:
        self._inner = inner
        self.spec = spec
        self._orig_in = orig_in
        self._orig_out = orig_out
        self._new_in = new_in
        self._new_out = new_out
        fp = getattr(inner, "params_fingerprint", None)
        if fp is not None:
            self.params_fingerprint = fp

    def run(self, inputs: dict[str, Any], ctx: Any) -> dict[str, Any]:
        mapped = dict(inputs)
        if self._new_in != self._orig_in:
            mapped[self._orig_in] = mapped.pop(self._new_in)
        result = self._inner.run(mapped, ctx)
        if not isinstance(result, dict):
            return result
        if self._new_out != self._orig_out and self._orig_out in result:
            out = dict(result)
            out[self._new_out] = out.pop(self._orig_out)
            return out
        return result


def _rebind_node(node: Any, new_in: str, new_out: str) -> Any:
    spec = node.spec
    orig_in, orig_out = spec.serial_port
    if new_in == orig_in and new_out == orig_out:
        return node
    orig_types = dict(spec.port_types)
    stream_type = orig_types.get(orig_in) if orig_in in orig_types else orig_types.get(orig_out)
    pt_map = {p: t for p, t in spec.port_types if p not in (orig_in, orig_out)}
    if stream_type is not None:
        pt_map[new_in] = stream_type
        pt_map[new_out] = stream_type
    new_spec = replace(
        spec,
        inputs=tuple(new_in if p == orig_in else p for p in spec.inputs),
        outputs=tuple(new_out if p == orig_out else p for p in spec.outputs),
        passthrough=tuple(
            (new_out if dst == orig_out else dst, new_in if src == orig_in else src)
            for dst, src in spec.passthrough
        ),
        nullable=tuple(new_out if p == orig_out else p for p in spec.nullable),
        port_types=tuple(pt_map.items()),
        serial_port=(new_in, new_out),
    )
    return _ReboundSerialStage(node, new_spec, orig_in, orig_out, new_in, new_out)


def _validate_group_nodes(group: str, group_nodes: Sequence[Any]) -> None:
    stream_types: set[str | None] = set()
    coord_spaces: set[str] = set()
    for node in group_nodes:
        spec = node.spec
        if spec.reorder_group != group or not spec.reorder_group:
            raise ValueError(f"Stage '{spec.stage_id}' is not in reorder group '{group}'")
        if spec.serial_port is None:
            raise ValueError(f"Stage '{spec.stage_id}' cannot be reordered without serial_port")
        try:
            spec.validate_ports()
        except EngineError as exc:
            raise ValueError(str(exc)) from exc
        in_p, out_p = spec.serial_port
        pt = dict(spec.port_types)
        if pt.get(in_p) != pt.get(out_p):
            raise ValueError(f"Stage '{spec.stage_id}' mismatched serial port types: {pt.get(in_p)!r} vs {pt.get(out_p)!r}")
        stream_types.add(pt.get(in_p))
        coord_spaces.add(spec.coord_space)
    if len(coord_spaces) > 1:
        raise ValueError(f"Coordinate space mismatch in reorder group '{group}': {sorted(coord_spaces)}")
    if len(stream_types) > 1:
        raise ValueError(f"Port type mismatch in reorder group '{group}': {sorted(str(t) for t in stream_types)}")


def _resolve_chain_endpoints(group_nodes: Sequence[Any], all_nodes: Sequence[Any],
                             initial_inputs: frozenset[str]) -> tuple[str, str]:
    group_ids = {n.spec.stage_id for n in group_nodes}
    ext_producers = set(initial_inputs) | {
        out for n in all_nodes if n.spec.stage_id not in group_ids for out in n.spec.outputs
    }
    ext_consumers = {
        inp for n in all_nodes if n.spec.stage_id not in group_ids for inp in n.spec.inputs
    }
    group_outs = {n.spec.serial_port[1] for n in group_nodes}
    group_ins = {n.spec.serial_port[0] for n in group_nodes}
    entry = next((n.spec.serial_port[0] for n in group_nodes
                  if n.spec.serial_port[0] in ext_producers and n.spec.serial_port[0] not in group_outs), None)
    if entry is None:
        entry = next((n.spec.serial_port[0] for n in group_nodes if n.spec.serial_port[0] not in group_outs),
                     group_nodes[0].spec.serial_port[0])
    exit_p = next((n.spec.serial_port[1] for n in group_nodes
                   if n.spec.serial_port[1] in ext_consumers and n.spec.serial_port[1] not in group_ins), None)
    if exit_p is None:
        exit_p = next((n.spec.serial_port[1] for n in group_nodes if n.spec.serial_port[1] in ext_consumers), None)
    if exit_p is None:
        exit_p = next((n.spec.serial_port[1] for n in group_nodes if n.spec.serial_port[1] not in group_ins),
                      group_nodes[-1].spec.serial_port[1])
    return entry, exit_p


def _rewire_group(nodes: list[Any], group: str, requested_ids: Sequence[str],
                  initial_inputs: frozenset[str]) -> list[Any]:
    indices = [i for i, n in enumerate(nodes) if n.spec.reorder_group == group]
    group_nodes = [nodes[i] for i in indices]
    _validate_group_nodes(group, group_nodes)
    entry_port, exit_port = _resolve_chain_endpoints(group_nodes, nodes, initial_inputs)
    by_id = {n.spec.stage_id: n for n in group_nodes}
    req_set = set(requested_ids)
    req_iter = iter(by_id[sid] for sid in requested_ids)
    reordered = [next(req_iter) if n.spec.stage_id in req_set else n for n in group_nodes]
    n_total = len(reordered)
    rebound_group = [
        _rebind_node(
            node,
            entry_port if k == 0 else f"__chain_{group}_{k}",
            exit_port if k == n_total - 1 else f"__chain_{group}_{k + 1}",
        )
        for k, node in enumerate(reordered)
    ]
    out = list(nodes)
    for idx, node in zip(indices, rebound_group):
        out[idx] = node
    return out


def rebind_serial_chain(nodes: Sequence[Any], ordered_ids: Sequence[str], *,
                        initial_inputs: frozenset[str] | None = None) -> list[Any]:
    """Validate and truly rewire serial-filter chains according to `ordered_ids`."""
    node_list = list(nodes)
    if not ordered_ids:
        return node_list
    if any(not isinstance(sid, str) or not sid.strip() for sid in ordered_ids) or len(set(ordered_ids)) != len(ordered_ids):
        raise ValueError("ordered_ids must contain unique non-empty stage IDs")
    by_id = {n.spec.stage_id: n for n in node_list}
    unknown = [sid for sid in ordered_ids if sid not in by_id]
    if unknown:
        raise ValueError(f"Unknown stage_id in stage_order: {unknown[0]}")

    orig_outputs = {out for n in node_list for out in n.spec.outputs}
    eff_initial = initial_inputs if initial_inputs is not None else frozenset(
        inp for n in node_list for inp in n.spec.inputs if inp not in orig_outputs
    )
    if len(ordered_ids) == len(node_list) and set(ordered_ids) == set(by_id):
        orig_ids = [n.spec.stage_id for n in node_list]
        groups_to_rewire: list[str] = []
        for orig_sid, new_sid in zip(orig_ids, ordered_ids):
            if orig_sid == new_sid:
                continue
            g_orig, g_new = by_id[orig_sid].spec.reorder_group, by_id[new_sid].spec.reorder_group
            if not g_orig or not g_new:
                bad = orig_sid if not g_orig else new_sid
                raise ValueError(f"Stage '{bad}' is not reorderable")
            if g_orig != g_new:
                raise ValueError(f"Cannot reorder across groups: '{orig_sid}' ({g_orig}) vs '{new_sid}' ({g_new})")
            if g_new not in groups_to_rewire:
                groups_to_rewire.append(g_new)
        rebound = node_list
        for group in groups_to_rewire:
            group_order = [sid for sid in ordered_ids if by_id[sid].spec.reorder_group == group]
            rebound = _rewire_group(rebound, group, group_order, eff_initial)
    else:
        groups = {by_id[sid].spec.reorder_group for sid in ordered_ids}
        if "" in groups:
            bad = next(sid for sid in ordered_ids if not by_id[sid].spec.reorder_group)
            raise ValueError(f"Stage '{bad}' is not reorderable")
        if len(groups) != 1:
            raise ValueError(f"Cannot mix stages from different reorder groups: {sorted(groups)}")
        rebound = _rewire_group(node_list, next(iter(groups)), ordered_ids, eff_initial)

    try:
        PipelineGraph(rebound, eff_initial)
    except EngineError as exc:
        raise ValueError(f"Invalid stage order after rebinding: {exc}") from exc
    return rebound


def _parse_preset_wire(raw: Any, enum_cls: type, field_name: str) -> Any:
    if isinstance(raw, str) and raw not in _WIRE_SERDE_NAMES[enum_cls]:
        member = enum_cls.__members__.get(raw.upper())
        if member is not None:
            return member
    try:
        return _parse_wire_enum(raw, enum_cls, field_name)
    except EngineError as exc:
        raise ValueError(str(exc)) from exc


def _require_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"{name} must be bool")
    return val


def _require_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be int")
    return val


def _require_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be finite number")
    return float(val)


def _apply_align_params(cfg: ConfigV2, params: dict[str, Any]) -> ConfigV2:
    al, mk = cfg.align, cfg.mask
    if "algorithm_id" in params:
        v = params["algorithm_id"]
        if not isinstance(v, str) or v not in SUPPORTED_ALIGN_IDS:
            raise ValueError(f"Unsupported align algorithm_id: {v!r}")
        al = replace(al, algorithm_id=v)
    if "roma_warp_mode" in params:
        al = replace(al, roma_warp_mode=_parse_preset_wire(params["roma_warp_mode"], RomaWarpMode, "roma_warp_mode"))
    if "roma_nonrigid_strength" in params:
        al = replace(al, roma_nonrigid_strength=_parse_preset_wire(
            params["roma_nonrigid_strength"], NonRigidStrength, "roma_nonrigid_strength"))
    if "align_resample_filter" in params:
        al = replace(al, align_resample_filter=_parse_preset_wire(
            params["align_resample_filter"], AlignResampleFilter, "align_resample_filter"))
    if "top_tone_match" in params:
        al = replace(al, top_tone_match=_parse_preset_wire(params["top_tone_match"], TopToneMatchMode, "top_tone_match"))
    if "align_review_mae_threshold" in params:
        al = replace(al, align_review_mae_threshold=_require_float(
            params["align_review_mae_threshold"], "align_review_mae_threshold"))
    if "local_alignment" in params:
        al = replace(al, local_alignment=_require_bool(params["local_alignment"], "local_alignment"))
    if "roma_refine" in params:
        mk = replace(mk, roma_refine=_require_bool(params["roma_refine"], "roma_refine"))
    if "koharu_layout" in params:
        _require_bool(params["koharu_layout"], "koharu_layout")  # Legacy preset option, ignored.
    return replace(cfg, align=al, mask=mk)


def _apply_mask_params(cfg: ConfigV2, params: dict[str, Any]) -> ConfigV2:
    mk = cfg.mask
    if "model_id" in params:
        v = params["model_id"]
        if isinstance(v, str) and v in _MASK_ID_ALIASES:
            v = _MASK_ID_ALIASES[v]
        if not isinstance(v, str) or v not in SUPPORTED_MASK_IDS:
            raise ValueError(f"Unsupported mask model_id: {v!r}")
        mk = replace(mk, model_id=v)
    if "mask_expand" in params:
        mk = replace(mk, mask_expand=_parse_preset_wire(params["mask_expand"], MaskExpandLevel, "mask_expand"))
    if "mask_expand_px" in params:
        mk = replace(mk, mask_expand_px=_require_int(params["mask_expand_px"], "mask_expand_px"))
    if "manual_mode" in params:
        mk = replace(mk, manual_mode=_require_bool(params["manual_mode"], "manual_mode"))
    if "small_text_enhancement" in params:
        mk = replace(mk, small_text_enhancement=_require_bool(
            params["small_text_enhancement"], "small_text_enhancement"))
    if "tiled_inference" in params:
        mk = replace(mk, tiled_inference=_require_bool(params["tiled_inference"], "tiled_inference"))
    if "tile_size" in params:
        mk = replace(mk, tile_size=_require_int(params["tile_size"], "tile_size"))
    if "tile_overlap" in params:
        mk = replace(mk, tile_overlap=_require_int(params["tile_overlap"], "tile_overlap"))
    if "apex_zoom_recheck" in params:
        _require_bool(params["apex_zoom_recheck"], "apex_zoom_recheck")
        mk = replace(mk, apex_zoom_recheck=True)
    return replace(cfg, mask=mk)


def _apply_slot_params(cfg: ConfigV2, slot: str, params: Any) -> ConfigV2:
    if not isinstance(params, dict):
        raise ValueError(f"{slot}: params must be a dict")
    allowed = _PARAM_ALLOWLIST.get(slot)
    if allowed is None:
        raise ValueError(f"{slot}: params not allowed")
    extra = set(params) - allowed
    if extra:
        raise ValueError(f"{slot}: unknown params {sorted(extra)}")
    try:
        if slot == "align.geometry":
            return _apply_align_params(cfg, params)
        if slot == "mask.coverage":
            return _apply_mask_params(cfg, params)
        if slot == "match.pages":
            m = cfg.matching
            if "similar_threshold" in params:
                m = replace(m, similar_threshold=_require_float(params["similar_threshold"], "similar_threshold"))
            if "use_hungarian_matching" in params:
                m = replace(m, use_hungarian_matching=_require_bool(
                    params["use_hungarian_matching"], "use_hungarian_matching"))
            return replace(cfg, matching=m)
        if slot == "export":
            out = cfg.output
            if "output_format" in params:
                out = replace(out, output_format=_parse_str_enum(params["output_format"], OutputFormat, "output_format", []))
            if "jpeg_quality" in params:
                out = replace(out, jpeg_quality=_require_int(params["jpeg_quality"], "jpeg_quality"))
            if "png_compress_level" in params:
                lvl = _require_int(params["png_compress_level"], "png_compress_level")
                if not (0 <= lvl <= 9):
                    raise ValueError(f"png_compress_level out of range: {lvl}")
                out = replace(out, png_compress_level=lvl)
            if "conflict_policy" in params:
                out = replace(out, conflict_policy=_parse_str_enum(
                    params["conflict_policy"], ConflictPolicy, "conflict_policy", []))
            return replace(cfg, output=out)
    except EngineError as exc:
        raise ValueError(str(exc)) from exc
    return cfg


def apply_preset(cfg: ConfigV2, preset: dict[str, Any]) -> ConfigV2:
    """Normalize once into the existing Qt/CLI configuration, with no shadow copy."""
    if not isinstance(preset, dict) or set(preset) - {"template", "schema_version", "name", "overrides", "order", "snapshot"}:
        raise ValueError("Invalid preset keys")
    rows = preset.get("overrides")
    if (type(preset.get("schema_version")) is not int or preset["schema_version"] != 1
            or preset.get("template") != TEMPLATE or not isinstance(rows, list)
            or not isinstance(preset.get("name", ""), str)):
        raise ValueError("Unsupported preset schema/template")
    if type(preset.get("snapshot", False)) is not bool:
        raise ValueError("Invalid preset snapshot flag")
    # Recognise complete v1 snapshots written before the explicit flag existed.
    legacy_full = all(any(isinstance(r, dict) and r.get("slot") == slot
                          and isinstance(r.get("params"), dict) and (keys - {"mask_expand_px"}) <= r["params"].keys()
                          for r in rows) for slot, keys in _PARAM_ALLOWLIST.items())
    if preset.get("snapshot", legacy_full):
        cfg = replace(cfg, operations=(), stage_order=())
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("slot"), str) or row["slot"] in seen:
            raise ValueError("Invalid or duplicate preset slot")
        seen.add(row["slot"])
        cfg = _override(cfg, row)
    if "order" in preset:
        order = preset["order"]
        if (not isinstance(order, list)
                or any(not isinstance(s, str) or not s.strip() for s in order)
                or len(set(order)) != len(order)):
            raise ValueError("Invalid preset order: expected list of unique non-empty stage IDs")
        cfg = replace(cfg, stage_order=tuple(order))
    if cfg.stage_order:
        validate_stage_order(cfg)
    return cfg


def _override_filter(cfg: ConfigV2, row: dict[str, Any]) -> ConfigV2:
    slot = row["slot"]
    if set(row) - {"slot", "implementation", "version", "enabled"}:
        raise ValueError(f"Invalid options for {slot}")
    if not isinstance(row.get("implementation"), str) or not isinstance(row.get("version"), str):
        raise ValueError(f"{slot} requires implementation and version")
    enabled = row.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError(f"{slot}: enabled must be bool")
    BUILTINS.resolve(slot, row["implementation"], row["version"])
    rows = {r[0]: r for r in cfg.operations}
    if enabled:
        rows[slot] = (slot, row["implementation"], row["version"])
    else:
        rows.pop(slot, None)
        cfg = replace(cfg, stage_order=())
    return replace(cfg, operations=tuple(sorted(rows.values())))


def _override(cfg: ConfigV2, row: dict[str, Any]) -> ConfigV2:
    slot = row["slot"]
    if slot == "enhance.sharpen":
        if set(row) - {"slot", "enabled", "level", "denoise"} or type(row.get("enabled")) is not bool:
            raise ValueError("Sharpen requires enabled")
        level = row.get("level", "medium" if row["enabled"] else "off")
        allowed = ("light", "medium", "strong") if row["enabled"] else ("off",)
        if level not in allowed:
            raise ValueError("Invalid sharpen level")
        denoise = row.get("denoise", "medium" if level == "strong" else "off")
        if denoise not in tuple(item.name.lower() for item in TopDenoiseLevel):
            raise ValueError("Invalid denoise level")
        return replace(cfg, align=replace(cfg.align, top_sharpen=TopSharpenLevel[level.upper()],
                                          top_denoise=TopDenoiseLevel[denoise.upper()]))
    if slot == "enhance.filter":
        return _override_filter(cfg, row)
    allowed_keys = {"slot", "implementation", "version", "params"} if slot in _PARAM_ALLOWLIST else {"slot", "implementation", "version"}
    if set(row) - allowed_keys or not {"slot", "implementation", "version"}.issubset(row) or not isinstance(row["version"], str):
        raise ValueError(f"Required stage or invalid options: {slot}")
    name = row["implementation"]
    if not isinstance(name, str):
        raise ValueError("Invalid implementation")
    if slot in OWNERS:
        rows = {r[0]: r for r in cfg.operations}
        if name == "builtin" and row["version"] == "1":
            rows.pop(slot, None)
        else:
            BUILTINS.resolve(slot, name, row["version"])
            rows[slot] = (slot, name, row["version"])
        return replace(cfg, operations=tuple(sorted(rows.values())))
    BUILTINS.resolve(slot, name, row["version"])
    if slot == "align.geometry":
        return _apply_slot_params(cfg, slot, row["params"]) if "params" in row else cfg
    if slot == "mask.coverage":
        if name in COVERAGE:
            mask = replace(cfg.mask, mask_coverage=COVERAGE[name], coverage_impl="", coverage_version="")
        else:
            mask = replace(cfg.mask, coverage_impl=name, coverage_version=row["version"])
        cfg = replace(cfg, mask=mask)
        return _apply_slot_params(cfg, slot, row["params"]) if "params" in row else cfg
    if slot == "match.pages" and name in SUPPORTED_MATCHER_IDS:
        cfg = replace(cfg, matching=replace(cfg.matching, matcher_id=name))
        return _apply_slot_params(cfg, slot, row["params"]) if "params" in row else cfg
    if slot == "export":
        cfg = replace(cfg, output=replace(cfg.output, exporter_id=name))
        return _apply_slot_params(cfg, slot, row["params"]) if "params" in row else cfg
    raise ValueError(f"Not configurable in this template: {slot}")


def _collect_params(current: dict[str, Any], defaults: dict[str, Any], include_all: bool) -> dict[str, Any]:
    if include_all:
        return dict(current)
    return {k: v for k, v in current.items() if v != defaults[k]}


def _slot_param_dicts(cfg: ConfigV2) -> dict[str, dict[str, Any]]:
    return {
        "match.pages": dict(
            similar_threshold=cfg.matching.similar_threshold,
            use_hungarian_matching=cfg.matching.use_hungarian_matching,
        ),
        "align.geometry": dict(
            algorithm_id=cfg.align.algorithm_id,
            roma_warp_mode=_WIRE_TO_NAME[RomaWarpMode][cfg.align.roma_warp_mode],
            roma_nonrigid_strength=_WIRE_TO_NAME[NonRigidStrength][cfg.align.roma_nonrigid_strength],
            align_resample_filter=_WIRE_TO_NAME[AlignResampleFilter][cfg.align.align_resample_filter],
            top_tone_match=_WIRE_TO_NAME[TopToneMatchMode][cfg.align.top_tone_match],
            align_review_mae_threshold=cfg.align.align_review_mae_threshold,
            local_alignment=cfg.align.local_alignment,
            roma_refine=cfg.mask.roma_refine,
        ),
        "mask.coverage": dict(
            model_id=cfg.mask.model_id,
            mask_expand=_WIRE_TO_NAME[MaskExpandLevel][cfg.mask.mask_expand],
            mask_expand_px=cfg.mask.mask_expand_px,
            manual_mode=cfg.mask.manual_mode,
            small_text_enhancement=cfg.mask.small_text_enhancement,
            tiled_inference=cfg.mask.tiled_inference,
            tile_size=cfg.mask.tile_size,
            tile_overlap=cfg.mask.tile_overlap,
            apex_zoom_recheck=True,
        ),
        "export": dict(
            output_format=cfg.output.output_format.value,
            jpeg_quality=cfg.output.jpeg_quality,
            png_compress_level=cfg.output.png_compress_level,
            conflict_policy=cfg.output.conflict_policy.value,
        ),
    }


def export_preset(cfg: ConfigV2, name: str = "custom", *, include_params: bool = False) -> dict[str, Any]:
    """Export a clean schema v1 preset dictionary with full round-trip fidelity."""
    d = ConfigV2()
    cur, defaults = _slot_param_dicts(cfg), _slot_param_dicts(d)
    overrides: list[dict[str, Any]] = []

    match_p = _collect_params(cur["match.pages"], defaults["match.pages"], include_params)
    if include_params or cfg.matching.matcher_id != d.matching.matcher_id or match_p:
        row: dict[str, Any] = dict(slot="match.pages", implementation=cfg.matching.matcher_id, version="1")
        if match_p:
            row["params"] = match_p
        overrides.append(row)

    align_p = _collect_params(cur["align.geometry"], defaults["align.geometry"], include_params)
    if align_p:
        overrides.append(dict(slot="align.geometry", implementation="builtin.geometry", version="1", params=align_p))

    cov_impl = cfg.mask.coverage_impl or next(k for k, m in COVERAGE.items() if m == cfg.mask.mask_coverage)
    cov_ver = cfg.mask.coverage_version or "1"
    mask_p = _collect_params(cur["mask.coverage"], defaults["mask.coverage"], include_params)
    mask_row: dict[str, Any] = dict(slot="mask.coverage", implementation=cov_impl, version=cov_ver)
    if mask_p:
        mask_row["params"] = mask_p
    overrides.append(mask_row)

    overrides.append(dict(
        slot="enhance.sharpen",
        enabled=bool(cfg.align.top_sharpen),
        level=cfg.align.top_sharpen.name.lower(),
        denoise=cfg.align.top_denoise.name.lower(),
    ))

    exp_p = _collect_params(cur["export"], defaults["export"], include_params)
    if include_params or cfg.output.exporter_id != d.output.exporter_id or exp_p:
        exp_row: dict[str, Any] = dict(slot="export", implementation=cfg.output.exporter_id, version="1")
        if exp_p:
            exp_row["params"] = exp_p
        overrides.append(exp_row)

    for slot, impl, ver in cfg.operations:
        op_row: dict[str, Any] = dict(slot=slot, implementation=impl, version=ver)
        if slot == "enhance.filter":
            op_row["enabled"] = True
        overrides.append(op_row)

    preset: dict[str, Any] = dict(schema_version=1, template=TEMPLATE, name=name, overrides=overrides)
    if include_params:
        preset["snapshot"] = True
    if cfg.stage_order:
        preset["order"] = list(cfg.stage_order)
    return preset


def _stage_params(spec, fingerprint, cfg):
    # Direct graph callers can change runner.config without recompiling a plan.
    from .runner import _params_hash_for_stage
    base = fingerprint(cfg) if fingerprint else _params_hash_for_stage(spec.pipeline_stage, cfg)
    ops = sorted(row for row in cfg.operations if OWNERS.get(row[0]) == spec.stage_id)
    return _stable_hash([base, ops]) if ops else base


@dataclass(frozen=True)
class PagePlan:
    modules: tuple[Module, ...]
    digest: str
    operations: tuple = ()
    stage_order: tuple[str, ...] = ()

    def build(self, manager, layout, config):
        nodes = []
        for module in self.modules:
            node = module.factory(manager, layout, config)
            if node.spec.stage_id != module.slot:
                raise ValueError(f"Invalid stage binding for {module.slot}")
            version = f"{module.implementation}@{module.version}/{node.spec.version}"
            node.spec = replace(node.spec, version=f"{version}/12")
            fingerprint = getattr(node, "params_fingerprint", None)
            node.params_fingerprint = partial(_stage_params, node.spec, fingerprint)
            nodes.append(node)
        initial = frozenset({"base_rgb", "top_rgb"})
        if self.stage_order:
            nodes = rebind_serial_chain(nodes, self.stage_order, initial_inputs=initial)
        else:
            seen_groups: dict[str, list[str]] = {}
            for node in nodes:
                if node.spec.reorder_group:
                    seen_groups.setdefault(node.spec.reorder_group, []).append(node.spec.stage_id)
            for ids in seen_groups.values():
                if len(ids) >= 2:
                    nodes = rebind_serial_chain(nodes, ids, initial_inputs=initial)
        graph = PipelineGraph(nodes, initial)
        if not any("layers" in spec.outputs for spec in graph.ordered_specs):
            raise ValueError("Missing render target layers")
        return graph


def validate_stage_order(cfg: ConfigV2, registry: Registry = BUILTINS) -> None:
    """Validate `cfg.stage_order` against lightweight stage specs before loading any models."""
    if not cfg.stage_order:
        return
    plan = _compile_plan_raw(cfg, registry)
    probe = SimpleNamespace(requested_device="auto" if cfg.resource.use_gpu_directml else "cpu")
    plan.build(probe, probe, cfg)


def verify_extensions(cfg):
    """Verify pinned files in the worker before rendering, even on a page cache hit."""
    for slot, name, version in cfg.operations:
        module = BUILTINS.resolve(slot, name, version)
        if module.verify:
            module.verify()


def _compile_plan_raw(cfg: ConfigV2, registry: Registry = BUILTINS) -> PagePlan:
    resolve_operations(cfg, registry)
    op_rows = tuple(sorted(r for r in cfg.operations if r[0] in OWNERS and OWNERS[r[0]] != "match.pages"))
    filter_rows = tuple(sorted(r for r in cfg.operations if r[0] == "enhance.filter"))
    return _compile(cfg.align, cfg.mask, cfg.resource, cfg.output.blend_id, registry,
                    op_rows, filter_rows, cfg.stage_order)


def compile_plan(cfg: ConfigV2, registry: Registry = BUILTINS) -> PagePlan:
    """Exclude paths and desktop state from the immutable render identity."""
    plan = _compile_plan_raw(cfg, registry)
    if cfg.stage_order:
        probe = SimpleNamespace(requested_device="auto" if cfg.resource.use_gpu_directml else "cpu")
        plan.build(probe, probe, cfg)
    return plan


@lru_cache(maxsize=64)
def _compile(align, mask, resource, blend_id, registry, rows, filter_rows, stage_order):
    cfg = ConfigV2(align=align, mask=mask, resource=resource, output=OutputConfig(blend_id=blend_id),
                   stage_order=stage_order)
    coverage = next(key for key, mode in COVERAGE.items() if cfg.mask.mask_coverage == mode)
    if cfg.mask.coverage_impl:
        coverage = cfg.mask.coverage_impl
        registry.resolve("mask.coverage", coverage, cfg.mask.coverage_version)
        if coverage in COVERAGE:
            raise ValueError("Built-in masks use mask_coverage")
    slots: list[tuple[str, str, str | None]] = [
        ("align.geometry", "builtin.geometry", None),
        ("mask.detect_top", "builtin.detect", None),
        ("mask.coverage", coverage, cfg.mask.coverage_version or None),
        ("enhance.top", "builtin.source", None),
        ("enhance.sharpen", "builtin.sharpen", None),
    ]
    for f_slot, f_impl, f_ver in filter_rows:
        slots.append((f_slot, f_impl, f_ver))
    slots.extend([
        ("enhance.clean_oob", "builtin.bounds", None),
        ("blend.soft_alpha", cfg.output.blend_id, None),
    ])
    modules = tuple(registry.resolve(slot, impl, ver) for slot, impl, ver in slots)
    payload: dict[str, Any] = dict(
        template=TEMPLATE, revision=12, operations=rows,
        modules=[(m.slot, m.implementation, m.version) for m in modules],
        align=align_params_fingerprint(cfg), mask=mask_params_fingerprint(cfg),
        sharpen=int(cfg.align.top_sharpen), denoise=int(cfg.align.top_denoise), gpu=cfg.resource.use_gpu_directml,
    )
    if stage_order:
        payload["stage_order"] = list(stage_order)
    digest = _stable_hash(payload)
    return PagePlan(modules, digest, rows, stage_order)
