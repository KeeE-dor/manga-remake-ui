"""Compile trusted built-ins without importing models or executing preset code."""
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from typing import Callable

from ..domain.config import (AlgorithmId as Id, MaskCoverageMode, TopSharpenLevel,
                             SUPPORTED_EXPORTER_IDS, SUPPORTED_MATCHER_IDS)
from .cache import _stable_hash, align_params_fingerprint, mask_params_fingerprint
from .stage import PipelineGraph
from .operations import OWNERS, resolve_operations

TEMPLATE = "builtin.compat.v1"
COVERAGE = {"builtin.text_only": MaskCoverageMode.TEXT_ONLY,
            "builtin.plain_bubble": MaskCoverageMode.PLAIN_BUBBLE}


@dataclass(frozen=True)
class Module:
    slot: str
    implementation: str
    factory: Callable
    version: str = "1"
    api: int = 1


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
    from ..engines.mask.engine import DetectionStage, MaskEngine, SelectTop, Sharpen, CleanBounds
    registry = Registry()
    for name in sorted(SUPPORTED_MATCHER_IDS | {"name", "order"}):
        registry.register(Module("match.pages", name, _match))
    for name in sorted(SUPPORTED_EXPORTER_IDS):
        registry.register(Module("export", name, partial(_encoder, name)))
    registry.register(Module("align.geometry", "builtin.geometry", lambda m, l, c: AlignmentEngine(m, l)))
    registry.register(Module("mask.detect_top", "builtin.detect", lambda m, l, c: DetectionStage(m, l)))
    for name in COVERAGE:
        registry.register(Module("mask.coverage", name, lambda m, l, c: MaskEngine()))
    registry.register(Module("enhance.top", "builtin.source", lambda m, l, c: SelectTop()))
    registry.register(Module("enhance.sharpen", "builtin.sharpen", lambda m, l, c: Sharpen(
        c is None or bool(c.align.top_sharpen))))
    registry.register(Module("enhance.clean_oob", "builtin.bounds", lambda m, l, c: CleanBounds()))
    registry.register(Module("blend.soft_alpha", Id.BLEND_SOFT_ALPHA, lambda m, l, c: BlendEngine()))
    return registry


BUILTINS = _builtins()


def apply_preset(cfg, preset):
    """Normalize once into the existing Qt/CLI configuration, with no shadow copy."""
    if not isinstance(preset, dict) or set(preset) - {"template", "schema_version", "name", "overrides"}:
        raise ValueError("Invalid preset keys")
    rows = preset.get("overrides")
    if (type(preset.get("schema_version")) is not int or preset["schema_version"] != 1
            or preset.get("template") != TEMPLATE or not isinstance(rows, list)
            or not isinstance(preset.get("name", ""), str)):
        raise ValueError("Unsupported preset schema/template")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("slot"), str) or row["slot"] in seen:
            raise ValueError("Invalid or duplicate preset slot")
        seen.add(row["slot"])
        cfg = _override(cfg, row)
    return cfg


def _override(cfg, row):
    slot = row["slot"]
    if slot == "enhance.sharpen":
        if set(row) - {"slot", "enabled", "level"} or type(row.get("enabled")) is not bool:
            raise ValueError("Sharpen requires enabled")
        level = row.get("level", "medium" if row["enabled"] else "off")
        allowed = ("light", "medium", "strong") if row["enabled"] else ("off",)
        if level not in allowed:
            raise ValueError("Invalid sharpen level")
        return replace(cfg, align=replace(cfg.align, top_sharpen=TopSharpenLevel[level.upper()]))
    if set(row) != {"slot", "implementation", "version"} or not isinstance(row["version"], str):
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
    if slot == "mask.coverage":
        if name in COVERAGE:
            mask = replace(cfg.mask, mask_coverage=COVERAGE[name], coverage_impl="", coverage_version="")
        else:
            mask = replace(cfg.mask, coverage_impl=name, coverage_version=row["version"])
        return replace(cfg, mask=mask)
    if slot == "match.pages" and name in SUPPORTED_MATCHER_IDS:
        return replace(cfg, matching=replace(cfg.matching, matcher_id=name))
    if slot == "export":
        return replace(cfg, output=replace(cfg.output, exporter_id=name))
    raise ValueError(f"Not configurable in this template: {slot}")


def _stage_params(spec, fingerprint, cfg):
    # Direct graph callers can change runner.config without recompiling a plan.
    from .runner import _params_hash_for_stage
    base = fingerprint(cfg) if fingerprint else _params_hash_for_stage(spec.pipeline_stage, cfg)
    ops = sorted(row for row in cfg.operations if OWNERS[row[0]] == spec.stage_id)
    return _stable_hash([base, ops]) if ops else base


@dataclass(frozen=True)
class PagePlan:
    modules: tuple[Module, ...]
    digest: str
    operations: tuple = ()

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
        graph = PipelineGraph(nodes, frozenset({"base_rgb", "top_rgb"}))
        if not any("layers" in spec.outputs for spec in graph.ordered_specs):
            raise ValueError("Missing render target layers")
        return graph


def compile_plan(cfg, registry=BUILTINS):
    """Exclude paths and desktop state from the immutable render identity."""
    resolve_operations(cfg)
    rows = tuple(sorted(r for r in cfg.operations if OWNERS[r[0]] != "match.pages"))
    return _compile(cfg.align, cfg.mask, cfg.resource, cfg.output.blend_id, registry, rows)


@lru_cache(maxsize=64)
def _compile(align, mask, resource, blend_id, registry, rows):
    from ..domain.config import ConfigV2, OutputConfig
    cfg = ConfigV2(align=align, mask=mask, resource=resource, output=OutputConfig(blend_id=blend_id))
    coverage = next(key for key, mode in COVERAGE.items() if cfg.mask.mask_coverage == mode)
    if cfg.mask.coverage_impl:
        coverage = cfg.mask.coverage_impl
        registry.resolve("mask.coverage", coverage, cfg.mask.coverage_version)
        if coverage in COVERAGE:
            raise ValueError("Built-in masks use mask_coverage")
    slots = (("align.geometry", "builtin.geometry"), ("mask.detect_top", "builtin.detect"),
             ("mask.coverage", coverage), ("enhance.top", "builtin.source"),
             ("enhance.sharpen", "builtin.sharpen"), ("enhance.clean_oob", "builtin.bounds"),
             ("blend.soft_alpha", cfg.output.blend_id))
    modules = tuple(registry.resolve(*key) for key in slots)
    digest = _stable_hash(dict(template=TEMPLATE, revision=12, operations=rows, modules=[(m.slot, m.implementation, m.version) for m in modules],
                               align=align_params_fingerprint(cfg), mask=mask_params_fingerprint(cfg),
                               sharpen=int(cfg.align.top_sharpen), gpu=cfg.resource.use_gpu_directml))
    return PagePlan(modules, digest, rows)
