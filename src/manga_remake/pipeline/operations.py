"""Named algorithm boundaries inside cached stages. Each invocation owns its trace."""
from time import perf_counter

from ..domain.errors import EngineError, ErrorCode, PipelineStage
from ..inference.device import emit_inference_log

SLOTS = {
    "match.pages": ("match.scan", "match.features", "match.score", "match.assign", "match.simple"),
    "align.geometry": ("align.coarse", "align.patch", "ctd.base", "ctd.top", "layout.base",
                       "align.warp", "align.tone", "align.rim", "align.prior"),
    "mask.detect_top": ("layout.top",),
    "mask.coverage": ("mask.rooms", "mask.evidence", "mask.regions", "mask.policy",
                      "mask.extend", "mask.protect", "mask.prune", "mask.modify", "mask.observe"),
    "enhance.sharpen": ("top.sharpen",),
    "enhance.clean_oob": ("top.bounds",),
    "blend.soft_alpha": ("blend.binary", "blend.full", "blend.blank"),
}
OWNERS = {key: stage for stage, keys in SLOTS.items() for key in keys}


def resolve_operations(config, registry=None):
    if not config.operations:
        return {}
    from .plan import BUILTINS
    reg = registry or BUILTINS
    result = {}
    for slot, impl, version in config.operations:
        if slot == "enhance.filter":
            reg.resolve(slot, impl, version)
            continue
        if slot not in OWNERS:
            raise ValueError(f"Unknown operation {slot}")
        result[slot] = reg.resolve(slot, impl, version)
    return result


class Steps:
    """An operator receives the same inputs as its built-in implementation."""

    def __init__(self, config=None, token=None, stage=PipelineStage.SEGMENT):
        self.bound = resolve_operations(config) if config else {}
        self.token = token
        self.stage = stage
        self.records = []

    def version(self, slot):
        item = self.bound.get(slot)
        return (item.implementation, item.version) if item else ("builtin", "1")

    def run(self, slot, default, *args, **kwargs):
        if self.token:
            self.token.check_cancelled(self.stage)
        op = self.bound.get(slot)
        name, version = self.version(slot)
        start = perf_counter()
        record = dict(slot=slot, implementation=name, version=version, status="failed")
        self.records.append(record)
        try:
            result = (op.factory if op else default)(*args, **kwargs)
            if self.token:
                self.token.check_cancelled(self.stage)
            record["status"] = "ok"
            return result
        except EngineError:
            raise
        except Exception as exc:
            if not op:
                raise
            raise EngineError(self.stage, ErrorCode.OTHER, f"{slot}: {name} failed",
                              source_chain=(type(exc).__name__,)) from exc
        finally:
            record["ms"] = round((perf_counter()-start)*1000, 3)
            level = "info" if record["status"] == "ok" else "warning"
            emit_inference_log(level, "operation_complete", **record)
