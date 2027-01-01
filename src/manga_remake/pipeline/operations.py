"""Named algorithm boundaries inside cached stages. Each invocation owns its trace."""
from copy import deepcopy
from hashlib import sha256
from time import perf_counter

import numpy as np

from ..domain.errors import EngineError, ErrorCode, PipelineStage
from ..inference.device import emit_inference_log
from .cache import NoopCache, StageCacheKey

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


class ImageSteps(Steps):
    """Memoize opt-in, single-image built-ins within the stage cache's byte limit."""

    def __init__(self, ctx, spec):
        super().__init__(ctx.config, ctx.cancel_token, spec.pipeline_stage)
        self.spec = spec
        self.cache = ctx.cache
        self.refresh = ctx.refresh
        self.enabled = (not isinstance(ctx.cache, NoopCache) and not ctx.simulated
                        and spec.device_requirement == "cpu" and not ctx.config.resource.use_gpu_directml
                        and not self.bound)
        self.pending = []
        self._pixels = {}

    def run_image(self, slot, image, params, default, *args):
        if not self.enabled:
            return self.run(slot, default, *args)
        self.token.check_cancelled(self.stage)
        if id(image) not in self._pixels:
            self._pixels[id(image)] = sha256(np.ascontiguousarray(image)).hexdigest()
        key = StageCacheKey(
            stage_id=slot, stage_version=repr(self.version(slot)),
            input_fingerprints=(self._pixels[id(image)], str(image.shape), image.dtype.str),
            crop_region="decoded", coord_space="image", model_digest=self.spec.version,
            params_hash=repr(params), device_key=self.spec.device_requirement,
        )
        cached = None if self.refresh else self.cache.get(key)
        if cached is not None:
            value = self.run(slot, deepcopy, cached)
            self.records[-1]["cache_hit"] = True
            emit_inference_log("info", "image_operation_cache_hit", slot=slot)
            return value
        value = self.run(slot, default, *args)
        self.pending.append((key, deepcopy(value)))
        return value

    def commit(self):
        self.token.check_cancelled(self.stage)
        for key, value in self.pending:
            self.cache.put(key, value)
        self.pending.clear()
