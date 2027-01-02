"""Coarse registration. Never modifies a pair or selects a replacement page."""
from dataclasses import dataclass, field
from functools import partial

import numpy as np

from ...domain.config import AlgorithmId as Id
from ...domain.errors import EngineError, ErrorCode, PipelineStage
from . import geometry as geo, patch, xfeat
from .sampling import direct_resize, warp


@dataclass
class Coarse:
    image: np.ndarray
    route: str
    reason: str | None = None
    metrics: dict = field(default_factory=dict)


def correspondences(base, top, manager, token):
    q, top_features = xfeat.extract(manager, top, token)
    p, base_features = xfeat.extract(manager, base, token)
    pairs = xfeat.mutual(top_features, base_features)
    return q[pairs[:, 0]], p[pairs[:, 1]], dict(top_points=len(q), base_points=len(p))


def _inverse(src, dst, matrix, thw, bhw, limit, metrics, tps):
    if tps:
        model = geo.fit_tps(dst, src)
        if model is None:
            return None, "singular_transform"
        reason = geo.quality(dst, src, model, bhw, thw, limit, metrics)
        return (None if reason else geo.grid_inverse(model, bhw)), reason
    reason = geo.quality(src, dst, lambda xy: geo.project(matrix, xy), thw, bhw, limit, metrics)
    inverse = np.linalg.inv(matrix)
    return lambda xy: geo.project(inverse, xy), reason


def estimate(src, dst, thw, bhw, tps, metrics):
    limit = min(10., max(5., min(bhw)*.004))
    metrics.update(matches=len(src), limit_px=limit)
    if len(src) < 16:
        return None, "insufficient_matches"
    matrix, ids = geo.ransac(src, dst, limit)
    metrics.update(inliers=len(ids), inlier_ratio=len(ids)/len(src))
    if matrix is None or len(ids) < 16 or len(ids)/len(src) < .35:
        return None, "insufficient_inliers"
    try:
        return _inverse(src[ids], dst[ids], matrix, thw, bhw, limit, metrics, tps)
    except (np.linalg.LinAlgError, ValueError):
        return None, "singular_transform"


def resize_geometry(base, top, manager, token):
    return Coarse(direct_resize(top, base.shape[:2]), Id.ALIGN_DIRECT_RESIZE)


def feature_geometry(base, top, manager, token, *, algorithm):
    shape = base.shape[:2]
    src, dst, metrics = correspondences(base, top, manager, token)
    inverse, reason = estimate(src, dst, top.shape[:2], shape, algorithm == Id.ALIGN_XFEAT_TPS, metrics)
    if reason:
        return Coarse(direct_resize(top, shape), Id.ALIGN_DIRECT_RESIZE, reason, metrics)
    token.check_cancelled(PipelineStage.ALIGN)
    return Coarse(warp(top, shape, inverse), algorithm, None, metrics)


GEOMETRY = {
    Id.ALIGN_DIRECT_RESIZE: resize_geometry,
    Id.ALIGN_XFEAT_HOMOGRAPHY: partial(feature_geometry, algorithm=Id.ALIGN_XFEAT_HOMOGRAPHY),
    Id.ALIGN_XFEAT_TPS: partial(feature_geometry, algorithm=Id.ALIGN_XFEAT_TPS),
}


def initial(base, top, manager, token, algorithm):
    if algorithm not in GEOMETRY:
        raise EngineError(PipelineStage.ALIGN, ErrorCode.INVALID_CONFIG, "Unknown coarse alignment")
    return GEOMETRY[algorithm](base, top, manager, token)


def check_patch(base, native, result):
    if result.route == Id.ALIGN_DIRECT_RESIZE:
        fixed = patch.register(base, result.image, result.metrics)
        if fixed is not None:
            result.image = fixed
            result.route += "+patch_homography"
        return
    reference = patch.thumbnail(patch.gray(base))
    error = patch.centered_mae(reference, patch.thumbnail(patch.gray(result.image)))
    result.metrics["xfeat_mae"] = error
    if error <= 20:
        return
    alt = direct_resize(native, base.shape[:2])
    fixed = patch.register(base, alt, result.metrics)
    candidate = alt if fixed is None else fixed
    alt_error = patch.centered_mae(reference, patch.thumbnail(patch.gray(candidate)))
    result.metrics["alternative_mae"] = alt_error
    if alt_error + 2 < error:
        result.image = candidate
        result.route = "direct_resize" if fixed is None else "resize+patch_check"
        result.reason = "high_xfeat_error"


def _mae(base, top):
    x = base.reshape(-1, 3)[::13, 1].astype(np.int16)
    return float(np.float32(abs(x - top.reshape(-1, 3)[::13, 1]).mean()))


def coarse_align(base, top, manager, ctx, *, steps=None):
    from ...pipeline.operations import Steps
    steps = steps or Steps(ctx.config, ctx.cancel_token, PipelineStage.ALIGN)
    cfg = ctx.config.align
    result = steps.run("align.coarse", initial, base, top, manager, ctx.cancel_token, cfg.algorithm_id)
    if result.image.shape != base.shape or result.image.dtype != np.uint8:
        raise EngineError(PipelineStage.ALIGN, ErrorCode.INVALID_SHAPE, "Coarse output must be base RGB8")
    ctx.cancel_token.check_cancelled(PipelineStage.ALIGN)
    before = _mae(base, result.image)
    if cfg.local_alignment and ctx.config.mask.model_id != Id.MASK_FULL_TOP:
        steps.run("align.patch", check_patch, base, top, result)
    after = _mae(base, result.image)
    result.metrics.update(mae_initial=before, mae_after=after, review_threshold=cfg.align_review_mae_threshold)
    return result
