"""Numeric-only real page checks. No source image or intermediate is persisted."""
from hashlib import sha256
from unittest.mock import patch

import numpy as np

from manga_remake.domain.config import ConfigV2, AlgorithmId
from manga_remake.engines.align import AlignmentEngine, engine, coarse, geometry, sampling
from manga_remake.engines.match import load_rgb
from manga_remake.inference.layout_service import LayoutInferenceService
from manga_remake.inference.onnx_service import OnnxSessionManager
from manga_remake.layout import align
from manga_remake.pipeline.stage import StageContext
from .engine_checks import inventory
from .khl_capture import _legacy_scripts_path


def _hash(image):
    return sha256(image.tobytes()).hexdigest()[:16]


def _coarse_probe(base, top, manager, index, rust):
    ctx = StageContext(ConfigV2())
    src, dst, metrics = coarse.correspondences(base, top, manager, ctx.cancel_token)
    matrix, ids = geometry.ransac(src, dst, 5.)
    direct = sampling.direct_resize(top, base.shape[:2])
    expected = rust["coarse_align_suite1_xfeat"][index]
    expected_direct = rust["coarse_align_suite2_direct"][index]
    homography = matrix is not None and len(ids) >= 16 and len(ids)/len(src) >= .35
    route = "Homography" if homography else "DirectResize"
    probe = direct
    if homography:
        inverse = np.linalg.inv(matrix)
        probe = sampling.warp(top, base.shape[:2], lambda xy: geometry.project(inverse, xy))
    metrics.update(fixed_inliers=len(ids), fixed_route=route, rust_route=expected["mode_used"],
                   direct_hash_equal=_hash(direct) == expected_direct["aligned_sha16"],
                   fixed_hash_equal=_hash(probe) == expected["aligned_sha16"])
    inverse, reason = coarse.estimate(src, dst, top.shape[:2], base.shape[:2], False, metrics)
    result = coarse.Coarse(direct, AlgorithmId.ALIGN_DIRECT_RESIZE, reason, metrics)
    if not reason:
        result.image = sampling.warp(top, base.shape[:2], inverse)
        result.route = AlgorithmId.ALIGN_XFEAT_HOMOGRAPHY
    coarse.check_patch(base, top, result)
    metrics.update(production_route=result.route, production_fallback=result.reason,
                   production_mae=coarse._mae(base, result.image))
    metrics["passed"] = metrics["fixed_hash_equal"] and metrics["direct_hash_equal"] and route == expected["mode_used"]
    return metrics


def _capture(stage, base, top):
    match, detect = align._run_roma_match, engine._ctd
    fields, priors = [], []

    def run_match(*args, **kwargs):
        output = match(*args, **kwargs)
        fields.extend(output[:2])
        return output

    def run_ctd(*args, **kwargs):
        result = detect(*args, **kwargs)
        priors.append(result.copy())
        return result

    with patch.object(align, "_run_roma_match", run_match), patch.object(engine, "_ctd", run_ctd):
        output = stage.run(dict(base_rgb=base, top_rgb=top), StageContext(ConfigV2()))
    if len(fields) != 2 or len(priors) != 2 or priors[1].shape != top.shape[:2]:
        raise ValueError("Native path skipped RoMa or CTD")
    return output, fields, priors


def _compare(legacy, stage, base, top, frozen):
    output, fields, priors = _capture(stage, base, top)
    result = output["align_result"]
    rgb, valid, metrics, warped = legacy._apply_roma_warp_with_bounds(
        base, top, output["raw_layout"], *fields, top_prior=priors[1]
    )
    rgb, valid, _, prior = legacy._post_align_top(
        base, rgb, valid, metrics, legacy._DEFAULT_ALIGN_OPTS, priors[0], warped
    )
    diff = dict(top=int(np.count_nonzero(np.any(rgb != result.aligned_top, axis=2))),
                valid=int(np.count_nonzero(valid != result.valid_mask)),
                prior=int(np.count_nonzero(prior != result.warped_prior)))
    report = result.report
    same = (result.route == metrics["mode"] == frozen["route"]
            and metrics["in_bounds_pct"] == frozen["in_bounds_pct"]
            and report.details["refinement"]["flags"] == (29 if base.shape != top.shape else 25))
    return dict(passed=same and not any(diff.values()), diff_px=diff, route=result.route,
                reference_route=metrics["mode"], frozen_route=frozen["route"], device=report.device,
                direct=report.actual_algorithm, warnings=list(report.warning_codes), details=report.details)


def _synthetic_case(kind):
    import cv2
    h, w = 256, 320
    y, x = np.indices((h, w), dtype=np.float32)
    top = np.random.default_rng(10).integers(0, 256, (h, w, 3), np.uint8)
    top = cv2.GaussianBlur(top, (5, 5), .85)
    offset = dict(identity=0, translation=6, curve=5*np.sin(y/32),
                  panel=np.where(x < w//2, 6., -5.), low=0)[kind]
    xt = (x + offset).astype(np.float32)
    base = cv2.remap(top, xt, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    field = np.stack(((xt+.5)*2/w-1, (y+.5)*2/h-1), axis=2)
    conf = np.full(x.shape, 0 if kind == "low" else 1, dtype=np.float32)
    panels = [x < w//2, x >= w//2] if kind == "panel" else []
    return base, top, [[], [], [], panels], field, conf


def _fixed_geometry(legacy):
    rows = []
    for kind in ("identity", "translation", "curve", "panel", "low"):
        inputs = _synthetic_case(kind)
        for mode in range(4):
            for interpolation in range(2):
                rows.append(_compare_geometry(legacy, inputs, kind, mode, interpolation))
    return rows


def _compare_geometry(legacy, inputs, kind, mode, interpolation):
    opts = dict(warp_mode=mode, resample_filter=interpolation, top_prior=inputs[1][:, :, 0])
    reference = legacy._apply_roma_warp_with_bounds(*inputs, **opts)
    new = align._apply_roma_warp_with_bounds(*inputs, **opts)
    same = all(np.array_equal(new[i], reference[i]) for i in (0, 1, 3))
    return dict(case=kind, mode=mode, filter=interpolation, route=new[2]["mode"],
                passed=same and new[2] == reference[2])


def check_alignment(root, raw_dir, top_dir, baseline_path):
    baseline, raw, tops = inventory(root, raw_dir, top_dir, baseline_path)
    rust = baseline["rust_reference"]
    with _legacy_scripts_path(root):
        import koharu_layout as legacy
    fixed = _fixed_geometry(legacy)
    models = root / "models"
    cpu = OnnxSessionManager(models, requested_device="cpu")
    sessions = OnnxSessionManager(models)
    layout = LayoutInferenceService(models)
    stage = AlignmentEngine(sessions, layout)
    rows = {}
    try:
        for i, entry in enumerate(baseline["target_availability"]["files"]):
            target = entry.get("target_id")
            if target not in ("005", "006", "045", "120"):
                continue
            j = rust["coarse_align_suite2_direct"][i]["matched_idx"]
            if j != rust["coarse_align_suite1_xfeat"][i]["matched_idx"]:
                raise ValueError("Reference pairs differ between suites")
            base, top = load_rgb(raw[i]), load_rgb(tops[j])
            initial = _coarse_probe(base, top, cpu, i, rust)
            refined = _compare(legacy, stage, base, top, baseline["suite2_text_rows"][i])
            rows[target] = dict(passed=initial["passed"] and refined["passed"], coarse=initial, refined=refined)
        if len(rows) != 4:
            raise FileNotFoundError("Missing four registered alignment pairs")
        passed = all(r["passed"] for r in [*rows.values(), *fixed])
        passed &= layout.detector_load_count == layout.roma_load_count == 1
        return dict(passed=passed, pages=len(rows), rows=rows, fixed=fixed,
                    detector_load_count=layout.detector_load_count, roma_load_count=layout.roma_load_count)
    finally:
        cpu.release_all()
        sessions.release_all()
        layout.release_all()
