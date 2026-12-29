"""P5 reference replay. Only numeric differences leave memory."""
from dataclasses import replace
from itertools import product
import json
import time
from unittest.mock import patch

import cv2
import numpy as np

from manga_remake.domain.config import ConfigV2, MaskCoverageMode, MaskExpandLevel
from manga_remake.domain.types import PageRef
from manga_remake.engines.align import AlignmentEngine
from manga_remake.engines.blend import BlendEngine
from manga_remake.engines.mask import DetectionStage, MaskEngine, EnhancementStage
from manga_remake.engines.match import load_rgb
from manga_remake.inference.layout_service import LayoutInferenceService
from manga_remake.inference.onnx_service import OnnxSessionManager
from manga_remake.layout import mask
from manga_remake.layout.geometry import _as_roi, _bbox_slices, _roi_to_window, _write_roi_or
from manga_remake.pipeline.stage import StageContext
from .alignment_checks import _capture, _hash
from .comparator import blend_soft_alpha_exact, compare_masks
from .khl_capture import _git_head_sha, _legacy_scripts_path, _scan_dir_images

TARGETS = ("005", "006", "017", "023", "025")


def _samples(raw_dir, top_dir, baseline_path):
    from tools.verify import _load_baseline_pair_fingerprints
    frozen = _load_baseline_pair_fingerprints(baseline_path)
    supplemental = baseline_path.parents[2] / ".local" / "p5-samples.json"
    if not supplemental.is_file():
        raise FileNotFoundError("Missing confirmed P5 supplemental manifest")
    extra = json.loads(supplemental.read_text(encoding="utf8"))
    paths = [_scan_dir_images(d) for d in (raw_dir, top_dir)]
    for key in TARGETS:
        hashes = frozen.get(key) or extra.get(key)
        if not hashes or len(hashes) != 2:
            raise FileNotFoundError("Missing confirmed P5 pair " + key)
        pair = []
        for side, files, digest in zip(("raw", "top"), paths, hashes, strict=True):
            matches = [p for p in files if p.stem == key]
            if len(matches) != 1:
                raise FileNotFoundError("Missing or ambiguous P5 " + side + " " + key)
            ref = PageRef(side, key, key, digest, path=matches[0])
            pair.append(load_rgb(ref))
        yield key, *pair


def _diff(ref, actual):
    delta = ref != actual
    if delta.ndim == 3:
        delta = np.any(delta, axis=2)
    return int(delta.sum())


def _prior_diff(legacy, base, top, state, fields, priors):
    result = state["align_result"]
    rgb, valid, metrics, warped = legacy._apply_roma_warp_with_bounds(
        base, top, state["raw_layout"], *fields, top_prior=priors[1])
    rgb, valid, _, prior = legacy._post_align_top(
        base, rgb, valid, metrics, legacy._DEFAULT_ALIGN_OPTS, priors[0], warped)
    error = cv2.absdiff(prior, result.warped_prior)
    flip = (prior >= 128) != (result.warped_prior >= 128)
    return dict(top_px=_diff(rgb, result.aligned_top), valid_px=_diff(valid, result.valid_mask),
                prior_max_u8=int(error.max()), prior_mae_u8=float(error.mean()),
                flips_valid=int((flip & valid).sum()), flips_oob=int((flip & ~valid).sum()),
                invalid_prior_changes=_diff(prior[~valid], priors[0][~valid]))


def _nearby_rooms(state, kernel):
    """Potential contact regions between distinct rooms, independent of coverage."""
    h, w = state["align_result"].valid_mask.shape
    bubbles = mask._solidify_and_merge_bubbles_roi(state["raw_layout"][2], state["translated"][2], h, w)
    radius = max(2, min(9, round(min(h, w) / 430)))
    _, parents = mask._extract_bubble_rooms(bubbles, radius, h, w)
    seen = np.zeros((h, w), bool)
    contact = np.zeros_like(seen)
    for sub, bbox in parents:
        if bbox is None:
            continue
        roi = _bbox_slices(bbox, kernel.shape[0] // 2, h, w)
        window = _roi_to_window(sub, bbox, roi)
        grown = cv2.dilate(window.astype(np.uint8), kernel).astype(bool)
        contact[roi] |= seen[roi] & grown
        seen[roi] |= grown
    return contact


def _regions(state):
    valid = state["align_result"].valid_mask
    union = np.zeros_like(valid)
    for groups in (state["raw_layout"], state["translated"]):
        for bubble in groups[2]:
            roi = _as_roi(bubble)
            if roi:
                _write_roi_or(union, *roi)
    kernel = np.ones((7, 7), np.uint8)
    rim = cv2.morphologyEx(union.astype(np.uint8), cv2.MORPH_GRADIENT, kernel).astype(bool)
    edge = cv2.morphologyEx(valid.astype(np.uint8), cv2.MORPH_GRADIENT, kernel).astype(bool)
    return dict(valid=valid, oob=~valid, bubble_rim=rim, valid_edge=edge,
                near_rooms=_nearby_rooms(state, kernel))


def compare_case(legacy, state, cfg, regions):
    aligned = state["align_result"]
    base, top, valid = state["base_rgb"], aligned.aligned_top, aligned.valid_mask
    ref, text = legacy.compose(base, top, state["raw_layout"], state["translated"],
                               aligned.warped_prior, valid_bounds=valid,
                               mask_expand=cfg.mask.mask_expand, mask_coverage=cfg.mask.mask_coverage)
    sharp = legacy._apply_top_sharpen(top, cfg.align.top_sharpen)
    processed = legacy._clean_oob_pixels(base, sharp, valid, ref)
    ref = np.where(ref >= 128, np.uint8(255), np.uint8(0))
    expected = blend_soft_alpha_exact(base, processed, ref)
    data = dict(state)
    ctx = StageContext(cfg)
    for stage in (MaskEngine(), EnhancementStage(), BlendEngine()):
        data.update(stage.run(data, ctx))
    result, layers = data["mask_result"], data["layers"]
    metrics = dict(mask=compare_masks(ref, layers.mask), text=compare_masks(text, result.text_mask),
                   oob=compare_masks(np.where(valid, 0, ref), result.oob_mask),
                   corrected_top_px=_diff(processed, layers.top), flattened_px=_diff(expected, layers.flattened))
    passed = (not metrics["corrected_top_px"] and not metrics["flattened_px"]
              and all(metrics[k]["diff_pixels"] == 0 for k in ("mask", "text", "oob")))
    region_stats = {name: dict(area=int(area.sum()), covered=int(np.count_nonzero(layers.mask[area])),
                               diff=_diff(ref[area], layers.mask[area])) for name, area in regions.items()}
    return dict(passed=passed, **metrics, regions=region_stats, changed_px=_diff(base, layers.flattened),
                mask_px=int(np.count_nonzero(layers.mask)), processed_sha16=_hash(layers.top))


def _page(legacy, align, detect, key, base, top):
    start = time.monotonic()
    state, fields, priors = _capture(align, base, top)
    aligned = state["align_result"]
    prior = _prior_diff(legacy, base, top, state, fields, priors)
    del fields, priors
    state["base_rgb"] = base
    initial = _hash(aligned.aligned_top)
    cfg = ConfigV2()
    detector = detect.layout.get_detector()
    with patch.object(detector, "detect", wraps=detector.detect) as detect_top:
        state.update(detect.run(state, StageContext(cfg)))
        if detect_top.call_count != 1:
            raise ValueError("Expected exactly one top detection")
        detector_input = _hash(detect_top.call_args.args[0])
    if state["translated"] is None:
        raise ValueError("Missing top detection on " + key)
    regions = _regions(state)
    cases = {}
    for mode, level in product(MaskCoverageMode, MaskExpandLevel):
        mask_cfg = replace(cfg.mask, mask_coverage=mode, mask_expand=level)
        row = compare_case(legacy, state, replace(cfg, mask=mask_cfg), regions)
        if key in ("005", "006") and not row["changed_px"]:
            row["passed"] = False
        cases[mode.name + "/" + level.name] = row
    if key in ("005", "006"):
        if cases["TEXT_ONLY/STANDARD"]["mask_px"] == cases["PLAIN_BUBBLE/STANDARD"]["mask_px"]:
            raise ValueError("Dual-mode coverage is indistinguishable on " + key)
    passed = (not any(prior.values()) and initial == detector_input == _hash(aligned.aligned_top)
              and len(cases) == 6 and all(r["passed"] for r in cases.values()))
    return dict(passed=passed, route=aligned.route, prior=prior, aligned_sha16=initial,
                detector_input_sha16=detector_input, device=align.layout.actual_device,
                cases=cases, seconds=round(time.monotonic()-start, 3))


def check_masks(root, raw_dir, top_dir, baseline_path):
    baseline = json.loads(baseline_path.read_text(encoding="utf8"))["real_dual_mode"]
    if _git_head_sha(root) != baseline["rust_reference"]["rs_git_head"]:
        raise ValueError("Wrong reference revision")
    with _legacy_scripts_path(root):
        import koharu_layout as legacy
    manager = OnnxSessionManager(root / "models")
    layout = LayoutInferenceService(root / "models")
    align = AlignmentEngine(manager, layout)
    detect = DetectionStage(manager, layout)
    rows = {}
    try:
        for key, base, top in _samples(raw_dir, top_dir, baseline_path):
            rows[key] = _page(legacy, align, detect, key, base, top)
        passed = (set(rows) == set(TARGETS) and all(row["passed"] for row in rows.values())
                  and layout.detector_load_count == layout.roma_load_count == 1)
        return dict(passed=passed, pages=len(rows), rows=rows, detector_load_count=layout.detector_load_count,
                    roma_load_count=layout.roma_load_count)
    finally:
        layout.release_all()
        manager.release_all()
