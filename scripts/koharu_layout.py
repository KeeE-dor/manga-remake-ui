import sys,os,gc,site,glob as _glob
from pathlib import Path
_exe_dir = Path(sys.executable).parent
_py_roots = []
for _r in (_exe_dir, _exe_dir.parent, Path(sys.prefix), Path(getattr(sys, 'base_prefix', sys.prefix))):
    if _r not in _py_roots:
        _py_roots.append(_r)
for _r in _py_roots:
    for _cand in (
        _r / 'Lib' / 'site-packages',
        *_glob.glob(str(_r / 'lib' / 'python*' / 'site-packages')),
        *_glob.glob(str(_r / 'lib' / 'python*' / 'dist-packages')),
        _r / 'lib' / 'python3' / 'dist-packages',
    ):
        _s = str(_cand)
        if os.path.isdir(_s) and _s not in sys.path:
            site.addsitedir(_s)
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',NO_ALBUMENTATIONS_UPDATE='1',RFDETR_NO_TELEMETRY='1',DO_NOT_TRACK='1',YOLO_OFFLINE='true')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','max_split_size_mb:128')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')

def check_dependencies():
    import importlib.util
    required = (
        ('torch', 'torch'), ('torchvision', 'torchvision'), ('einops', 'einops'), ('rich', 'rich'),
        ('rfdetr', 'rfdetr'),
        ('safetensors', 'safetensors'),
        ('cv2', 'opencv-python'),
        ('numpy', 'numpy'),
    )
    missing = []
    errors = []
    for mod, pkg in required:
        try:
            spec = importlib.util.find_spec(mod)
        except Exception as exc:
            missing.append(f'{mod} ({pkg})' if pkg != mod else mod)
            errors.append(f'{mod}: {type(exc).__name__}: {exc}')
            continue
        if spec is None:
            missing.append(f'{mod} ({pkg})' if pkg != mod else mod)
            errors.append(f"{mod}: ModuleNotFoundError: No module named '{mod}'")
    if missing:
        print('MISSING_DEPS: ' + ', '.join(missing), file=sys.stderr)
        for line in errors:
            print(line, file=sys.stderr)
        return 2
    print('OK', file=sys.stdout)
    return 0

if __name__=='__main__' and '--check-deps' in sys.argv[1:]:
    sys.exit(check_dependencies())

_script_dir = str(Path(__file__).resolve().parent)
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

import json
import struct
import time
import contextlib
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from layout import align as _align_mod, runtime as _runtime_mod
from layout.protocol import (
    SIDE,
    TEXT, EFFECT, BUBBLE, PANEL,
    FLAG_ROMA, FLAG_ALIGN_ONLY, FLAG_NATIVE_TOP, FLAG_ALIGN_OPTIONS, FLAG_NATIVE_TOP_PRIOR,
    WARP_AUTO, WARP_GLOBAL_H, WARP_PANEL_AFFINE, WARP_SMOOTH_NONRIGID,
    RESAMPLE_LANCZOS4, RESAMPLE_CUBIC,
    TONE_OFF, TONE_AUTO, TONE_GENTLE, TONE_STRONG,
    SHARPEN_OFF, SHARPEN_LIGHT, SHARPEN_MEDIUM, SHARPEN_STRONG,
    MASK_COMPACT, MASK_STANDARD, MASK_WIDE,
    MASK_COVERAGE_TEXT_ONLY, MASK_COVERAGE_PLAIN_BUBBLE,
    _DEFAULT_ALIGN_OPTS, _NONRIGID_PRESETS, _SHARPEN_PRESETS,
    _log, read_bytes, _parse_align_options, _read_khl_request, _emit_page_log,
)
from layout.geometry import (
    grow, _mask_bbox, _as_roi, _roi_overlap_count, _roi_to_window, _write_roi_or,
    _bbox_slices, _fill_holes_sub, _fill_holes, _upsample_mask_roi, _postprocess_kept_masks,
    select_connected, roi_sub, roi_in_window,
)
from layout.runtime import (
    _DEFAULT_MODEL_SPECS, _load_model_spec,
    WEIGHT_SIZE, WEIGHT_SHA, ROMA_WEIGHT_SIZE, ROMA_WEIGHT_SHA,
    verify_file_integrity, _resolve_model_path,
    _mps_available, _resolve_device, _release_cuda, _cuda_vram_mb, _trim_cuda_cache,
    _DEFAULT_KEEP_BOTH_MIN_FREE_GB, _should_keep_both_on_cuda,
    _load_koharu_weights, Detector, _set_roma_device, load_roma,
)
from layout.enhance import (
    _build_tone_lut, _apply_top_tone_match, _apply_top_sharpen,
    _trim_residual_white_slit, _trim_white_scan_side, _trim_white_scan_rim,
    _clean_oob_pixels,
)
from layout.align import (
    _build_atomic_text_regions, _solidify_panel_mask, _interp_flag,
    _precompute_grad_half, _grad_cosine_score_half, _resize_mask_to,
    _center_resize_with_bounds, _sample_roma_correspondences, _build_roma_valid_mask,
    _is_valid_homography_for_dims, _is_valid_homography, _refine_homography,
    _fit_global_homography, _warp_perspective_with_bounds, _norm_conv_2d,
    _build_nonrigid_maps, _fit_smooth_residual_field, _try_smooth_residual_warp,
    _fit_panel_affine_native, _apply_panel_affine_roi, _refine_panels_from_native,
    _try_global_homography_warp, _apply_roma_warp_with_bounds, _apply_roma_warp,
    _ORIG_APPLY_ROMA_WARP, _resize_prior_fallback,
    _invoke_roma_on_device, _offload_roma_to_cpu, _run_roma_match, refine,
)


from layout.mask import (
    MASK_THRESH, _LAST_COMPOSE_STATS, InkEvidence, MaskWorkspace,
    build_ink_evidence, _new_workspace, _strong_ink_mask, _compute_unchanged_wall,
    _solidify_and_merge_bubbles_roi, _solidify_and_merge_bubbles,
    _split_touching_bubble, _extract_bubble_rooms, _is_plain_paper_room,
    _expand_plain_room, _trace_protruding_ink, _find_owner_room,
    _context_agrees_with_shift, _is_shifted_unchanged_art, _is_contrast_only_unchanged,
    _rescue_changed_prior_subclusters, _collect_changed_prior, _detect_oob_border,
    _prune_zero_strong_fragments, _absorb_white_box_on_black, _absorb_ring_cc,
    _absorb_white_halo_rim, _grow_clip_wall, _room_changed_text_cover,
    _filter_recovered_components, _trace_local_changed_ink,
    _extend_oob_plain_bubbles, _apply_active_rooms, _add_inside_glyph_cover,
    _collect_changed_glyph_cover, _collect_changed_regions,
    _protect_external_lineart, compose,
)


def _align_page_top(base, top, raw, root, detector, opts, run_roma, w, h, top_prior=None):
    if not run_roma:
        if top_prior is None:
            aligned, in_bounds = _center_resize_with_bounds(top, w, h, _interp_flag(opts['resample_filter']))
            warped_p = None
        else:
            aligned, in_bounds, warped_p = _center_resize_with_bounds(
                top, w, h, _interp_flag(opts['resample_filter']), top_prior=top_prior
            )
        metrics = {
            'mode': 'identity' if in_bounds.all() else 'center_resize',
            'p90_res': 0.0, 'grad_before': 0.0, 'grad_after': 0.0,
            'panel_hits': 0, 'in_bounds_pct': round(float(in_bounds.mean()) * 100.0, 2),
        }
        return (aligned, in_bounds, metrics, 0, warped_p) if top_prior is not None else (aligned, in_bounds, metrics, 0)
    t1 = time.perf_counter()
    if top_prior is None:
        ref_res = refine(base, top, raw, root, detector=detector, options=opts, return_bounds=True)
    else:
        ref_res = refine(base, top, raw, root, detector=detector, options=opts, return_bounds=True, top_prior=top_prior)
    roma_ms = round((time.perf_counter() - t1) * 1000)
    if isinstance(ref_res, tuple):
        aligned, in_bounds, metrics = ref_res[0], ref_res[1], ref_res[2]
        warped_p = ref_res[3] if len(ref_res) >= 4 else _resize_prior_fallback(top_prior, w, h)
        return (aligned, in_bounds, metrics, roma_ms, warped_p) if top_prior is not None else (aligned, in_bounds, metrics, roma_ms)
    metrics = {
        'mode': 'mock', 'p90_res': 0.0, 'grad_before': 0.0, 'grad_after': 0.0,
        'panel_hits': 0, 'in_bounds_pct': 100.0,
    }
    in_bounds = np.ones((h, w), dtype=bool)
    warped_p = _resize_prior_fallback(top_prior, w, h)
    return (ref_res, in_bounds, metrics, roma_ms, warped_p) if top_prior is not None else (ref_res, in_bounds, metrics, roma_ms)


def _post_align_top(base, top, in_bounds, metrics, opts, prior, warped_top_prior):
    top, tone_status = _apply_top_tone_match(base, top, in_bounds, opts['tone_match'])
    in_bounds, rim_trim_px = _trim_white_scan_rim(
        cv2.cvtColor(base, cv2.COLOR_RGB2GRAY), cv2.cvtColor(top, cv2.COLOR_RGB2GRAY), in_bounds
    )
    metrics['rim_trim_px'] = rim_trim_px
    metrics['in_bounds_pct'] = round(float(in_bounds.mean()) * 100.0, 2)
    if warped_top_prior is not None:
        prior = np.maximum(prior, np.where(in_bounds, warped_top_prior, np.uint8(0)))
    return top, in_bounds, tone_status, prior


def _process_page(req, root, detector, writer):
    t_page = time.perf_counter()
    w, h, flags, opts, base, top, prior, top_prior = req
    run_roma, align_only = bool(flags & FLAG_ROMA), bool(flags & FLAG_ALIGN_ONLY)
    raw, raw_ms, top_ms, compose_ms = [], 0, 0, 0
    if not align_only or run_roma:
        t0 = time.perf_counter()
        raw = detector.detect(base)
        raw_ms = round((time.perf_counter() - t0) * 1000)
    if top_prior is None:
        top, in_bounds, metrics, roma_ms = _align_page_top(base, top, raw, root, detector, opts, run_roma, w, h)
        warped_top_prior = None
    else:
        top, in_bounds, metrics, roma_ms, warped_top_prior = _align_page_top(
            base, top, raw, root, detector, opts, run_roma, w, h, top_prior=top_prior
        )
    top, in_bounds, tone_status, prior = _post_align_top(base, top, in_bounds, metrics, opts, prior, warped_top_prior)
    raw_objs, translated = sum(map(len, raw)), None
    if align_only:
        mask, text = np.zeros((h, w), dtype=np.uint8), np.zeros((h, w), dtype=np.uint8)
        top_objs, c_stats = 0, {'recovered_ink_px': 0, 'oob_plain_px': 0}
    else:
        t2 = time.perf_counter()
        translated = detector.detect(top)
        top_ms = round((time.perf_counter() - t2) * 1000)
        t3 = time.perf_counter()
        _LAST_COMPOSE_STATS.update(recovered_ink_px=0, oob_plain_px=0)
        mask, text = compose(
            base, top, raw, translated, prior, valid_bounds=in_bounds,
            mask_expand=opts['mask_expand'], mask_coverage=opts['mask_coverage'],
        )
        compose_ms = round((time.perf_counter() - t3) * 1000)
        top_objs, c_stats = sum(map(len, translated)), dict(_LAST_COMPOSE_STATS)
    top = _clean_oob_pixels(base, _apply_top_sharpen(top, opts['sharpen_level']), in_bounds, mask)
    writer.write(struct.pack('<4sIII', b'KHL1', int(detector.device in ('cuda', 'mps')), raw_objs, top_objs))
    for a in (top, mask, text):
        writer.write(memoryview(np.ascontiguousarray(a)))
    writer.flush()
    timings = {'raw_ms': raw_ms, 'roma_ms': roma_ms, 'top_ms': top_ms, 'compose_ms': compose_ms, 'total_ms': round((time.perf_counter() - t_page) * 1000)}
    counts = {'raw_objs': raw_objs, 'top_objs': top_objs, 'mask_px': int(np.count_nonzero(mask >= 128)), **c_stats}
    _emit_page_log(align_only, w, h, run_roma, opts, metrics, tone_status, timings, counts, detector.device)


def serve(root, reader, writer):
    detector = Detector(_resolve_model_path(root, 'MANGA_KOHARU_WEIGHTS', 'koharu.safetensors'))
    while True:
        req = _read_khl_request(reader)
        if req is None:
            return
        _process_page(req, root, detector, writer)
        _trim_cuda_cache(detector)

if __name__=='__main__':
    with contextlib.redirect_stdout(sys.stderr):
        serve(Path(__file__).resolve().parents[1],sys.stdin.buffer,sys.__stdout__.buffer)

