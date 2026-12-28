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

import json
import hashlib
import struct
import time
import contextlib
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from rfdetr.config import RFDETRSeg2XLargeConfig
from rfdetr.models.lwdetr import build_model_from_config

_DEFAULT_MODEL_SPECS = {
    'koharu.safetensors': (
        186458372,
        '03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255',
    ),
    'roma.pt': (
        1095883548,
        '1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7',
    ),
}

def _load_model_spec(name):
    default_size, default_sha = _DEFAULT_MODEL_SPECS[name]
    manifest_path = Path(__file__).with_name('models_manifest.json')
    try:
        data = json.loads(manifest_path.read_text(encoding='utf-8'))
        entry = data.get('models', {}).get(name, {})
        return int(entry['size']), str(entry['sha256']).strip().lower()
    except Exception:
        return default_size, default_sha

WEIGHT_SIZE, WEIGHT_SHA = _load_model_spec('koharu.safetensors')
ROMA_WEIGHT_SIZE, ROMA_WEIGHT_SHA = _load_model_spec('roma.pt')
# loaded from models_manifest.json with built-in fallback

SIDE = 1920
TEXT, EFFECT, BUBBLE, PANEL = range(4)

FLAG_ROMA = 1
FLAG_ALIGN_ONLY = 2
FLAG_NATIVE_TOP = 4
FLAG_ALIGN_OPTIONS = 8
FLAG_NATIVE_TOP_PRIOR = 1 << 4

WARP_AUTO, WARP_GLOBAL_H, WARP_PANEL_AFFINE, WARP_SMOOTH_NONRIGID = range(4)
RESAMPLE_LANCZOS4, RESAMPLE_CUBIC = 0, 1
TONE_OFF, TONE_AUTO, TONE_GENTLE, TONE_STRONG = range(4)
SHARPEN_OFF, SHARPEN_LIGHT, SHARPEN_MEDIUM, SHARPEN_STRONG = range(4)
MASK_COMPACT, MASK_STANDARD, MASK_WIDE = range(3)

_DEFAULT_ALIGN_OPTS = {
    'warp_mode': WARP_AUTO,
    'nonrigid_strength': 1,
    'resample_filter': RESAMPLE_LANCZOS4,
    'tone_match': TONE_OFF,
    'sharpen_level': SHARPEN_OFF,
    'mask_expand': MASK_STANDARD,
}

_NONRIGID_PRESETS = {
    0: (2.4, 0.05, 0.025),
    1: (1.8, 0.08, 0.035),
    2: (1.2, 0.10, 0.050),
}

_SHARPEN_PRESETS = {
    SHARPEN_LIGHT: (0.35, 1.0, 14),
    SHARPEN_MEDIUM: (0.65, 1.1, 12),
    SHARPEN_STRONG: (1.00, 1.2, 10),
}

def verify_file_integrity(path, expected_size, expected_sha256):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"{p.name} 缺失或不存在: {p}")
    actual_size = p.stat().st_size
    if actual_size != expected_size:
        raise ValueError(f"{p.name} 文件大小不符（实际 {actual_size} 字节，预期 {expected_size} 字节）")
    digest = hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda: f.read(1048576), b''):
            digest.update(buf)
    actual_hex = digest.hexdigest().lower()
    expected_hex = expected_sha256.strip().lower()
    if actual_hex != expected_hex:
        raise ValueError(f"{p.name} SHA-256 校验失败（文件可能已损坏）")

def _mps_available():
    return hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()

def _resolve_device():
    if os.environ.get('MANGA_LAYOUT_FORCE_CPU') == '1':
        return 'cpu'
    if torch.cuda.is_available():
        return 'cuda'
    if _mps_available():
        return 'mps'
    return 'cpu'

def _release_cuda():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch, 'mps') and _mps_available():
        torch.mps.empty_cache()

_KEEP_BOTH_OOM_DISABLED = False
_DEFAULT_KEEP_BOTH_MIN_FREE_GB = 4.0

def _should_keep_both_on_cuda():
    if _KEEP_BOTH_OOM_DISABLED or os.environ.get('MANGA_LAYOUT_FORCE_CPU') == '1':
        return False
    raw = os.environ.get('MANGA_LAYOUT_KEEP_BOTH_ON_CUDA')
    if raw is not None:
        val = raw.strip().lower()
        if val in ('0', 'false', 'no', 'off'):
            return False
        if val in ('1', 'true', 'yes', 'on'):
            return bool(torch.cuda.is_available())
    if not torch.cuda.is_available():
        return False
    min_free_gb = _DEFAULT_KEEP_BOTH_MIN_FREE_GB
    raw_min_gb = os.environ.get('MANGA_LAYOUT_KEEP_BOTH_MIN_FREE_GB')
    if raw_min_gb is not None and raw_min_gb.strip():
        try:
            parsed = float(raw_min_gb.strip())
            if parsed >= 0.0 and parsed == parsed and parsed != float('inf'):
                min_free_gb = parsed
        except ValueError:
            pass
    try:
        free_bytes, _total_bytes = torch.cuda.mem_get_info()
        try:
            cached_free = max(0, int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()))
            free_bytes += cached_free
        except Exception:
            pass
        return free_bytes >= min_free_gb * (1024 ** 3)
    except Exception:
        return False

def _log(level, event, **fields):
    payload = {'level': str(level).lower(), 'event': str(event)}
    for k, v in fields.items():
        if v is not None:
            payload[k] = v
    try:
        sys.stderr.write('@KHL_LOG ' + json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + '\n')
        sys.stderr.flush()
    except Exception:
        pass


def _cuda_vram_mb():
    if not torch.cuda.is_available():
        return None, None
    try:
        free_b, total_b = torch.cuda.mem_get_info()
        return round(free_b / (1024 * 1024)), round(total_b / (1024 * 1024))
    except Exception:
        return None, None


def _load_koharu_weights(net, weights):
    missing, unexpected = net.load_state_dict(load_file(str(weights)), strict=False)
    allowed_missing = {k for k in missing if k == '_kp_active_mask' or k.endswith('._kp_active_mask')}
    blocking = [k for k in missing if k not in allowed_missing]
    if blocking or unexpected:
        raise RuntimeError(f'incompatible koharu weights: missing={blocking[:5]} unexpected={list(unexpected)[:5]}')

class Detector:
    def __init__(self, weights):
        t0 = time.perf_counter()
        verify_file_integrity(weights, WEIGHT_SIZE, WEIGHT_SHA)

        self.device = _resolve_device()
        self._on_device = self.device
        cfg = RFDETRSeg2XLargeConfig(resolution=SIDE,positional_encoding_size=160,
                                    num_classes=4,pretrain_weights=None)
        self.net = build_model_from_config(cfg)
        _load_koharu_weights(self.net, weights)
        self.net.eval().to(self.device)
        _log(
            'info',
            'detector_loaded',
            device=self.device,
            elapsed_ms=round((time.perf_counter() - t0) * 1000),
            weights=str(weights),
        )

    def move_to(self, target):
        if self._on_device != target:
            self.net.to(target)
            self._on_device = target
            if target == 'cpu':
                _release_cuda()

    def _prepare_canvas(self, rgb):
        h, w = rgb.shape[:2]
        scale = SIDE / max(w, h)
        canvas = np.full((SIDE, SIDE, 3), 255, np.uint8)
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        canvas[:rh, :rw] = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        return canvas, h, w

    def _extract_kept_masks(self, pred_logits, pred_masks):
        scores, labels = pred_logits.float().sigmoid().max(-1)
        if not torch.isfinite(scores).all() or not torch.isfinite(pred_masks).all():
            raise ValueError("nonfinite prediction")
        scores_cpu = scores.cpu().tolist()
        labels_cpu = labels.cpu().tolist()
        order = scores.argsort(descending=True).cpu().tolist()
        keep_indices = [i for i in order if labels_cpu[i] < 4 and scores_cpu[i] >= (.35, .4, .4, .5)[labels_cpu[i]]]
        return [(labels_cpu[i], pred_masks[i].float().squeeze().cpu().numpy()) for i in keep_indices]

    @torch.inference_mode()
    def detect(self, rgb):
        self.move_to(self.device)
        canvas, h, w = self._prepare_canvas(rgb)
        x = torch.from_numpy(canvas).to(self.device).float() / 255
        x = ((x - x.new_tensor([.485, .456, .406])) / x.new_tensor([.229, .224, .225])).permute(2, 0, 1).unsqueeze(0)
        try:
            with (torch.autocast('cuda', dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()) if self.device == 'cuda' else contextlib.nullcontext()):
                out = self.net(x)
        except (RuntimeError, TypeError, NotImplementedError) as _exc:
            if self.device != 'mps':
                raise
            _log('warn', 'detector_mps_fallback_cpu', reason=str(_exc)[:200])
            self.device = 'cpu'
            self.move_to('cpu')
            x = x.to('cpu')
            out = self.net(x)
        del x
        try:
            kept_masks = self._extract_kept_masks(out['pred_logits'][0], out['pred_masks'][0])
        finally:
            del out
        return _postprocess_kept_masks(kept_masks, h, w)

def grow(m, n):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))
    return cv2.dilate(m.astype(np.uint8), k) > 0


def _mask_bbox(mask):
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def _as_roi(item):
    if item is None:
        return None
    if isinstance(item, tuple):
        sub, bbox = item
        if bbox is None or sub is None:
            return None
        return sub, bbox
    if isinstance(item, np.ndarray):
        bbox = _mask_bbox(item)
        if bbox is None:
            return None
        y0, y1, x0, x1 = bbox
        return item[y0:y1, x0:x1], bbox
    return None


def _roi_overlap_count(sub1, b1, sub2, b2):
    if b1 is None or b2 is None:
        return 0
    y0 = max(b1[0], b2[0])
    y1 = min(b1[1], b2[1])
    x0 = max(b1[2], b2[2])
    x1 = min(b1[3], b2[3])
    if y0 >= y1 or x0 >= x1:
        return 0
    s1 = sub1[y0 - b1[0]:y1 - b1[0], x0 - b1[2]:x1 - b1[2]]
    s2 = sub2[y0 - b2[0]:y1 - b2[0], x0 - b2[2]:x1 - b2[2]]
    return int(np.count_nonzero(s1 & s2))


def _roi_to_window(sub, bbox, sl):
    wy0, wy1 = sl[0].start, sl[0].stop
    wx0, wx1 = sl[1].start, sl[1].stop
    out = np.zeros((wy1 - wy0, wx1 - wx0), dtype=bool)
    if bbox is None:
        return out
    y0, y1, x0, x1 = bbox
    iy0, iy1 = max(wy0, y0), min(wy1, y1)
    ix0, ix1 = max(wx0, x0), min(wx1, x1)
    if iy0 < iy1 and ix0 < ix1:
        out[iy0 - wy0:iy1 - wy0, ix0 - wx0:ix1 - wx0] = sub[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
    return out


def _write_roi_or(canvas, sub, bbox):
    if bbox is not None:
        y0, y1, x0, x1 = bbox
        canvas[y0:y1, x0:x1] |= sub


def _upsample_mask_roi(m, h, w):
    mb = _mask_bbox(m > 0)
    if mb is None:
        return None
    my0, my1, mx0, mx1 = mb
    mh, mw = m.shape[:2]
    factor = mh / max(h, w)
    half = (factor - 1.0) / 2.0
    x0 = 0 if mx0 == 0 else max(0, int(np.floor((mx0 - 1.0 - half) / factor)) - 2)
    x1 = w if mx1 >= mw else min(w, int(np.ceil((mx1 - half) / factor)) + 2)
    y0 = 0 if my0 == 0 else max(0, int(np.floor((my0 - 1.0 - half) / factor)) - 2)
    y1 = h if my1 >= mh else min(h, int(np.ceil((my1 - half) / factor)) + 2)
    if x1 <= x0 or y1 <= y0:
        return None
    M_roi = np.float32([
        [factor, 0.0, x0 * factor + half],
        [0.0, factor, y0 * factor + half],
    ])
    warped = cv2.warpAffine(
        m,
        M_roi,
        (x1 - x0, y1 - y0),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    sub = warped > 0
    sb = _mask_bbox(sub)
    if sb is None:
        return None
    sy0, sy1, sx0, sx1 = sb
    return np.ascontiguousarray(sub[sy0:sy1, sx0:sx1]), (y0 + sy0, y0 + sy1, x0 + sx0, x0 + sx1)


def _postprocess_kept_masks(kept_masks, h, w):
    groups = [[] for _ in range(4)]
    group_areas = [[] for _ in range(4)]
    for k, m in kept_masks:
        # Remap only the visible part of a top-left letterboxed page via exact ROI warp.
        roi = _upsample_mask_roi(m, h, w)
        if roi is None:
            continue
        sub, bbox = roi
        area = int(np.count_nonzero(sub))
        # Text and effect fragments are combined by pixel union downstream.
        if k in (BUBBLE, PANEL):
            dup = False
            for (old_sub, old_bbox), old_area in zip(groups[k], group_areas[k]):
                inter = _roi_overlap_count(sub, bbox, old_sub, old_bbox)
                if inter > 0 and inter > 0.72 * (area + old_area - inter):
                    dup = True
                    break
            if dup:
                continue
        groups[k].append((sub, bbox))
        group_areas[k].append(area)
    return groups


def _bbox_slices(bbox, pad, h, w):
    if bbox is None:
        return None
    y0, y1, x0, x1 = bbox
    return slice(max(0, y0 - pad), min(h, y1 + pad)), slice(max(0, x0 - pad), min(w, x1 + pad))


def _bbox_overlap_count(m1, b1, m2, b2):
    if b1 is None or b2 is None:
        return 0
    y0 = max(b1[0], b2[0])
    y1 = min(b1[1], b2[1])
    x0 = max(b1[2], b2[2])
    x1 = min(b1[3], b2[3])
    if y0 >= y1 or x0 >= x1:
        return 0
    return int(np.count_nonzero(m1[y0:y1, x0:x1] & m2[y0:y1, x0:x1]))


def _fill_holes_sub(sub_mask):
    u8 = sub_mask.astype(np.uint8)
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return sub_mask.copy()
    solid = np.zeros_like(u8)
    cv2.drawContours(solid, contours, -1, 1, thickness=cv2.FILLED)
    return solid > 0


def _fill_holes(mask):
    h, w = mask.shape[:2]
    sl = _bbox_slices(_mask_bbox(mask), 1, h, w)
    if sl is None:
        return mask.copy()
    sub = mask[sl].astype(np.uint8)
    contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask.copy()
    solid = np.zeros_like(sub)
    cv2.drawContours(solid, contours, -1, 1, thickness=cv2.FILLED)
    out = mask.copy()
    out[sl] = solid > 0
    return out


def _solidify_and_merge_bubbles_roi(raw_bubbles, top_bubbles, h, w):
    items = []
    for raw_b in raw_bubbles + top_bubbles:
        roi = _as_roi(raw_b)
        if roi is None:
            continue
        sub, bbox = roi
        sub = _fill_holes_sub(sub)
        items.append([sub, bbox, int(np.count_nonzero(sub))])
    if not items:
        return []
    merged = []
    for sub, bb, ba in items:
        matched = False
        for entry in merged:
            inter = _roi_overlap_count(sub, bb, entry[0], entry[1])
            if inter == 0:
                continue
            union = ba + entry[2] - inter
            if inter >= 0.55 * union:
                eb = entry[1]
                ny0 = min(bb[0], eb[0])
                ny1 = max(bb[1], eb[1])
                nx0 = min(bb[2], eb[2])
                nx1 = max(bb[3], eb[3])
                comb = np.zeros((ny1 - ny0, nx1 - nx0), dtype=bool)
                comb[eb[0] - ny0:eb[1] - ny0, eb[2] - nx0:eb[3] - nx0] |= entry[0]
                comb[bb[0] - ny0:bb[1] - ny0, bb[2] - nx0:bb[3] - nx0] |= sub
                comb = _fill_holes_sub(comb)
                entry[0], entry[1], entry[2] = comb, (ny0, ny1, nx0, nx1), int(np.count_nonzero(comb))
                matched = True
                break
        if not matched:
            merged.append([sub, bb, ba])
    # Drop tiny false bubbles (e.g. hollow heart symbols) nested inside a much larger bubble.
    kept = []
    for i, (sub, bb, ba) in enumerate(merged):
        nested = any(
            i != j and merged[j][2] > ba * 6 and _roi_overlap_count(sub, bb, merged[j][0], merged[j][1]) >= ba * 0.90
            for j in range(len(merged))
        )
        if not nested:
            kept.append((sub, bb))
    return kept


def _solidify_and_merge_bubbles(raw_bubbles, top_bubbles):
    items = []
    for raw_b in raw_bubbles + top_bubbles:
        if not raw_b.any():
            continue
        b = _fill_holes(raw_b)
        items.append([b, _mask_bbox(b), int(np.count_nonzero(b))])
    if not items:
        return []
    merged = []
    for b, bb, ba in items:
        matched = False
        for entry in merged:
            inter = _bbox_overlap_count(b, bb, entry[0], entry[1])
            if inter == 0:
                continue
            union = ba + entry[2] - inter
            if inter >= 0.55 * union:
                comb = _fill_holes(entry[0] | b)
                entry[0], entry[1], entry[2] = comb, _mask_bbox(comb), int(np.count_nonzero(comb))
                matched = True
                break
        if not matched:
            merged.append([b, bb, ba])
    # Drop tiny false bubbles (e.g. hollow heart symbols) nested inside a much larger bubble.
    kept = []
    for i, (b, bb, ba) in enumerate(merged):
        nested = any(
            i != j and merged[j][2] > ba * 6 and _bbox_overlap_count(b, bb, merged[j][0], merged[j][1]) >= ba * 0.90
            for j in range(len(merged))
        )
        if not nested:
            kept.append((b, bb))
    return kept


def _split_touching_bubble(bubble, bbox, sub_cores, h=None, w=None):
    if len(sub_cores) == 1:
        return [(bubble, bbox)]
    if h is None or w is None:
        h, w = bubble.shape[:2]
    sl = _bbox_slices(bbox, 1, h, w)
    if sl is None:
        return [(bubble, bbox)] * len(sub_cores)
    wy0, wx0 = sl[0].start, sl[1].start
    bh, bw = bbox[1] - bbox[0], bbox[3] - bbox[2]
    bubble_sub = bubble if bubble.shape == (bh, bw) else bubble[bbox[0]:bbox[1], bbox[2]:bbox[3]]
    sub_b = _roi_to_window(bubble_sub, bbox, sl)
    dists = np.stack([
        cv2.distanceTransform(
            (~(_roi_to_window(c[0], c[1], sl) if isinstance(c, tuple) else c[sl])).astype(np.uint8),
            cv2.DIST_L2,
            3,
        )
        for c in sub_cores
    ], axis=0)
    nearest = np.argmin(dists, axis=0)
    parents = []
    for idx in range(len(sub_cores)):
        p_win = sub_b & (nearest == idx)
        pb = _mask_bbox(p_win)
        if pb is None:
            parents.append((np.zeros((0, 0), dtype=bool), None))
        else:
            py0, py1, px0, px1 = pb
            parents.append((
                np.ascontiguousarray(p_win[py0:py1, px0:px1]),
                (wy0 + py0, wy0 + py1, wx0 + px0, wx0 + px1),
            ))
    return parents


def _extract_bubble_rooms(bubbles, r, h=None, w=None):
    if not bubbles:
        return [], []
    rooms = []
    room_parents = []
    r_small = max(1, r // 2)
    for bubble, bbox in bubbles:
        if bbox is None:
            continue
        bh, bw = bbox[1] - bbox[0], bbox[3] - bbox[2]
        ch, cw = (bubble.shape[:2] if (h is None or w is None) else (h, w))
        bubble_sub = bubble if bubble.shape == (bh, bw) else bubble[bbox[0]:bbox[1], bbox[2]:bbox[3]]
        sl = _bbox_slices(bbox, r + 1, ch, cw)
        if sl is None:
            continue
        wy0, wx0 = sl[0].start, sl[1].start
        b_win = _roi_to_window(bubble_sub, bbox, sl)
        sub_cores = []
        for rad, min_area in ((r, r * r * 8), (r_small, max(24, r_small * r_small * 6))):
            core_s = ~grow(~b_win, rad)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(core_s.astype(np.uint8))
            sub_cores = []
            for j in range(1, len(stats)):
                if stats[j, 4] >= min_area:
                    x = int(stats[j, cv2.CC_STAT_LEFT])
                    y = int(stats[j, cv2.CC_STAT_TOP])
                    rw = int(stats[j, cv2.CC_STAT_WIDTH])
                    rh = int(stats[j, cv2.CC_STAT_HEIGHT])
                    c_sub = np.ascontiguousarray(labels[y:y + rh, x:x + rw] == j)
                    c_bbox = (wy0 + y, wy0 + y + rh, wx0 + x, wx0 + x + rw)
                    sub_cores.append((c_sub, c_bbox))
            if sub_cores:
                break
        if not sub_cores:
            continue
        parents = _split_touching_bubble(bubble_sub, bbox, sub_cores, ch, cw)
        rooms.extend(sub_cores)
        room_parents.extend(parents)
    return rooms, room_parents


def _is_plain_paper_room(core, parent_bbox, top_gray, base_gray):
    h, w = base_gray.shape[:2]
    sl = _bbox_slices(parent_bbox, 2, h, w)
    if sl is None:
        return False
    c_s = _roi_to_window(core[0], core[1], sl) if isinstance(core, tuple) else core[sl]
    tg_s, bg_s = top_gray[sl], base_gray[sl]
    vals = tg_s[c_s]
    if vals.size < 16 or float(np.mean(vals >= 210)) < 0.42:
        return False
    # Strip dark ink plus its 2px anti-aliased gray halo before checking paper uniformity,
    # so dense bold text/hearts in small white bubbles are never misclassified as screentone.
    ink_halo = grow(tg_s < 150, 2)
    paper = tg_s[c_s & (~ink_halo)]
    if paper.size < 16:
        paper = vals[vals >= 180]
    if paper.size < 16:
        return False
    med = float(np.median(paper))
    if med < 220.0 or float(np.mean(np.abs(paper.astype(np.float32) - med) <= 16.0)) < 0.88:
        return False
    # Reject bubbles containing thick solid shared dark art (e.g. hair/objects), ignoring thin stroke overlaps.
    diff_s = cv2.absdiff(bg_s, tg_s)
    shared_dark = c_s & (bg_s < 110) & (tg_s < 110) & (diff_s < 28)
    solid_art = cv2.erode(shared_dark.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return int(np.count_nonzero(solid_art)) < max(16, int(vals.size * 0.02))


def _expand_plain_room(core, parent, parent_bbox, base_gray, top_gray, r):
    h, w = base_gray.shape[:2]
    sl = _bbox_slices(parent_bbox, r + 6, h, w)
    if sl is None:
        return _as_roi(core)
    c_s = _roi_to_window(core[0], core[1], sl) if isinstance(core, tuple) else core[sl]
    ph, pw = parent_bbox[1] - parent_bbox[0], parent_bbox[3] - parent_bbox[2]
    p_s = _roi_to_window(parent, parent_bbox, sl) if parent.shape == (ph, pw) else parent[sl]
    bg_s, tg_s = base_gray[sl], top_gray[sl]
    close_r = r + 2
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
    closed_p = cv2.morphologyEx(p_s.astype(np.uint8), cv2.MORPH_CLOSE, close_k) > 0
    # Stop cleanly at dark borders (including anti-aliased gray rim < 185) so bubble outlines are never eaten.
    wall = cv2.morphologyEx((tg_s < 185).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    passable = closed_p & (~wall) & (tg_s >= 200)
    seed = c_s & passable
    if not seed.any():
        return _as_roi(core)
    n_lbl, lbl = cv2.connectedComponents(passable.astype(np.uint8), connectivity=4)
    hit = np.zeros(n_lbl, dtype=bool)
    hit[np.unique(lbl[seed])] = True
    hit[0] = False
    flood = _fill_holes(hit[lbl])
    expanded = flood | c_s
    # Absorb translated-only inner stroke tips (far from 1px shifted dark borders on base) touching expanded interior.
    bg_erode3 = cv2.erode(bg_s, np.ones((3, 3), np.uint8))
    cn_only = closed_p & (tg_s < 165) & (bg_erode3 > 175)
    if cn_only.any():
        n_c, c_lbl = cv2.connectedComponents(cn_only.astype(np.uint8), connectivity=8)
        c_hit = np.zeros(n_c, dtype=bool)
        c_hit[np.unique(c_lbl[cn_only & grow(expanded, 1)])] = True
        c_hit[0] = False
        expanded |= c_hit[c_lbl]
    # Also absorb leftover JP ink inside closed_p whose top pixel is clean white paper and connected to expanded.
    jp_inner = closed_p & (bg_s < 155) & (tg_s >= 200)
    if jp_inner.any():
        n_j, j_lbl = cv2.connectedComponents(jp_inner.astype(np.uint8), connectivity=8)
        j_hit = np.zeros(n_j, dtype=bool)
        j_hit[np.unique(j_lbl[jp_inner & grow(expanded, 1)])] = True
        j_hit[0] = False
        expanded |= j_hit[j_lbl]
    return expanded, (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)


def _trace_protruding_ink(protruding, base_gray, top_gray, r):
    h, w = base_gray.shape[:2]
    roi = _as_roi(protruding)
    if roi is None:
        return None
    p_sub, p_bbox = roi
    sl = _bbox_slices(p_bbox, r + 4, h, w)
    if sl is None:
        return None
    p_s = _roi_to_window(p_sub, p_bbox, sl)
    bg_s, tg_s = base_gray[sl], top_gray[sl]
    k3 = np.ones((3, 3), np.uint8)
    window = grow(p_s, r + 1)
    # Require 1px-offset-tolerant ink change so 1-2px shifted bubble borders are never traced.
    changed_ink = window & (
        ((bg_s < 150) & (cv2.erode(tg_s, k3) > 175)) | ((tg_s < 150) & (cv2.erode(bg_s, k3) > 175))
    )
    seed = grow(p_s, 2) & changed_ink
    if not seed.any():
        return None
    n_lbl, lbl = cv2.connectedComponents(changed_ink.astype(np.uint8), connectivity=8)
    hit = np.zeros(n_lbl, dtype=bool)
    hit[np.unique(lbl[seed])] = True
    hit[0] = False
    traced = grow(hit[lbl], 2) & window
    return traced, (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)


def _strong_ink_mask(base_gray, top_gray):
    diff = cv2.absdiff(base_gray, top_gray)
    kernel = np.ones((3, 3), np.uint8)
    ink = ((base_gray < 110) & (cv2.erode(top_gray, kernel) > 150)) | (
        (top_gray < 110) & (cv2.erode(base_gray, kernel) > 150)
    )
    return diff, ink & (diff > 95)


def _find_owner_room(region, reg_bbox, room_parents):
    if not room_parents or reg_bbox is None:
        return None, 0
    reg_sub = region if region.shape == (reg_bbox[1] - reg_bbox[0], reg_bbox[3] - reg_bbox[2]) else region[reg_bbox[0]:reg_bbox[1], reg_bbox[2]:reg_bbox[3]]
    best_idx, best_ov = None, 0
    for idx, (parent, p_bbox) in enumerate(room_parents):
        if p_bbox is None:
            continue
        p_sub = parent if parent.shape == (p_bbox[1] - p_bbox[0], p_bbox[3] - p_bbox[2]) else parent[p_bbox[0]:p_bbox[1], p_bbox[2]:p_bbox[3]]
        ov = _roi_overlap_count(reg_sub, reg_bbox, p_sub, p_bbox)
        if ov > best_ov:
            best_idx, best_ov = idx, ov
    return best_idx, best_ov


def _context_agrees_with_shift(bbox, dx, dy, base_gray, top_gray, ring=36):
    y0, y1, x0, x1 = bbox
    h, w = base_gray.shape[:2]
    by0, by1 = max(max(0, y0 - ring), -dy), min(min(h, y1 + ring), h - dy)
    bx0, bx1 = max(max(0, x0 - ring), -dx), min(min(w, x1 + ring), w - dx)
    if by1 <= by0 or bx1 <= bx0:
        return True
    ctx = np.ones((by1 - by0, bx1 - bx0), dtype=bool)
    ey0, ey1 = max(by0, y0 - 4) - by0, min(by1, y1 + 4) - by0
    ex0, ex1 = max(bx0, x0 - 4) - bx0, min(bx1, x1 + 4) - bx0
    if ey0 < ey1 and ex0 < ex1:
        ctx[ey0:ey1, ex0:ex1] = False
    b_ctx = base_gray[by0:by1, bx0:bx1]
    grad = cv2.morphologyEx(b_ctx, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 20
    tex = ctx & grad
    if int(np.count_nonzero(tex)) < 32:
        return True
    t0 = top_gray[by0:by1, bx0:bx1]
    t1 = top_gray[by0 + dy:by1 + dy, bx0 + dx:bx1 + dx]
    d0 = np.abs(b_ctx.astype(np.int16) - t0.astype(np.int16))[tex]
    d1 = np.abs(b_ctx.astype(np.int16) - t1.astype(np.int16))[tex]
    return float(d1.mean()) <= float(d0.mean()) * 1.10 + 2.0


def _is_shifted_unchanged_art(mask_sub, bbox, base_gray, top_gray, strong_zero, pad=12):
    y0, y1, x0, x1 = bbox
    bh, bw = y1 - y0, x1 - x0
    h, w = base_gray.shape[:2]
    if bh < 8 or bw < 8 or bh * bw > int(h * w * 0.25):
        return False
    sy0, sy1 = max(0, y0 - pad), min(h, y1 + pad)
    sx0, sx1 = max(0, x0 - pad), min(w, x1 + pad)
    b_tpl = base_gray[y0:y1, x0:x1]
    t_win = top_gray[sy0:sy1, sx0:sx1]
    if t_win.shape[0] < bh or t_win.shape[1] < bw or float(b_tpl.std()) < 8.0:
        return False
    res = cv2.matchTemplate(t_win, b_tpl, cv2.TM_CCOEFF_NORMED)
    _, ncc, _, loc = cv2.minMaxLoc(res)
    dx = (sx0 + loc[0]) - x0
    dy = (sy0 + loc[1]) - y0
    if ncc < 0.80 or float(np.hypot(dx, dy)) < 2.0:
        return False
    t_zero = top_gray[y0:y1, x0:x1]
    t_best = t_win[loc[1]:loc[1] + bh, loc[0]:loc[0] + bw]
    mae0 = float(np.mean(np.abs(b_tpl.astype(np.int16) - t_zero.astype(np.int16))[mask_sub]))
    mae1 = float(np.mean(np.abs(b_tpl.astype(np.int16) - t_best.astype(np.int16))[mask_sub]))
    if mae0 <= 1.0 or mae1 >= mae0 * 0.72:
        return False
    _, st_best = _strong_ink_mask(b_tpl, t_best)
    if int(np.count_nonzero(st_best & mask_sub)) > strong_zero * 0.30:
        return False
    return _context_agrees_with_shift(bbox, dx, dy, base_gray, top_gray)


def _is_contrast_only_unchanged(bbox, base_gray, top_gray, pad=3):
    y0, y1, x0, x1 = bbox
    bh, bw = y1 - y0, x1 - x0
    h, w = base_gray.shape[:2]
    if bh < 8 or bw < 8 or bh * bw > int(h * w * 0.25):
        return False
    sy0, sy1 = max(0, y0 - pad), min(h, y1 + pad)
    sx0, sx1 = max(0, x0 - pad), min(w, x1 + pad)
    bp = base_gray[y0:y1, x0:x1]
    tw = top_gray[sy0:sy1, sx0:sx1]
    if tw.shape[0] < bh or tw.shape[1] < bw or float(bp.std()) < 12.0 or float(tw.std()) < 12.0:
        return False
    _, ncc, _, loc = cv2.minMaxLoc(cv2.matchTemplate(tw, bp, cv2.TM_CCOEFF_NORMED))
    if ncc < 0.78:
        return False
    tp = tw[loc[1]:loc[1] + bh, loc[0]:loc[0] + bw]
    bs = cv2.GaussianBlur(bp, (3, 3), 0.9)
    ts = cv2.GaussianBlur(tp, (3, 3), 0.9)
    ax, ay = cv2.Sobel(bs, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(bs, cv2.CV_32F, 0, 1, ksize=3)
    bx, by = cv2.Sobel(ts, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ts, cv2.CV_32F, 0, 1, ksize=3)
    dot = float(np.sum(ax * bx + ay * by, dtype=np.float64))
    na = float(np.sum(ax * ax + ay * ay, dtype=np.float64))
    nb = float(np.sum(bx * bx + by * by, dtype=np.float64))
    return (dot / (float(np.sqrt(na * nb)) + 1e-6)) >= 0.72


def _rescue_changed_prior_subclusters(sub_comp, comp_bbox, strong, base_gray, top_gray, r):
    y0, y1, x0, x1 = comp_bbox
    strong_sub = strong[y0:y1, x0:x1]
    cand = sub_comp & grow(strong_sub, r + 2)
    rescued = np.zeros_like(sub_comp)
    if not cand.any():
        return rescued
    h, w = strong.shape[:2]
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    for j in range(1, n_lbl):
        sub_area = int(stats[j, cv2.CC_STAT_AREA])
        if sub_area < 48:
            continue
        sx, sy, sw, sh = (
            int(stats[j, cv2.CC_STAT_LEFT]),
            int(stats[j, cv2.CC_STAT_TOP]),
            int(stats[j, cv2.CC_STAT_WIDTH]),
            int(stats[j, cv2.CC_STAT_HEIGHT]),
        )
        m = lbl[sy:sy + sh, sx:sx + sw] == j
        s_cnt = int(np.count_nonzero(strong_sub[sy:sy + sh, sx:sx + sw] & m))
        if s_cnt < max(16, sub_area * 0.08):
            continue
        gb = (y0 + sy, y0 + sy + sh, x0 + sx, x0 + sx + sw)
        if _is_contrast_only_unchanged(gb, base_gray, top_gray):
            continue
        sl = _bbox_slices(gb, r, h, w)
        sl_bbox = (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)
        near_m = grow(_roi_to_window(m, gb, sl), r)
        if _is_shifted_unchanged_art(near_m, sl_bbox, base_gray, top_gray, s_cnt):
            continue
        rescued[sy:sy + sh, sx:sx + sw] |= m
    return rescued


def _collect_changed_prior(prior, room_parents, active_bubble_union, strong, base_gray, top_gray, active_room_indices, r):
    h, w = strong.shape[:2]
    prior_bin = (prior >= 128) & (~active_bubble_union)
    recovered_out = np.zeros((h, w), dtype=bool)
    if not prior_bin.any():
        return np.zeros((h, w), dtype=bool), recovered_out
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(prior_bin.astype(np.uint8), connectivity=8)
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 24:
            continue
        x, y, rw, rh = (
            int(stats[i, cv2.CC_STAT_LEFT]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_WIDTH]),
            int(stats[i, cv2.CC_STAT_HEIGHT]),
        )
        sub_comp = labels[y:y + rh, x:x + rw] == i
        comp_bbox = (y, y + rh, x, x + rw)
        sl = _bbox_slices(comp_bbox, r, h, w)
        near_s = grow(_roi_to_window(sub_comp, comp_bbox, sl), r)
        strong_cnt = int(np.count_nonzero(strong[sl] & near_s))
        if strong_cnt < max(3, area * 0.012):
            if area >= 2000 and strong_cnt >= 48:
                rescued = _rescue_changed_prior_subclusters(sub_comp, comp_bbox, strong, base_gray, top_gray, r)
                recovered_out[y:y + rh, x:x + rw] |= rescued
            continue
        best_idx, best_ov = _find_owner_room(sub_comp, comp_bbox, room_parents)
        if best_idx is not None and best_ov >= 0.35 * area:
            active_room_indices.add(best_idx)
            continue
        sl_bbox = (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)
        if _is_shifted_unchanged_art(near_s, sl_bbox, base_gray, top_gray, strong_cnt):
            continue
        if _is_contrast_only_unchanged(comp_bbox, base_gray, top_gray):
            if area >= 2000 and strong_cnt >= 48:
                rescued = _rescue_changed_prior_subclusters(sub_comp, comp_bbox, strong, base_gray, top_gray, r)
                recovered_out[y:y + rh, x:x + rw] |= rescued
            continue
        recovered_out[y:y + rh, x:x + rw] |= sub_comp
    if not recovered_out.any():
        return np.zeros((h, w), dtype=bool), recovered_out
    grown = grow(recovered_out, r + 1)
    prior_pad = (grown & (~active_bubble_union)) | (grown & active_bubble_union & grow(strong, 2))
    return prior_pad, recovered_out


def _scan_oob_side(tw, ba, pad):
    cross_len, axis_len = tw.shape
    edge_w = min(3, axis_len)
    if edge_w == 0 or float(tw[:, :edge_w].mean()) < 0.96 or float(ba[:, :edge_w].mean()) < 0.05:
        return None
    all_w = tw.all(axis=1)
    depths = np.where(all_w, axis_len, np.argmin(tw, axis=1))
    finite = depths[~all_w]
    if finite.size < max(16, int(cross_len * 0.15)):
        return None
    rough = int(np.percentile(finite, 20))
    if rough < 4 or float(ba[:, :rough].mean()) < 0.08:
        return None
    probe_w = min(axis_len, max(rough + 8, int(rough * 1.25)))
    art_rows = ba[:, :probe_w].any(axis=1)
    max_d = min(axis_len, max(rough * 2 + 24, rough + 80))
    anchors = (~all_w) & art_rows & (depths >= max(2, rough // 2)) & (depths <= max_d)
    if int(anchors.sum()) < max(16, int(cross_len * 0.10)):
        return None
    ys = np.where(anchors)[0].astype(np.float64)
    ds = depths[anchors].astype(np.float64)
    keep = ds <= (np.percentile(ds, 65) + 4.0)
    ys_k, ds_k = (ys[keep], ds[keep]) if int(keep.sum()) >= 8 else (ys, ds)
    a, b = (0.0, float(np.median(ds_k)))
    if ys_k.max() - ys_k.min() > cross_len * 0.2:
        slope, intercept = np.polyfit(ys_k, ds_k, 1)
        if abs(slope) <= 0.10:
            a, b = float(slope), float(intercept)
    inl = np.abs(ds - (a * ys + b)) <= 3.0
    if int(inl.sum()) >= 8:
        if ys[inl].max() - ys[inl].min() > cross_len * 0.2:
            slope, intercept = np.polyfit(ys[inl], ds[inl], 1)
            if abs(slope) <= 0.10:
                a, b = float(slope), float(intercept)
        else:
            a, b = 0.0, float(np.median(ds[inl]))
    cut = np.ceil(a * np.arange(cross_len, dtype=np.float64) + b + pad).astype(np.int32)
    return np.clip(np.minimum(cut, depths + pad), 0, axis_len)


def _detect_oob_border(base_gray, top_gray, pad=1):
    h, w = top_gray.shape
    oob = np.zeros((h, w), dtype=bool)
    tw = top_gray >= 252
    ba = base_gray < 230
    xs = np.arange(w)[None, :]
    ys = np.arange(h)[:, None]
    left = _scan_oob_side(tw, ba, pad)
    if left is not None:
        oob |= xs < left[:, None]
    right = _scan_oob_side(tw[:, ::-1], ba[:, ::-1], pad)
    if right is not None:
        oob |= xs >= (w - right[:, None])
    top = _scan_oob_side(tw.T, ba.T, pad)
    if top is not None:
        oob |= ys < top[None, :]
    bottom = _scan_oob_side(tw[::-1, :].T, ba[::-1, :].T, pad)
    if bottom is not None:
        oob |= ys >= (h - bottom[None, :])
    return oob


def _prune_zero_strong_fragments(active_mask, plain_cover, strong):
    outside = active_mask & (~plain_cover)
    if not outside.any():
        return active_mask
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(outside.astype(np.uint8), connectivity=8)
    pruned = active_mask.copy()
    for i in range(1, n_lbl):
        x, y, rw, rh = (
            int(stats[i, cv2.CC_STAT_LEFT]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_WIDTH]),
            int(stats[i, cv2.CC_STAT_HEIGHT]),
        )
        sub = labels[y:y + rh, x:x + rw] == i
        if not np.any(strong[y:y + rh, x:x + rw] & sub):
            pruned[y:y + rh, x:x + rw][sub] = False
    return pruned


def _absorb_white_box_on_black(non_plain_cover, plain_cover, b3, t3, valid_top, box_r):
    h, w = b3.shape[:2]
    box_ring = grow(non_plain_cover, box_r) & (~plain_cover) & valid_top
    if not box_ring.any():
        return non_plain_cover
    box_cand = box_ring & (t3 > 215) & (b3 < 55)
    if not box_cand.any():
        return non_plain_cover
    seed = box_cand & grow(non_plain_cover, 2)
    if not seed.any():
        return non_plain_cover
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(box_cand.astype(np.uint8), connectivity=8)
    max_area = int(h * w * 0.025)
    hit = np.zeros(n_lbl, dtype=bool)
    for cid in np.unique(lbl[seed]):
        if cid > 0 and int(stats[cid, cv2.CC_STAT_AREA]) <= max_area:
            hit[cid] = True
    if not hit.any():
        return non_plain_cover
    return non_plain_cover | (grow(hit[lbl], 2) & box_ring)


def _absorb_ring_cc(cover, ring, cand, diff, min_diff):
    if not cand.any():
        return cover
    n_lbl, lbl = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    hit = np.zeros(n_lbl, dtype=bool)
    hit[np.unique(lbl[cand & grow(cover, 1)])] = True
    hit[0] = False
    return cover | (grow(hit[lbl], 1) & ring & (diff > min_diff))


def _absorb_white_halo_rim(non_plain_cover, plain_cover, base_gray, top_gray, valid_top, diff, halo_r=3, box_r=24):
    if not non_plain_cover.any():
        return non_plain_cover
    b3 = cv2.blur(base_gray, (3, 3)).astype(np.int16)
    t3 = cv2.blur(top_gray, (3, 3)).astype(np.int16)
    ring = grow(non_plain_cover, halo_r) & (~non_plain_cover) & (~plain_cover) & valid_top
    if ring.any():
        white_cand = ring & (((b3 > 185) & ((b3 - t3) > 40)) | ((t3 > 185) & ((t3 - b3) > 40)))
        dark_cand = ring & (((t3 < 105) & ((b3 - t3) > 45)) | ((b3 < 105) & ((t3 - b3) > 45)))
        non_plain_cover = _absorb_ring_cc(non_plain_cover, ring, white_cand, diff, 25)
        non_plain_cover = _absorb_ring_cc(non_plain_cover, ring, dark_cand, diff, 35)
    return _absorb_white_box_on_black(non_plain_cover, plain_cover, b3, t3, valid_top, box_r)


def _is_dual_white_interior(reg, bg_w, tg_w):
    inner_rim = reg & grow(~reg, 2)
    if inner_rim.any() and float(((bg_w >= 180) & (tg_w >= 180))[inner_rim].mean()) < 0.65:
        return False
    ink_halo = grow((tg_w < 150) | (bg_w < 150), 2)
    clean = reg & (~ink_halo)
    for arr in (tg_w, bg_w):
        vals = arr[reg]
        if vals.size < 20 or float(np.mean(vals >= 200)) < 0.42:
            return False
        paper = arr[clean]
        if paper.size < 20:
            paper = vals[vals >= 180]
        if paper.size < 20:
            return False
        med = float(np.median(paper))
        if med < 224.0 or float(np.mean(np.abs(paper.astype(np.float32) - med) <= 16.0)) < 0.85:
            return False
    return True


def _is_dual_black_interior(reg, bg_w, tg_w):
    inner_rim = reg & grow(~reg, 2)
    if inner_rim.any() and float(((bg_w <= 65) & (tg_w <= 65))[inner_rim].mean()) < 0.70:
        return False
    ink_halo = grow((tg_w > 150) | (bg_w > 150), 2)
    clean = reg & (~ink_halo)
    for arr in (bg_w, tg_w):
        vals = arr[reg]
        if vals.size < 20 or float(np.mean(vals <= 70)) < 0.40:
            return False
        bg_px = arr[clean]
        if bg_px.size < 20:
            bg_px = vals[vals <= 75]
        if bg_px.size < 20:
            return False
        med = float(np.median(bg_px))
        if med > 35.0 or float(np.mean(np.abs(bg_px.astype(np.float32) - med) <= 25.0)) < 0.85:
            return False
    return True


def _unowned_glyphs(raw, translated, room_parents):
    glyphs = [g for grp in (raw, translated) for kind in (TEXT, EFFECT) for g in grp[kind]]
    out = []
    for glyph in glyphs:
        g_roi = _as_roi(glyph)
        if g_roi is None:
            continue
        g_sub, g_bbox = g_roi
        g_area = int(np.count_nonzero(g_sub))
        if g_area < 32:
            continue
        owner_idx, ov = _find_owner_room(g_sub, g_bbox, room_parents)
        if owner_idx is None or ov < 0.40 * g_area:
            out.append((g_sub, g_bbox, g_area))
    return out


def _pack_room_with_parent(reg, sl, h, w):
    rb = _mask_bbox(reg)
    reg_sub = np.ascontiguousarray(reg[rb[0]:rb[1], rb[2]:rb[3]])
    reg_bbox = (sl[0].start + rb[0], sl[0].start + rb[1], sl[1].start + rb[2], sl[1].start + rb[3])
    p_sl = _bbox_slices(reg_bbox, 2, h, w)
    p_win = grow(_roi_to_window(reg_sub, reg_bbox, p_sl), 2)
    pb = _mask_bbox(p_win)
    p_sub = np.ascontiguousarray(p_win[pb[0]:pb[1], pb[2]:pb[3]])
    p_bbox = (p_sl[0].start + pb[0], p_sl[0].start + pb[1], p_sl[1].start + pb[2], p_sl[1].start + pb[3])
    return (reg_sub, reg_bbox), (p_sub, p_bbox)


def _find_enclosed_room_for_glyph(
    g_sub, g_bbox, wall, passable, base_gray, top_gray, valid_top, min_fill,
    interior_fn, open_r=0, cand_union=None,
):
    h, w = base_gray.shape[:2]
    g_area = int(np.count_nonzero(g_sub))
    bh, bw = g_bbox[1] - g_bbox[0], g_bbox[3] - g_bbox[2]
    pad = min(max(48, int(min(h, w) * 0.28)), max(80, max(bh, bw) * 4))
    sl = _bbox_slices(g_bbox, pad, h, w)
    pass_win = passable[sl]
    flood_win = pass_win
    if open_r > 0:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_r + 1, 2 * open_r + 1))
        flood_win = cv2.morphologyEx(pass_win.astype(np.uint8), cv2.MORPH_OPEN, k_open) > 0
    seed = grow(_roi_to_window(g_sub, g_bbox, sl), 3) & flood_win
    if int(np.count_nonzero(seed)) < 24:
        return None
    n_lbl, lbl = cv2.connectedComponents(flood_win.astype(np.uint8), connectivity=4)
    hit = np.zeros(n_lbl, dtype=bool)
    hit[np.unique(lbl[seed])] = True
    hit[0] = False
    reg = hit[lbl]
    if reg[0, :].any() or reg[-1, :].any() or reg[:, 0].any() or reg[:, -1].any():
        return None
    if open_r > 0:
        reg = grow(reg, open_r) & pass_win
        if reg[0, :].any() or reg[-1, :].any() or reg[:, 0].any() or reg[:, -1].any():
            return None
    reg = _fill_holes_sub(reg)
    r_area = int(np.count_nonzero(reg))
    occ_area = int(np.count_nonzero(cand_union[sl] & reg)) if cand_union is not None else 0
    eff_g_area = max(g_area, occ_area)
    max_area = min(int(h * w * 0.035), max(4000, eff_g_area * 10))
    if not (120 <= r_area <= max_area) or (eff_g_area / float(r_area)) < min_fill:
        return None
    outer_rim = grow(reg, 2) & (~reg)
    if not outer_rim.any() or float(wall[sl][outer_rim].mean()) < 0.78:
        return None
    bg_w, tg_w = base_gray[sl], top_gray[sl]
    if not interior_fn(reg, bg_w, tg_w):
        return None
    _, strong_w = _strong_ink_mask(bg_w, tg_w)
    if int(np.count_nonzero(strong_w & reg & valid_top[sl])) < max(10, int(r_area * 0.005)):
        return None
    return _pack_room_with_parent(reg, sl, h, w)


def _unowned_prior_glyphs(prior, room_parents):
    if prior is None:
        return []
    pmask = (prior >= 128).astype(np.uint8)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(pmask, connectivity=8)
    out = []
    for idx in range(1, n_lbl):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 48:
            continue
        x, y = int(stats[idx, cv2.CC_STAT_LEFT]), int(stats[idx, cv2.CC_STAT_TOP])
        bw, bh = int(stats[idx, cv2.CC_STAT_WIDTH]), int(stats[idx, cv2.CC_STAT_HEIGHT])
        g_sub = np.ascontiguousarray(lbl[y:y + bh, x:x + bw] == idx)
        g_bbox = (y, y + bh, x, x + bw)
        owner_idx, ov = _find_owner_room(g_sub, g_bbox, room_parents)
        if owner_idx is None or ov < 0.40 * area:
            out.append((g_sub, g_bbox, area))
    return out


def _all_text_union(raw, translated, prior, h, w):
    union = (prior >= 128).copy() if prior is not None else np.zeros((h, w), dtype=bool)
    glyphs = [g for grp in (raw, translated) for kind in (TEXT, EFFECT) for g in grp[kind]]
    for glyph in glyphs:
        g_roi = _as_roi(glyph)
        if g_roi is None:
            continue
        g_sub, (y0, y1, x0, x1) = g_roi
        union[y0:y1, x0:x1] |= g_sub
    return union


def _scan_enclosed_rooms(
    cands, room_parents, wall, passable, base_gray, top_gray, valid_top, min_fill, interior_fn, open_r=0,
    text_union=None,
):
    h, w = base_gray.shape[:2]
    if text_union is None:
        cand_union = np.zeros((h, w), dtype=bool)
        for g_sub, (y0, y1, x0, x1), _ in cands:
            cand_union[y0:y1, x0:x1] |= g_sub
    else:
        cand_union = text_union
    all_parents = list(room_parents)
    found_rooms, found_parents = [], []
    for g_sub, g_bbox, g_area in cands:
        owner_idx, ov = _find_owner_room(g_sub, g_bbox, all_parents)
        if owner_idx is not None and ov >= 0.40 * g_area:
            continue
        res = _find_enclosed_room_for_glyph(
            g_sub, g_bbox, wall, passable, base_gray, top_gray, valid_top,
            min_fill, interior_fn, open_r=open_r, cand_union=cand_union,
        )
        if res is not None:
            found_rooms.append(res[0])
            found_parents.append(res[1])
            all_parents.append(res[1])
    return found_rooms, found_parents


def _discover_enclosed_white_rooms(raw, translated, room_parents, base_gray, top_gray, valid_top, prior=None):
    cands = _unowned_glyphs(raw, translated, room_parents) + _unowned_prior_glyphs(prior, room_parents)
    if not cands:
        return [], []
    h, w = base_gray.shape[:2]
    text_union = _all_text_union(raw, translated, prior, h, w)
    k3 = np.ones((3, 3), np.uint8)
    shared_wall = (cv2.erode(base_gray, k3) < 175) & (cv2.erode(top_gray, k3) < 175)
    passable = (~shared_wall) & ((base_gray >= 215) | (top_gray >= 215)) & valid_top
    return _scan_enclosed_rooms(
        cands, room_parents, shared_wall, passable,
        base_gray, top_gray, valid_top, 0.08, _is_dual_white_interior, text_union=text_union,
    )


def _discover_enclosed_black_rooms(raw, translated, room_parents, base_gray, top_gray, valid_top):
    cands = _unowned_glyphs(raw, translated, room_parents)
    if not cands:
        return [], []
    k3 = np.ones((3, 3), np.uint8)
    solid_black = (cv2.dilate(base_gray, k3) <= 45) | (cv2.dilate(top_gray, k3) <= 45)
    non_black_wall = ~solid_black
    passable = solid_black & valid_top
    return _scan_enclosed_rooms(
        cands, room_parents, non_black_wall, passable,
        base_gray, top_gray, valid_top, 0.10, _is_dual_black_interior, open_r=3,
    )


def _extend_oob_plain_bubbles(plain_cover, rooms, room_parents, base_gray, valid_top, r, black_room_indices=None):
    h, w = base_gray.shape[:2]
    oob = ~valid_top
    oob_ext = np.zeros((h, w), dtype=bool)
    skip = black_room_indices or ()
    for idx, (_core, (parent, p_bbox)) in enumerate(zip(rooms, room_parents)):
        if idx in skip or p_bbox is None:
            continue
        y0, y1, x0, x1 = p_bbox
        p_sub = parent if parent.shape == (y1 - y0, x1 - x0) else parent[y0:y1, x0:x1]
        if not (np.any(plain_cover[y0:y1, x0:x1] & p_sub) and np.any(oob[y0:y1, x0:x1] & p_sub)):
            continue
        sl = _bbox_slices(p_bbox, r + 4, h, w)
        p_s, pc_s, oob_s, bg_s = _roi_to_window(p_sub, p_bbox, sl), plain_cover[sl], oob[sl], base_gray[sl]
        dark = bg_s < 185
        wall_seed = dark & grow(~p_s, 2)
        bubble_wall = np.zeros_like(dark)
        if wall_seed.any():
            n_w, w_lbl = cv2.connectedComponents(dark.astype(np.uint8), connectivity=8)
            w_hit = np.zeros(n_w, dtype=bool)
            w_hit[np.unique(w_lbl[wall_seed])] = True
            w_hit[0] = False
            bubble_wall = w_hit[w_lbl]
        passable = p_s & (~bubble_wall) & (pc_s | oob_s)
        seed = passable & pc_s
        if not seed.any():
            continue
        n_f, f_lbl = cv2.connectedComponents(passable.astype(np.uint8), connectivity=4)
        f_hit = np.zeros(n_f, dtype=bool)
        f_hit[np.unique(f_lbl[seed])] = True
        f_hit[0] = False
        added = f_hit[f_lbl] & oob_s & (~grow(bubble_wall, 1))
        if int(np.count_nonzero(added & (bg_s < 165))) >= 8:
            oob_ext[sl] |= added
    return oob_ext


def _apply_active_rooms(
    active_room_indices, rooms, room_parents, black_room_indices,
    base_gray, top_gray, diff, prior, strong, r,
    plain_cover, non_plain_cover, text, active_plain_cores,
):
    h, w = base_gray.shape[:2]
    for idx in active_room_indices:
        core = rooms[idx]
        parent, p_bbox = room_parents[idx]
        if idx in black_room_indices:
            if isinstance(core, tuple):
                _write_roi_or(plain_cover, core[0], core[1])
                _write_roi_or(text, core[0], core[1])
                _write_roi_or(active_plain_cores, core[0], core[1])
            else:
                plain_cover |= core
                text |= core
                active_plain_cores |= core
            continue
        if _is_plain_paper_room(core, p_bbox, top_gray, base_gray):
            exp_roi = _expand_plain_room(core, parent, p_bbox, base_gray, top_gray, r)
            if exp_roi is not None:
                _write_roi_or(plain_cover, exp_roi[0], exp_roi[1])
                _write_roi_or(text, exp_roi[0], exp_roi[1])
            if isinstance(core, tuple):
                _write_roi_or(active_plain_cores, core[0], core[1])
            else:
                active_plain_cores |= core
            continue
        sl = _bbox_slices(p_bbox, r, h, w)
        core_s = _roi_to_window(core[0], core[1], sl) if isinstance(core, tuple) else core[sl]
        parent_s = _roi_to_window(parent, p_bbox, sl) if parent.shape == (p_bbox[1] - p_bbox[0], p_bbox[3] - p_bbox[2]) else parent[sl]
        rc_s = core_s & ((diff[sl] > 18) | ((base_gray[sl] < 225) & (top_gray[sl] > 200)) | ((top_gray[sl] < 225) & (base_gray[sl] > 200)))
        rim_s = grow(parent_s, r) & (~core_s) & (prior[sl] >= 128) & ((diff[sl] > 35) | strong[sl])
        rim_grow = grow(rim_s, r) if rim_s.any() else rim_s
        non_plain_cover[sl] |= (grow(rc_s, max(2, r // 2 + 1)) & core_s) | rim_grow
        text[sl] |= core_s | rim_grow


def _add_inside_glyph_cover(
    owner_idx, glyph_s, outline_s, sl, rooms, room_parents, base_gray, top_gray, r, non_plain_cover
):
    parent_sub, parent_bbox = room_parents[owner_idx]
    core_item = rooms[owner_idx]
    # Clip glyph patch to safe interior core plus glyph itself so borders are not eaten before plain expansion.
    core_s = _roi_to_window(core_item[0], core_item[1], sl) if isinstance(core_item, tuple) else core_item[sl]
    non_plain_cover[sl] |= grow(glyph_s | outline_s, r + 1) & (core_s | glyph_s)
    parent_s = _roi_to_window(parent_sub, parent_bbox, sl) if parent_sub.shape == (parent_bbox[1] - parent_bbox[0], parent_bbox[3] - parent_bbox[2]) else parent_sub[sl]
    prot_s = glyph_s & (~parent_s)
    pb = _mask_bbox(prot_s) if prot_s.any() else None
    if pb is None:
        return
    wy0, wx0 = sl[0].start, sl[1].start
    traced_roi = _trace_protruding_ink(
        (prot_s[pb[0]:pb[1], pb[2]:pb[3]], (wy0 + pb[0], wy0 + pb[1], wx0 + pb[2], wx0 + pb[3])),
        base_gray, top_gray, r,
    )
    if traced_roi is not None:
        _write_roi_or(non_plain_cover, traced_roi[0], traced_roi[1])


def _collect_changed_glyph_cover(
    raw, translated, rooms, room_parents, black_rooms,
    base_gray, top_gray, strong, edge_hi, r,
    text, non_plain_cover, active_glyphs, active_room_indices,
):
    h, w = base_gray.shape[:2]
    glyph_items = [(kind, g) for grp in (raw, translated) for kind in (TEXT, EFFECT) for g in grp[kind]]
    for kind, glyph in glyph_items:
        g_roi = _as_roi(glyph)
        if g_roi is None:
            continue
        g_sub, g_bbox = g_roi
        n = int(np.count_nonzero(g_sub))
        owner_idx, ov = _find_owner_room(g_sub, g_bbox, room_parents)
        inside = owner_idx is not None and ov >= 0.40 * n
        sl = _bbox_slices(g_bbox, r + 2, h, w)
        glyph_s = _roi_to_window(g_sub, g_bbox, sl)
        nearby_s = grow(glyph_s, r)
        strong_cnt = int(np.count_nonzero(strong[sl] & nearby_s))
        if strong_cnt < max(3, n * (0.012 if inside or kind == TEXT else 0.06)):
            continue
        if not inside:
            core_strong = int(np.count_nonzero(strong[sl] & grow(glyph_s, 1)))
            sl_bbox = (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)
            if core_strong < max(3, n * (0.008 if kind == TEXT else 0.03)):
                continue
            if _is_shifted_unchanged_art(nearby_s, sl_bbox, base_gray, top_gray, strong_cnt):
                continue
            if _is_contrast_only_unchanged(g_bbox, base_gray, top_gray):
                continue
        _write_roi_or(active_glyphs, g_sub, g_bbox)
        if inside and owner_idx in black_rooms:
            active_room_indices.add(owner_idx)
            continue
        text[sl] |= nearby_s
        outline_s = edge_hi[sl] & nearby_s
        if not inside:
            non_plain_cover[sl] |= grow(glyph_s | outline_s, r + 1)
            continue
        active_room_indices.add(owner_idx)
        _add_inside_glyph_cover(owner_idx, glyph_s, outline_s, sl, rooms, room_parents, base_gray, top_gray, r, non_plain_cover)


def _collect_changed_regions(raw, translated, rooms, room_parents, prior, base_gray, top_gray, r, valid_top, black_room_indices=None):
    h, w = base_gray.shape[:2]
    black_rooms = black_room_indices or ()
    diff, strong = _strong_ink_mask(base_gray, top_gray)
    strong &= valid_top
    edge = cv2.morphologyEx(base_gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edge_hi = (edge > 55) & (diff > 35) & valid_top
    text, non_plain_cover = np.zeros((h, w), bool), np.zeros((h, w), bool)
    active_plain_cores, active_glyphs = np.zeros((h, w), bool), np.zeros((h, w), bool)
    active_room_indices = set()
    _collect_changed_glyph_cover(
        raw, translated, rooms, room_parents, black_rooms,
        base_gray, top_gray, strong, edge_hi, r,
        text, non_plain_cover, active_glyphs, active_room_indices,
    )
    active_bubble_union = np.zeros((h, w), dtype=bool)
    for idx in active_room_indices:
        p_sub, p_bbox = room_parents[idx]
        if p_bbox is not None and p_sub.shape == (p_bbox[1] - p_bbox[0], p_bbox[3] - p_bbox[2]):
            _write_roi_or(active_bubble_union, p_sub, p_bbox)
        else:
            active_bubble_union |= p_sub
    prior_pad, recovered_out = _collect_changed_prior(
        prior, room_parents, active_bubble_union, strong, base_gray, top_gray, active_room_indices, r
    )
    if recovered_out.any():
        active_glyphs |= recovered_out
    if prior_pad.any():
        non_plain_cover |= prior_pad
        text |= prior_pad
    plain_cover = np.zeros((h, w), dtype=bool)
    _apply_active_rooms(
        active_room_indices, rooms, room_parents, black_rooms,
        base_gray, top_gray, diff, prior, strong, r,
        plain_cover, non_plain_cover, text, active_plain_cores,
    )
    if non_plain_cover.any():
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        non_plain_cover = cv2.morphologyEx(non_plain_cover.astype(np.uint8), cv2.MORPH_CLOSE, close_k) > 0
        non_plain_cover = _absorb_white_halo_rim(
            non_plain_cover, plain_cover, base_gray, top_gray, valid_top, diff, halo_r=max(5, r + 5), box_r=max(24, r * 7),
        )
    plain_cover &= valid_top
    non_plain_cover &= valid_top
    text = (text | non_plain_cover) & valid_top
    glyph_shield = cv2.erode(active_glyphs.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 if active_glyphs.any() else np.zeros((h, w), dtype=bool)
    return plain_cover | non_plain_cover, plain_cover, text, active_plain_cores, strong, glyph_shield


def _protect_external_lineart(cover, active_plain_cores, base_gray, top_gray, glyph_shield=None):
    # Protect shared outlines. Do not make the actual changed strokes translucent.
    diff = cv2.absdiff(base_gray, top_gray)
    shared = (base_gray < 110) & (top_gray < 110) & (diff < 28)
    outside_shared = shared & ~cover
    if outside_shared.any():
        n_lbl, s_labels = cv2.connectedComponents(shared.astype(np.uint8), connectivity=8)
        keep_lbl = np.unique(s_labels[outside_shared])
        keep_mask = np.zeros(n_lbl, bool)
        keep_mask[keep_lbl] = True
        keep_mask[0] = False
        unprotected = active_plain_cores if glyph_shield is None else (active_plain_cores | glyph_shield)
        return keep_mask[s_labels] & ~unprotected
    return np.zeros_like(shared)


_LAST_COMPOSE_STATS = {'spiky_rooms': 0, 'black_rooms': 0, 'oob_plain_px': 0}


def compose(base, top, raw, translated, prior, valid_bounds=None, mask_expand=MASK_STANDARD):
    h, w = base.shape[:2]
    base_r = max(2, min(9, round(min(h, w) / 430)))
    r = max(2, base_r - 2) if mask_expand == MASK_COMPACT else (min(12, base_r + 2) if mask_expand == MASK_WIDE else base_r)
    base_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    top_gray = cv2.cvtColor(top, cv2.COLOR_RGB2GRAY)
    valid_top = valid_bounds.copy() if valid_bounds is not None else ~_detect_oob_border(base_gray, top_gray)
    bubbles = _solidify_and_merge_bubbles_roi(raw[BUBBLE], translated[BUBBLE], h, w)
    rooms, room_parents = _extract_bubble_rooms(bubbles, r, h, w)
    spiky_rooms, spiky_parents = _discover_enclosed_white_rooms(
        raw, translated, room_parents, base_gray, top_gray, valid_top, prior=prior,
    )
    rooms.extend(spiky_rooms)
    room_parents.extend(spiky_parents)
    black_start = len(rooms)
    black_rooms, black_parents = _discover_enclosed_black_rooms(raw, translated, room_parents, base_gray, top_gray, valid_top)
    rooms.extend(black_rooms)
    room_parents.extend(black_parents)
    black_room_indices = set(range(black_start, len(rooms)))
    cover, plain_cover, text, active_plain_cores, strong, glyph_shield = _collect_changed_regions(
        raw, translated, rooms, room_parents, prior, base_gray, top_gray, r, valid_top, black_room_indices
    )
    oob_plain_px = 0
    if valid_bounds is not None and (~valid_top).any() and plain_cover.any():
        oob_ext = _extend_oob_plain_bubbles(plain_cover, rooms, room_parents, base_gray, valid_top, r, black_room_indices)
        oob_plain_px = int(np.count_nonzero(oob_ext))
        if oob_plain_px > 0:
            plain_cover |= oob_ext
            cover |= oob_ext
            text |= oob_ext
            active_plain_cores |= oob_ext
    _LAST_COMPOSE_STATS.update(spiky_rooms=len(spiky_rooms), black_rooms=len(black_rooms), oob_plain_px=oob_plain_px)
    protected_shared = _protect_external_lineart(cover, active_plain_cores, base_gray, top_gray, glyph_shield=glyph_shield)
    if cover.any():
        result = _prune_zero_strong_fragments(cover & ~protected_shared, plain_cover, strong).astype(np.uint8) * 255
    else:
        result = np.where(valid_top, prior, 0).astype(np.uint8)
        result[protected_shared] = 0
    return result, text.astype(np.uint8) * 255

def _resolve_model_path(root, env_key, filename):
    env_val = os.environ.get(env_key, '').strip()
    if env_val:
        return Path(env_val)
    models_dir = os.environ.get('MANGA_MODELS_DIR', '').strip()
    if models_dir:
        return Path(models_dir) / filename
    return root / 'models' / filename

_ROMA=None
_ROMA_DEVICE='cpu'

def _set_roma_device(target_device):
    dev = torch.device(target_device)
    for name, mod in list(sys.modules.items()):
        if (name == 'romav2' or name.startswith('romav2.')) and isinstance(getattr(mod, 'device', None), torch.device):
            mod.device = dev

def load_roma(root):
    global _ROMA, _ROMA_DEVICE
    if _ROMA is None:
        t0 = time.perf_counter()
        from unittest.mock import patch
        lib=root/'scripts/vision'
        sys.path.insert(0,str(lib/'roma/src'))
        from romav2 import RoMaV2
        _set_roma_device(_resolve_device())
        path=_resolve_model_path(root, 'MANGA_ROMA_WEIGHTS', 'roma.pt')
        verify_file_integrity(path, ROMA_WEIGHT_SIZE, ROMA_WEIGHT_SHA)
        hub_load=torch.hub.load
        def local_backbone(*args,**kw):
            return hub_load(str(lib/'dino'),'dinov3_vitl16',source='local',pretrained=False)
        with patch.object(torch.hub,'load',local_backbone),patch.object(torch.hub,'load_state_dict_from_url',
                lambda *a,**kw:torch.load(path,map_location='cpu',weights_only=True)):
            _ROMA=RoMaV2(RoMaV2.Cfg(setting="base")).eval()
        param = next(_ROMA.parameters(), None)
        _ROMA_DEVICE = param.device.type if param is not None else _resolve_device()
        free_mb, total_mb = _cuda_vram_mb()
        _log(
            'info',
            'roma_loaded',
            device=_ROMA_DEVICE,
            elapsed_ms=round((time.perf_counter() - t0) * 1000),
            vram_free_mb=free_mb,
            vram_total_mb=total_mb,
        )
    return _ROMA

def _build_atomic_text_regions(raw, h, w):
    # Bubbles and text blocks must move as indivisible units during per-panel
    # refinement so noisy RF-DETR panel masks never slice through glyphs.
    union = np.zeros((h, w), dtype=np.uint8)
    for kind in (BUBBLE, TEXT, EFFECT):
        for m in raw[kind]:
            roi = _as_roi(m)
            if roi is not None:
                sub, (y0, y1, x0, x1) = roi
                union[y0:y1, x0:x1][sub] = 1
    if not union.any():
        return []
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    union = cv2.dilate(union, k)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
    regions = []
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 32:
            continue
        x, y, rw, rh = (
            int(stats[i, cv2.CC_STAT_LEFT]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_WIDTH]),
            int(stats[i, cv2.CC_STAT_HEIGHT]),
        )
        regions.append((y, y + rh, x, x + rw, labels[y:y + rh, x:x + rw] == i, area))
    return regions


def _solidify_panel_mask(panel, atomic_regions, h=None, w=None):
    # Fill noisy internal holes in RF-DETR panel masks, then align boundaries to
    # indivisible bubble/text regions so glyphs are never torn in half.
    if isinstance(panel, tuple):
        sub, bbox = panel
        if h is None or w is None:
            raise ValueError('h and w are required for ROI panel mask')
        paste = np.zeros((h, w), dtype=bool)
        if bbox is None:
            return paste
        sl = _bbox_slices(bbox, 8, h, w)
        u8 = _roi_to_window(sub, bbox, sl).astype(np.uint8)
    else:
        h, w = panel.shape[:2]
        bbox = _mask_bbox(panel)
        paste = np.zeros((h, w), dtype=bool)
        if bbox is None:
            return paste
        sl = _bbox_slices(bbox, 8, h, w)
        u8 = panel[sl].astype(np.uint8)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, close_k)
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        solid = np.zeros_like(u8)
        cv2.drawContours(solid, contours, -1, 1, thickness=cv2.FILLED)
        paste[sl] = solid > 0
    for y0, y1, x0, x1, sub_mask, area in atomic_regions:
        sub_paste = paste[y0:y1, x0:x1]
        overlap = int(np.count_nonzero(sub_paste & sub_mask))
        if overlap == 0:
            continue
        if overlap >= area * 0.55:
            sub_paste[sub_mask] = True
        else:
            sub_paste[sub_mask] = False
    return paste


def _interp_flag(resample_filter):
    if resample_filter == RESAMPLE_CUBIC:
        return cv2.INTER_CUBIC
    return getattr(cv2, 'INTER_LANCZOS4', cv2.INTER_CUBIC)


def _parse_align_options(raw_bytes):
    wm, ns, rf, tm, sh, me, _r6, _r7 = struct.unpack('<BBBBBBBB', raw_bytes)
    return {
        'warp_mode': wm if wm in (0, 1, 2, 3) else 0,
        'nonrigid_strength': ns if ns in (0, 1, 2) else 1,
        'resample_filter': rf if rf in (0, 1) else 0,
        'tone_match': tm if tm in (0, 1, 2, 3) else 0,
        'sharpen_level': sh if sh in (0, 1, 2, 3) else 0,
        'mask_expand': me if me in (0, 1, 2) else 1,
    }


def _precompute_grad_half(gray):
    h, w = gray.shape[:2]
    max_side = max(h, w)
    if max_side > 1024:
        scale = 1024.0 / max_side
        small = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = gray
    sm = cv2.GaussianBlur(small, (3, 3), 0.9)
    return cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)


def _grad_cosine_score_half(ax, ay, cand_gray, mask_half):
    if int(np.count_nonzero(mask_half)) < 32:
        return 0.0
    sh, sw = ax.shape[:2]
    small = cand_gray if cand_gray.shape[:2] == (sh, sw) else cv2.resize(cand_gray, (sw, sh), interpolation=cv2.INTER_AREA)
    sm = cv2.GaussianBlur(small, (3, 3), 0.9)
    bx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
    by = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
    amx, amy = ax[mask_half], ay[mask_half]
    bmx, bmy = bx[mask_half], by[mask_half]
    dot = float(np.sum(amx * bmx + amy * bmy, dtype=np.float64))
    na = float(np.sum(amx * amx + amy * amy, dtype=np.float64))
    nb = float(np.sum(bmx * bmx + bmy * bmy, dtype=np.float64))
    return dot / (float(np.sqrt(na * nb)) + 1e-6)


def _resize_mask_to(mask, shape):
    sh, sw = shape[:2]
    if mask.shape[:2] == (sh, sw):
        return mask
    return cv2.resize(mask.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0


def _center_resize_with_bounds(top, w, h, interp, top_prior=None):
    th, tw = top.shape[:2]
    if (th, tw) == (h, w):
        ib = np.ones((h, w), dtype=bool)
        if top_prior is None:
            return top.copy(), ib
        return top.copy(), ib, top_prior.copy()
    scale = min(w / max(1, tw), h / max(1, th))
    nw = max(1, min(w, int(round(tw * scale))))
    nh = max(1, min(h, int(round(th * scale))))
    resized = cv2.resize(top, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else interp)
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    in_bounds = np.zeros((h, w), dtype=bool)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    in_bounds[y0:y0 + nh, x0:x0 + nw] = True
    if top_prior is None:
        return canvas, in_bounds
    p_canvas = np.zeros((h, w), dtype=np.uint8)
    p_canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(top_prior, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, in_bounds, p_canvas


def _sample_roma_correspondences(sel, warp, h, w, max_pts, th=None, tw=None):
    th = h if th is None else th
    tw = w if tw is None else tw
    ph, pw = sel.shape[:2]
    ys, xs = np.where(sel)
    if xs.size == 0:
        return None, None
    step = max(1, xs.size // max_pts)
    ys, xs = ys[::step], xs[::step]
    p_base = np.stack([(xs + 0.5) / pw * w - 0.5, (ys + 0.5) / ph * h - 0.5], axis=1).astype(np.float32)
    p_top = np.stack(
        [(warp[ys, xs, 0] + 1.0) * 0.5 * tw - 0.5, (warp[ys, xs, 1] + 1.0) * 0.5 * th - 0.5], axis=1
    ).astype(np.float32)
    return p_base, p_top


def _build_roma_valid_mask(raw, warp, confidence, h, w, th, tw):
    ph, pw = confidence.shape
    rtx = (warp[:, :, 0] + 1.0) * 0.5 * tw - 0.5
    rty = (warp[:, :, 1] + 1.0) * 0.5 * th - 0.5
    mx = 1.0 if tw >= 4 else 0.0
    my = 1.0 if th >= 4 else 0.0
    valid = (
        (confidence > 0.65)
        & np.isfinite(rtx)
        & np.isfinite(rty)
        & (rtx >= mx)
        & (rtx <= tw - 1.0 - mx)
        & (rty >= my)
        & (rty <= th - 1.0 - my)
    )
    glyph_union = np.zeros((h, w), dtype=np.uint8)
    has_glyph = False
    for glyph in raw[TEXT] + raw[EFFECT]:
        roi = _as_roi(glyph)
        if roi is not None:
            sub, (y0, y1, x0, x1) = roi
            glyph_union[y0:y1, x0:x1][sub] = 1
            has_glyph = True
    if has_glyph:
        valid &= ~(cv2.resize(glyph_union * 255, (pw, ph), interpolation=cv2.INTER_AREA) > 0)
    return valid, rtx, rty


def _is_valid_homography(H, w, h):
    if H is None or not np.isfinite(H).all():
        return False
    corners = np.float32([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]])
    mapped = cv2.perspectiveTransform(corners, H).reshape(4, 2)
    if not cv2.isContourConvex(mapped.astype(np.float32)):
        return False
    area_ratio = cv2.contourArea(mapped) / max(1.0, float(w * h))
    if not (0.85 <= area_ratio <= 1.15):
        return False
    max_shift = float(np.max(np.hypot(mapped[:, 0] - corners[:, 0, 0], mapped[:, 1] - corners[:, 0, 1])))
    return max_shift <= min(w, h) * 0.08


def _is_valid_homography_for_dims(H, tw, th, w, h):
    if H is None or not np.isfinite(H).all():
        return False
    corners = np.float32([[[0.0, 0.0]], [[tw, 0.0]], [[tw, th]], [[0.0, th]]])
    mapped = cv2.perspectiveTransform(corners, H).reshape(4, 2).astype(np.float32)
    if not np.isfinite(mapped).all() or not cv2.isContourConvex(mapped):
        return False
    mx, my = mapped[:, 0], mapped[:, 1]
    signed_area = 0.5 * float(np.sum(mx * np.roll(my, -1) - np.roll(mx, -1) * my))
    page_area = max(1.0, float(w * h))
    if signed_area <= 0.0 or not (0.45 <= signed_area / page_area <= 2.20):
        return False
    page_poly = np.float32([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])
    inter_area, _ = cv2.intersectConvexConvex(mapped, page_poly)
    return float(inter_area) >= 0.45 * page_area


def _refine_homography(H, inl_mask, p_top, p_base, tw, th, w, h, ransac_th):
    proj = cv2.perspectiveTransform(p_top.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.hypot(proj[:, 0] - p_base[:, 0], proj[:, 1] - p_base[:, 1])
    if inl_mask.all() and float(err.max()) <= 0.5:
        return H
    if float((err <= 2.0).mean()) >= 0.65 and int((err <= 2.0).sum()) >= 64:
        H2, inl2 = cv2.findHomography(p_top, p_base, cv2.RANSAC, 1.5)
        if H2 is not None and inl2 is not None and int(inl2.sum()) >= 64 and _is_valid_homography_for_dims(H2, tw, th, w, h):
            return H2
        return H
    trim = (err <= max(float(np.percentile(err, 85)), 2.0)) & (err <= max(ransac_th * 2.5, 6.0))
    if int(trim.sum()) < 16:
        return H
    H2, _ = cv2.findHomography(p_top[trim], p_base[trim], 0)
    return H2 if (H2 is not None and _is_valid_homography_for_dims(H2, tw, th, w, h)) else H


def _fit_global_homography(p_top, p_base, tw, th, w, h):
    if p_base is None or len(p_base) < 128:
        return None
    ransac_th = float(np.clip(min(w, h) * 0.010, 3.0, 20.0))
    H, inl = cv2.findHomography(p_top, p_base, cv2.RANSAC, ransac_th)
    if H is None or inl is None or int(inl.sum()) < 64:
        return None
    H = _refine_homography(H, inl.ravel() > 0, p_top, p_base, tw, th, w, h, ransac_th)
    return H.astype(np.float64) if _is_valid_homography_for_dims(H, tw, th, w, h) else None


def _warp_perspective_with_bounds(top, H, w, h, interp, top_prior=None):
    th, tw = top.shape[:2]
    warped = cv2.warpPerspective(top, H, (w, h), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    ones = np.full((th, tw), 255, dtype=np.uint8)
    in_bounds = cv2.warpPerspective(
        ones, H, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    ) > 0
    if top_prior is None:
        return warped, in_bounds
    warped_p = cv2.warpPerspective(
        top_prior, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    return warped, in_bounds, warped_p


def _norm_conv_2d(w_map, wx_map, wy_map, sigma):
    sw = cv2.GaussianBlur(w_map, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    sx = cv2.GaussianBlur(wx_map, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    sy = cv2.GaussianBlur(wy_map, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    return sw, sx / (sw + 1e-6), sy / (sw + 1e-6)


def _build_nonrigid_maps(H_inv, rx_s, ry_s, w, h):
    hi = H_inv.astype(np.float32)
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    if abs(float(hi[2, 0])) * w + abs(float(hi[2, 1])) * h < 1e-5:
        s = np.float32(1.0 / (hi[2, 2] if abs(float(hi[2, 2])) >= 1e-6 else 1e-6))
        map_x = cv2.resize(rx_s, (w, h), interpolation=cv2.INTER_LINEAR)
        map_x += (hi[0, 0] * s * xs)[None, :]
        map_x += (hi[0, 1] * s * ys + hi[0, 2] * s)[:, None]
        map_y = cv2.resize(ry_s, (w, h), interpolation=cv2.INTER_LINEAR)
        map_y += (hi[1, 0] * s * xs)[None, :]
        map_y += (hi[1, 1] * s * ys + hi[1, 2] * s)[:, None]
        return map_x, map_y
    den = (hi[2, 0] * xs)[None, :] + (hi[2, 1] * ys + hi[2, 2])[:, None]
    np.reciprocal(den, out=den)
    map_x = (hi[0, 0] * xs)[None, :] + (hi[0, 1] * ys + hi[0, 2])[:, None]
    map_x *= den
    map_x += cv2.resize(rx_s, (w, h), interpolation=cv2.INTER_LINEAR)
    map_y = (hi[1, 0] * xs)[None, :] + (hi[1, 1] * ys + hi[1, 2])[:, None]
    map_y *= den
    map_y += cv2.resize(ry_s, (w, h), interpolation=cv2.INTER_LINEAR)
    return map_x, map_y


def _fit_smooth_residual_field(rtx, rty, H_inv, valid, confidence, h, w, tw, th, warp_mode, nonrigid_strength):
    ph, pw = confidence.shape
    fine_sigma, max_strain, max_res_frac = _NONRIGID_PRESETS.get(nonrigid_strength, _NONRIGID_PRESETS[1])
    yy, xx = np.mgrid[:ph, :pw]
    bx = (xx + 0.5) / pw * w - 0.5
    by = (yy + 0.5) / ph * h - 0.5
    den = H_inv[2, 0] * bx + H_inv[2, 1] * by + H_inv[2, 2]
    den = np.where(np.abs(den) < 1e-6, 1e-6, den)
    rx = rtx - (H_inv[0, 0] * bx + H_inv[0, 1] * by + H_inv[0, 2]) / den
    ry = rty - (H_inv[1, 0] * bx + H_inv[1, 1] * by + H_inv[1, 2]) / den
    scale_tb = float(np.sqrt((w * h) / max(1.0, float(tw * th))))
    rmag_base = np.hypot(rx, ry) * scale_tb
    vals = rmag_base[valid]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    rob_cap = float(np.clip(med + max(4.5 * 1.4826 * mad, 6.0), 6.0, min(w, h) * max_res_frac))
    good = valid & (rmag_base <= rob_cap)
    if int(good.sum()) < 256:
        return None, None, 0.0
    p90_res = float(np.percentile(rmag_base[good], 90))
    if warp_mode == WARP_AUTO and p90_res <= 2.0:
        return None, None, p90_res
    cw = 48
    ch = max(48, int(round(48 * h / max(1, w))))
    wt = np.where(good, np.clip(confidence, 0.0, 1.0), 0.0).astype(np.float32)
    wt_c = cv2.resize(wt, (cw, ch), interpolation=cv2.INTER_AREA)
    wrx_c = cv2.resize((rx * wt).astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)
    wry_c = cv2.resize((ry * wt).astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)
    sw_f, rx_f, ry_f = _norm_conv_2d(wt_c, wrx_c, wry_c, fine_sigma)
    sw_c, rx_c, ry_c = _norm_conv_2d(wt_c, wrx_c, wry_c, 5.5)
    alpha = np.clip(sw_f / 0.15, 0.0, 1.0)
    damp = np.clip(sw_c / 0.05, 0.0, 1.0)
    rx_s = ((alpha * rx_f + (1.0 - alpha) * rx_c) * damp).astype(np.float32)
    ry_s = ((alpha * ry_f + (1.0 - alpha) * ry_c) * damp).astype(np.float32)
    step_x, step_y = max(1.0, w / float(cw)), max(1.0, h / float(ch))
    for _ in range(2):
        sx = float(np.max(np.abs(np.diff(rx_s, axis=1)))) / step_x * scale_tb
        sy = float(np.max(np.abs(np.diff(ry_s, axis=0)))) / step_y * scale_tb
        if max(sx, sy) <= max_strain:
            break
        rx_s = cv2.GaussianBlur(rx_s, (0, 0), 2.0, borderType=cv2.BORDER_REPLICATE)
        ry_s = cv2.GaussianBlur(ry_s, (0, 0), 2.0, borderType=cv2.BORDER_REPLICATE)
    return rx_s, ry_s, p90_res


def _try_smooth_residual_warp(
    top, H, rtx, rty, valid, confidence, ax, ay, valid_half, w, h, warp_mode, nonrigid_strength, interp, top_prior=None
):
    th, tw = top.shape[:2]
    H_inv = np.linalg.inv(H)
    rx_s, ry_s, p90_res = _fit_smooth_residual_field(
        rtx, rty, H_inv, valid, confidence, h, w, tw, th, warp_mode, nonrigid_strength
    )
    if rx_s is None:
        return (None, None, p90_res, 0.0, None) if top_prior is not None else (None, None, p90_res, 0.0)
    map_x, map_y = _build_nonrigid_maps(H_inv, rx_s, ry_s, w, h)
    cand_s = cv2.remap(top, map_x, map_y, interpolation=interp, borderMode=cv2.BORDER_REPLICATE)
    ib_s = (map_x >= 0.0) & (map_x <= tw - 1.0) & (map_y >= 0.0) & (map_y <= th - 1.0)
    mask_s = valid_half & _resize_mask_to(ib_s, ax.shape)
    score_s = _grad_cosine_score_half(ax, ay, cv2.cvtColor(cand_s, cv2.COLOR_RGB2GRAY), mask_s)
    if top_prior is None:
        return cand_s, ib_s, p90_res, score_s
    cand_p = cv2.remap(
        top_prior, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    return cand_s, ib_s, p90_res, score_s, cand_p


def _fit_panel_affine_native(sel, paste_mask, warp, h, w, th, tw, scale_tb):
    p_base, p_top = _sample_roma_correspondences(sel, warp, h, w, 4000, th=th, tw=tw)
    p_bbox = _mask_bbox(paste_mask)
    if p_base is None or len(p_base) < 128 or p_bbox is None:
        return None
    pw_box = max(1, p_bbox[3] - p_bbox[2])
    ph_box = max(1, p_bbox[1] - p_bbox[0])
    span_x = float(p_base[:, 0].max() - p_base[:, 0].min())
    span_y = float(p_base[:, 1].max() - p_base[:, 1].min())
    if span_x < 0.25 * pw_box or span_y < 0.25 * ph_box:
        return None
    M, inl = cv2.estimateAffine2D(p_top, p_base, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None or inl is None or int(inl.sum()) < 64:
        return None
    sv = np.linalg.svd(M[:, :2], compute_uv=False)
    if not (0.80 * scale_tb <= float(sv[1]) and float(sv[0]) <= 1.25 * scale_tb):
        return None
    return M.astype(np.float64)


def _apply_panel_affine_roi(
    a_gray, top, ones_top, M, p_bbox, paste_mask, valid_full, interp, result, in_bounds, cur_gray, top_prior, warped_prior
):
    py0, py1, px0, px1 = p_bbox
    pm_roi = paste_mask[py0:py1, px0:px1]
    M_roi = M.copy()
    M_roi[0, 2] -= px0
    M_roi[1, 2] -= py0
    roi_sz = (px1 - px0, py1 - py0)
    cand_roi = cv2.warpAffine(top, M_roi, roi_sz, flags=interp, borderMode=cv2.BORDER_REPLICATE)
    ib_roi = cv2.warpAffine(
        ones_top, M_roi, roi_sz, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    ) > 0
    keep_roi = pm_roi & valid_full[py0:py1, px0:px1] & ib_roi
    if int(np.count_nonzero(keep_roi)) < 32:
        return False
    ax_p, ay_p = _precompute_grad_half(a_gray[py0:py1, px0:px1])
    keep_half = _resize_mask_to(keep_roi, ax_p.shape)
    cand_gray_roi = cv2.cvtColor(cand_roi, cv2.COLOR_RGB2GRAY)
    cur_s = _grad_cosine_score_half(ax_p, ay_p, cur_gray[py0:py1, px0:px1], keep_half)
    cand_s = _grad_cosine_score_half(ax_p, ay_p, cand_gray_roi, keep_half)
    if cand_s <= cur_s + 0.015:
        return False
    result[py0:py1, px0:px1][pm_roi] = cand_roi[pm_roi]
    in_bounds[py0:py1, px0:px1][pm_roi] = ib_roi[pm_roi]
    cur_gray[py0:py1, px0:px1][pm_roi] = cand_gray_roi[pm_roi]
    if top_prior is not None and warped_prior is not None:
        p_roi = cv2.warpAffine(
            top_prior, M_roi, roi_sz, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        warped_prior[py0:py1, px0:px1][pm_roi] = p_roi[pm_roi]
    return True


def _refine_panels_from_native(
    a_gray, top, result, in_bounds, raw, warp, valid, valid_full, interp, top_prior=None, warped_prior=None
):
    h, w = a_gray.shape[:2]
    th, tw = top.shape[:2]
    ph, pw = valid.shape[:2]
    scale_tb = float(np.sqrt((w * h) / max(1.0, float(tw * th))))
    atomic_regions = _build_atomic_text_regions(raw, h, w)
    cur_gray = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)
    ones_top = np.full((th, tw), 255, dtype=np.uint8)
    hits = 0
    for panel in raw[PANEL]:
        paste_mask = _solidify_panel_mask(panel, atomic_regions, h, w)
        p_bbox = _mask_bbox(paste_mask)
        if p_bbox is None:
            continue
        sel = valid & (cv2.resize(paste_mask.astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST) > 0)
        if int(sel.sum()) < 128:
            continue
        M = _fit_panel_affine_native(sel, paste_mask, warp, h, w, th, tw, scale_tb)
        if M is None:
            continue
        if _apply_panel_affine_roi(
            a_gray, top, ones_top, M, p_bbox, paste_mask, valid_full, interp,
            result, in_bounds, cur_gray, top_prior, warped_prior,
        ):
            hits += 1
    return hits


def _try_global_homography_warp(
    top, valid, warp, ax, ay, valid_half, base_cand, grad_before, same_shape, w, h, interp, top_prior=None
):
    th, tw = top.shape[:2]
    p_base, p_top = _sample_roma_correspondences(valid, warp, h, w, 8000, th=th, tw=tw)
    H = _fit_global_homography(p_top, p_base, tw, th, w, h)
    if H is None:
        return (None, None, None, grad_before, None) if top_prior is not None else (None, None, None, grad_before)
    if top_prior is None:
        cand_H, ib_H = _warp_perspective_with_bounds(top, H, w, h, interp)
        cand_p = None
    else:
        cand_H, ib_H, cand_p = _warp_perspective_with_bounds(top, H, w, h, interp, top_prior=top_prior)
    h_mask = valid_half & _resize_mask_to(ib_H, ax.shape)
    score_H = _grad_cosine_score_half(ax, ay, cv2.cvtColor(cand_H, cv2.COLOR_RGB2GRAY), h_mask)
    if same_shape:
        ref_H = _grad_cosine_score_half(ax, ay, cv2.cvtColor(base_cand, cv2.COLOR_RGB2GRAY), h_mask)
        accepted = score_H > ref_H + 0.002
    else:
        accepted = score_H >= grad_before - 0.005
    out_c, out_ib, out_s = (cand_H if accepted else None), (ib_H if accepted else None), (score_H if accepted else grad_before)
    if top_prior is None:
        return H, out_c, out_ib, out_s
    return H, out_c, out_ib, out_s, (cand_p if accepted else None)


def _apply_roma_warp_with_bounds(
    base, top, raw, warp, confidence,
    warp_mode=WARP_AUTO, nonrigid_strength=1, resample_filter=RESAMPLE_LANCZOS4, top_prior=None,
):
    h, w = base.shape[:2]
    th, tw = top.shape[:2]
    interp = _interp_flag(resample_filter)
    valid, rtx, rty = _build_roma_valid_mask(raw, warp, confidence, h, w, th, tw)
    valid_full = cv2.resize(valid.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 0 if int(valid.sum()) >= 128 else None
    if valid_full is None or not valid_full.any():
        fb_m = {'mode': 'fallback_few_pts', 'p90_res': 0.0, 'grad_before': 0.0, 'grad_after': 0.0, 'panel_hits': 0}
        res = _center_resize_with_bounds(top, w, h, interp, top_prior=top_prior)
        return (res[0], res[1], fb_m, res[2]) if top_prior is not None else (res[0], res[1], fb_m)
    a_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    ax, ay = _precompute_grad_half(a_gray)
    valid_half = _resize_mask_to(valid_full, ax.shape)
    init = _center_resize_with_bounds(top, w, h, interp, top_prior=top_prior)
    result, in_bounds, warped_prior = init[0], init[1], (init[2] if top_prior is not None else None)
    same_shape = (th, tw) == (h, w)
    mode = 'identity' if same_shape else 'center_resize'
    grad_before = _grad_cosine_score_half(ax, ay, cv2.cvtColor(result, cv2.COLOR_RGB2GRAY), valid_half & _resize_mask_to(in_bounds, ax.shape))
    h_res = _try_global_homography_warp(top, valid, warp, ax, ay, valid_half, result, grad_before, same_shape, w, h, interp, top_prior=top_prior)
    H, cand_H, ib_H, best_score = h_res[:4]
    if cand_H is not None:
        result, in_bounds, mode = cand_H, ib_H, 'homography'
        warped_prior = h_res[4] if top_prior is not None else None
    p90_res = 0.0
    if H is not None and warp_mode not in (WARP_GLOBAL_H, WARP_PANEL_AFFINE):
        s_res = _try_smooth_residual_warp(
            top, H, rtx, rty, valid, confidence, ax, ay, valid_half, w, h, warp_mode, nonrigid_strength, interp, top_prior=top_prior
        )
        cand_s, ib_s, p90_res, score_s = s_res[:4]
        if cand_s is not None and ((score_s > best_score + 0.005) if warp_mode == WARP_AUTO else (score_s >= best_score - 0.005)):
            result, in_bounds, best_score, mode = cand_s, ib_s, score_s, 'smooth_nonrigid'
            warped_prior = s_res[4] if top_prior is not None else None
    panel_hits = 0
    if warp_mode != WARP_GLOBAL_H and raw[PANEL]:
        panel_hits = _refine_panels_from_native(
            a_gray, top, result, in_bounds, raw, warp, valid, valid_full, interp, top_prior=top_prior, warped_prior=warped_prior
        )
        if panel_hits > 0:
            mode = f'{mode}+panel'
            best_score = _grad_cosine_score_half(ax, ay, cv2.cvtColor(result, cv2.COLOR_RGB2GRAY), valid_half & _resize_mask_to(in_bounds, ax.shape))
    metrics = {'mode': mode, 'p90_res': round(p90_res, 3), 'grad_before': round(grad_before, 4), 'grad_after': round(best_score, 4), 'panel_hits': panel_hits}
    return (result, in_bounds, metrics, warped_prior) if top_prior is not None else (result, in_bounds, metrics)


def _apply_roma_warp(base, top, raw, warp, confidence):
    warped, _in_bounds, _metrics = _apply_roma_warp_with_bounds(base, top, raw, warp, confidence)
    return warped


_ORIG_APPLY_ROMA_WARP = _apply_roma_warp


def _build_tone_lut(b_lo, b_hi, t_lo, t_hi, strength, gamma):
    x = np.arange(256, dtype=np.float32)
    mapped = np.empty(256, dtype=np.float32)
    lo_mask = x <= t_lo
    hi_mask = x >= t_hi
    mid_mask = (~lo_mask) & (~hi_mask)
    mapped[lo_mask] = (x[lo_mask] * (b_lo / max(1e-6, t_lo))) if t_lo > 0.0 else 0.0
    norm = (x[mid_mask] - t_lo) / max(1e-6, t_hi - t_lo)
    mapped[mid_mask] = b_lo + (norm ** gamma) * (b_hi - b_lo)
    mapped[hi_mask] = (b_hi + (x[hi_mask] - t_hi) * ((255.0 - b_hi) / max(1e-6, 255.0 - t_hi))) if t_hi < 255.0 else 255.0
    out_x = x + strength * (mapped - x)
    return np.clip(np.rint(out_x), 0, 255).astype(np.uint8)


def _apply_top_tone_match(base, top, in_bounds, mode):
    if mode == TONE_OFF:
        return top, 'off'
    step = 4 if (base.shape[0] * base.shape[1]) >= 400_000 else 1
    ib_s = in_bounds[::step, ::step]
    if int(np.count_nonzero(ib_s)) < 200:
        return top, 'skip_small'
    b_sub = np.ascontiguousarray(base[::step, ::step])
    t_sub = np.ascontiguousarray(top[::step, ::step])
    bs, ts = b_sub[ib_s], t_sub[ib_s]
    sat_b = bs.max(axis=1) - bs.min(axis=1)
    sat_t = ts.max(axis=1) - ts.min(axis=1)
    if float(np.percentile(sat_b, 95)) >= 18.0 or float(np.percentile(sat_t, 95)) >= 18.0:
        return top, 'skip_color'
    bg = cv2.cvtColor(b_sub, cv2.COLOR_RGB2GRAY)[ib_s]
    tg = cv2.cvtColor(t_sub, cv2.COLOR_RGB2GRAY)[ib_s]
    bg_dark, tg_dark = bg[bg < 140], tg[tg < 160]
    if bg_dark.size < 200 or tg_dark.size < 200:
        return top, 'skip_few_dark'
    b_lo, t_lo = float(np.percentile(bg_dark, 15)), float(np.percentile(tg_dark, 15))
    b_hi, t_hi = float(np.percentile(bg, 95)), float(np.percentile(tg, 95))
    if t_hi - t_lo < 40.0 or b_hi - b_lo < 40.0:
        return top, 'skip_flat'
    if mode == TONE_AUTO:
        if (t_lo - b_lo) < 12.0 and (b_hi - t_hi) < 8.0:
            return top, 'auto_noop'
        strength, gamma, t_lo_eff, t_hi_eff, status = 0.85, 1.0, t_lo, t_hi, 'auto_applied'
    elif mode == TONE_GENTLE:
        strength, gamma, t_lo_eff, t_hi_eff, status = 0.70, 1.0, t_lo, t_hi, 'gentle_applied'
    else:
        t_lo_eff = min(t_lo + 10.0, 90.0)
        t_hi_eff = max(t_hi - 5.0, t_lo_eff + 80.0)
        strength, gamma, status = 1.0, 1.12, 'strong_applied'
    lut = _build_tone_lut(b_lo, b_hi, t_lo_eff, t_hi_eff, strength, gamma)
    lut_top = cv2.LUT(top, lut)
    c0, c1, c2 = cv2.split(top)
    sat = cv2.subtract(cv2.max(cv2.max(c0, c1), c2), cv2.min(cv2.min(c0, c1), c2))
    cmask = cv2.threshold(sat, 24, 255, cv2.THRESH_BINARY)[1]
    if cv2.countNonZero(cmask):
        cv2.copyTo(top, cmask, lut_top)
    return lut_top, status


def _apply_top_sharpen(top, level):
    preset = _SHARPEN_PRESETS.get(level)
    if preset is None:
        return top
    amount, sigma, thresh = preset
    src = cv2.bilateralFilter(top, d=5, sigmaColor=18, sigmaSpace=18) if level == SHARPEN_STRONG else top
    blur = cv2.GaussianBlur(src, (0, 0), sigma)
    c0, c1, c2 = cv2.split(cv2.absdiff(src, blur))
    mag = cv2.max(cv2.max(c0, c1), c2)
    m_mid = cv2.threshold(mag, thresh, 255, cv2.THRESH_BINARY)[1]
    if not cv2.countNonZero(m_mid):
        return src
    m_full = cv2.threshold(mag, thresh + 8, 255, cv2.THRESH_BINARY)[1]
    out = src.copy()
    cv2.copyTo(cv2.addWeighted(src, 1.0 + 0.45 * amount, blur, -0.45 * amount, 0), m_mid, out)
    cv2.copyTo(cv2.addWeighted(src, 1.0 + amount, blur, -amount, 0), m_full, out)
    return out


def _invoke_roma_on_device(model, base, top, root, dev):
    global _ROMA_DEVICE
    if model is None:
        model = load_roma(root)
    if _ROMA_DEVICE != dev:
        model.to(dev)
        _ROMA_DEVICE = dev
    _set_roma_device(dev)
    ctx = torch.autocast('cuda', dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()) if dev == 'cuda' else contextlib.nullcontext()
    with ctx:
        return model, model.match(base.copy(), top.copy())


def _offload_roma_to_cpu(model):
    global _ROMA_DEVICE
    if model is not None:
        model.to('cpu')
    _set_roma_device('cpu')
    _ROMA_DEVICE = 'cpu'
    _release_cuda()


def _run_roma_match(base, top, root, detector, target_device, keep_both):
    global _KEEP_BOTH_OOM_DISABLED
    use_gpu = target_device in ('cuda', 'mps')
    model = None
    try:
        if hasattr(torch, 'set_float32_matmul_precision'):
            torch.set_float32_matmul_precision("highest")
        try:
            model, pred = _invoke_roma_on_device(model, base, top, root, target_device)
        except torch.cuda.OutOfMemoryError:
            if not keep_both:
                raise
            _log('warn', 'roma_oom_downgrade', device='cuda', reason='cuda_oom_offload_detector')
            _KEEP_BOTH_OOM_DISABLED = True
            keep_both = False
            if detector is not None and detector.device == 'cuda':
                detector.move_to('cpu')
            _release_cuda()
            model, pred = _invoke_roma_on_device(model, base, top, root, target_device)
        except (RuntimeError, TypeError, NotImplementedError) as _exc:
            if target_device != 'mps':
                raise
            _log('warn', 'roma_oom_downgrade', device='mps', reason=str(_exc)[:200])
            if detector is not None and getattr(detector, '_on_device', detector.device) == 'mps':
                detector.move_to('cpu')
            _offload_roma_to_cpu(model)
            model, pred = _invoke_roma_on_device(model, base, top, root, 'cpu')
        warp = pred['warp_AB'].float().cpu().numpy().squeeze()
        confidence = pred['overlap_AB'].float().cpu().numpy().squeeze()
        del pred
    finally:
        if use_gpu and not keep_both:
            _offload_roma_to_cpu(model)
    return warp, confidence, keep_both


def _trim_residual_white_slit(ib_m, bg_m, tg_m, rows, start_cols, max_extra=8):
    axis = ib_m.shape[1]
    slit = (tg_m >= 230) & (bg_m < 200)
    active = rows.copy()
    cols = start_cols.copy()
    removed = 0
    for _ in range(max_extra):
        ok = cols < axis
        if not ok.any():
            break
        r_ok, c_ok = active[ok], cols[ok]
        hit = ib_m[r_ok, c_ok] & slit[r_ok, c_ok]
        if not hit.any():
            break
        ib_m[r_ok[hit], c_ok[hit]] = False
        removed += int(hit.sum())
        active, cols = r_ok[hit], c_ok[hit] + 1
    return removed


def _trim_white_scan_side(ib_m, bg_m, tg_m, max_rim):
    cross, axis = ib_m.shape
    has_any = ib_m.any(axis=1)
    if int(has_any.sum()) < max(16, int(cross * 0.20)):
        return 0
    first = np.argmax(ib_m, axis=1)
    rows = np.where(has_any)[0]
    first_r = first[rows]
    min_dark = max(24, int(cross * 0.04))
    scan_lim = min(max_rim, axis)
    ratios = []
    for d in range(scan_lim):
        cols = first_r + d
        ok = cols < axis
        r_ok, c_ok = rows[ok], cols[ok]
        in_b = ib_m[r_ok, c_ok]
        r_ok, c_ok = r_ok[in_b], c_ok[in_b]
        dark_b = bg_m[r_ok, c_ok] < 200
        if int(dark_b.sum()) < min_dark:
            ratios.append(0.0)
        else:
            ratios.append(float((tg_m[r_ok, c_ok][dark_b] >= 235).mean()))
    if not ratios or max(ratios[:2]) < 0.65:
        return 0
    trim_d = 0
    for d, r in enumerate(ratios):
        if r >= 0.58:
            trim_d = d + 1
            continue
        if r >= 0.38 and d <= trim_d + 1:
            trim_d = d + 1
            continue
        if d >= 2:
            break
    eff_d = min(scan_lim, trim_d + 2)
    xs = np.arange(axis)[None, :]
    trim_mask = ib_m & (xs < first[:, None] + eff_d)
    removed = int(np.count_nonzero(trim_mask))
    ib_m[trim_mask] = False
    if trim_d > 0:
        removed += _trim_residual_white_slit(ib_m, bg_m, tg_m, rows, first_r + eff_d, 8)
    return removed


def _trim_white_scan_rim(base_gray, top_gray, in_bounds):
    h, w = base_gray.shape[:2]
    max_rim = max(28, min(48, int(round(min(h, w) * 0.025))))
    ib = in_bounds.copy()
    removed = 0
    for ib_m, bg_m, tg_m in (
        (ib, base_gray, top_gray),
        (ib[:, ::-1], base_gray[:, ::-1], top_gray[:, ::-1]),
        (ib.T, base_gray.T, top_gray.T),
        (ib[::-1, :].T, base_gray[::-1, :].T, top_gray[::-1, :].T),
    ):
        removed += _trim_white_scan_side(ib_m, bg_m, tg_m, max_rim)
    return ib, removed


def _resize_prior_fallback(top_prior, w, h):
    if top_prior is None:
        return None
    if top_prior.shape[:2] == (h, w):
        return top_prior.copy()
    return cv2.resize(top_prior, (w, h), interpolation=cv2.INTER_LINEAR)


@torch.inference_mode()
def refine(base, top, raw, root, detector=None, options=None, return_bounds=False, top_prior=None):
    t_roma = time.perf_counter()
    opts = _DEFAULT_ALIGN_OPTS if options is None else options
    target_device = _resolve_device()
    keep_both = (target_device == 'cuda') and _should_keep_both_on_cuda()
    if not keep_both and detector is not None and detector.device in ('cuda', 'mps'):
        detector.move_to('cpu')
    warp, confidence, keep_both = _run_roma_match(base, top, root, detector, target_device, keep_both)
    if warp.ndim != 3 or warp.shape[-1] != 2 or confidence.shape != warp.shape[:2]:
        raise ValueError('unexpected RoMa shape')
    roma_ms = round((time.perf_counter() - t_roma) * 1000)
    t_warp = time.perf_counter()
    h, w = base.shape[:2]
    warped_prior = None
    if _apply_roma_warp is not _ORIG_APPLY_ROMA_WARP:
        warped = _apply_roma_warp(base, top, raw, warp, confidence)
        in_bounds = np.ones((h, w), dtype=bool)
        metrics = {'mode': 'mock', 'p90_res': 0.0, 'grad_before': 0.0, 'grad_after': 0.0, 'panel_hits': 0}
        warped_prior = _resize_prior_fallback(top_prior, w, h)
    elif top_prior is None:
        warped, in_bounds, metrics = _apply_roma_warp_with_bounds(
            base, top, raw, warp, confidence,
            warp_mode=opts['warp_mode'], nonrigid_strength=opts['nonrigid_strength'], resample_filter=opts['resample_filter'],
        )
    else:
        warped, in_bounds, metrics, warped_prior = _apply_roma_warp_with_bounds(
            base, top, raw, warp, confidence,
            warp_mode=opts['warp_mode'], nonrigid_strength=opts['nonrigid_strength'],
            resample_filter=opts['resample_filter'], top_prior=top_prior,
        )
    warp_ms = round((time.perf_counter() - t_warp) * 1000)
    in_bounds_pct = round(float(in_bounds.mean()) * 100.0, 2)
    metrics['in_bounds_pct'] = in_bounds_pct
    free_mb, _ = _cuda_vram_mb()
    _log(
        'info', 'roma_refine', roma_ms=roma_ms, warp_ms=warp_ms, keep_both=keep_both, vram_free_mb=free_mb,
        warp_mode=opts['warp_mode'], strength=opts['nonrigid_strength'], resample=opts['resample_filter'],
        tone_match=opts['tone_match'], sharpen=opts['sharpen_level'], mask_expand=opts['mask_expand'],
        mode=metrics['mode'], p90_res=metrics['p90_res'], grad_before=metrics['grad_before'],
        grad_after=metrics['grad_after'], in_bounds_pct=in_bounds_pct, panel_hits=metrics['panel_hits'],
    )
    if not return_bounds:
        return warped
    return (warped, in_bounds, metrics, warped_prior) if top_prior is not None else (warped, in_bounds, metrics)


def read_bytes(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise EOFError()
    return data


def _read_khl_request(reader):
    header = reader.read(12)
    if not header:
        return None
    if len(header) != 12:
        raise EOFError()
    w, h, flags = struct.unpack('<III', header)
    if min(w, h) < 1 or w * h > 100_000_000:
        raise ValueError('invalid geometry')
    tw, th = w, h
    if flags & FLAG_NATIVE_TOP:
        tw, th = struct.unpack('<II', read_bytes(reader, 8))
        if min(tw, th) < 1 or tw * th > 100_000_000:
            raise ValueError('invalid top geometry')
    opts = dict(_DEFAULT_ALIGN_OPTS)
    if flags & FLAG_ALIGN_OPTIONS:
        opts = _parse_align_options(read_bytes(reader, 8))
    base = np.frombuffer(read_bytes(reader, w * h * 3), np.uint8).reshape(h, w, 3)
    top = np.frombuffer(read_bytes(reader, tw * th * 3), np.uint8).reshape(th, tw, 3)
    prior = np.frombuffer(read_bytes(reader, w * h), np.uint8).reshape(h, w)
    top_prior = None
    if flags & FLAG_NATIVE_TOP_PRIOR:
        top_prior = np.frombuffer(read_bytes(reader, tw * th), np.uint8).reshape(th, tw)
    return w, h, flags, opts, base, top, prior, top_prior


def _emit_page_log(align_only, w, h, run_roma, opts, metrics, tone_status, timings, counts, device):
    shared = dict(
        roma=run_roma,
        warp_mode=opts['warp_mode'],
        strength=opts['nonrigid_strength'],
        resample=opts['resample_filter'],
        tone_match=opts['tone_match'],
        sharpen=opts['sharpen_level'],
        mask_expand=opts['mask_expand'],
        mode=metrics['mode'],
        p90_res=metrics['p90_res'],
        grad_before=metrics['grad_before'],
        grad_after=metrics['grad_after'],
        in_bounds_pct=metrics['in_bounds_pct'],
        panel_hits=metrics['panel_hits'],
        rim_trim_px=metrics.get('rim_trim_px', 0),
        tone_status=tone_status,
    )
    if align_only:
        _log('info', 'koharu_align_only_done', width=w, height=h, raw_objs=counts['raw_objs'], elapsed_ms=timings['total_ms'], **shared)
        return
    _log(
        'info',
        'page_done',
        w=w,
        h=h,
        raw_ms=timings['raw_ms'],
        roma_ms=timings['roma_ms'],
        top_ms=timings['top_ms'],
        compose_ms=timings['compose_ms'],
        total_ms=timings['total_ms'],
        raw_objs=counts['raw_objs'],
        top_objs=counts['top_objs'],
        mask_px=counts['mask_px'],
        spiky_rooms=counts.get('spiky_rooms', 0),
        black_rooms=counts.get('black_rooms', 0),
        oob_plain_px=counts.get('oob_plain_px', 0),
        device=device,
        **shared,
    )


def _trim_cuda_cache(detector):
    if detector.device == 'cuda' and torch.cuda.is_available():
        try:
            if int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()) > 1024 ** 3:
                torch.cuda.empty_cache()
        except Exception:
            pass
    else:
        _release_cuda()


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


def _clean_oob_pixels(base, top, in_bounds, mask):
    if in_bounds.all():
        return top
    top = top.copy()
    top[~in_bounds] = base[~in_bounds]
    oob_clean = (~in_bounds) & (mask >= 128)
    if oob_clean.any():
        paper_px = base[oob_clean & (base.min(axis=2) >= 200)]
        fill = np.median(paper_px, axis=0).astype(np.uint8) if paper_px.size else np.uint8(255)
        top[oob_clean] = fill
    return top


def serve(root, reader, writer):
    detector = Detector(_resolve_model_path(root, 'MANGA_KOHARU_WEIGHTS', 'koharu.safetensors'))
    while True:
        req = _read_khl_request(reader)
        if req is None:
            return
        t_page = time.perf_counter()
        w, h, flags, opts, base, top, prior, top_prior = req
        run_roma = bool(flags & FLAG_ROMA)
        align_only = bool(flags & FLAG_ALIGN_ONLY)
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
        raw_objs = sum(map(len, raw))
        translated = None
        if align_only:
            mask = np.zeros((h, w), dtype=np.uint8)
            text = np.zeros((h, w), dtype=np.uint8)
            top_objs, c_stats = 0, {'spiky_rooms': 0, 'black_rooms': 0, 'oob_plain_px': 0}
        else:
            t2 = time.perf_counter()
            translated = detector.detect(top)
            top_ms = round((time.perf_counter() - t2) * 1000)
            t3 = time.perf_counter()
            _LAST_COMPOSE_STATS.update(spiky_rooms=0, black_rooms=0, oob_plain_px=0)
            mask, text = compose(base, top, raw, translated, prior, valid_bounds=in_bounds, mask_expand=opts['mask_expand'])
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
        del base, top, prior, top_prior, warped_top_prior, raw, translated, mask, text, in_bounds
        _trim_cuda_cache(detector)

if __name__=='__main__':
    with contextlib.redirect_stdout(sys.stderr):
        serve(Path(__file__).resolve().parents[1],sys.stdin.buffer,sys.__stdout__.buffer)

