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


def _collect_changed_prior(prior, room_parents, active_bubble_union, strong, base_gray, top_gray, active_room_indices, r):
    h, w = strong.shape[:2]
    prior_bin = (prior >= 128) & (~active_bubble_union)
    recovered_out = np.zeros((h, w), dtype=bool)
    if not prior_bin.any():
        return recovered_out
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
        strong_cnt = int(np.count_nonzero(strong[y:y + rh, x:x + rw] & sub_comp))
        if strong_cnt < max(3, area * 0.012):
            continue
        comp_bbox = (y, y + rh, x, x + rw)
        best_idx, best_ov = None, 0
        for idx, (parent, p_bbox) in enumerate(room_parents):
            if p_bbox is None:
                continue
            p_sub = parent if parent.shape == (p_bbox[1] - p_bbox[0], p_bbox[3] - p_bbox[2]) else parent[p_bbox[0]:p_bbox[1], p_bbox[2]:p_bbox[3]]
            ov = _roi_overlap_count(sub_comp, comp_bbox, p_sub, p_bbox)
            if ov > best_ov:
                best_idx, best_ov = idx, ov
        if best_idx is not None and best_ov >= 0.35 * area:
            active_room_indices.add(best_idx)
        elif not _is_shifted_unchanged_art(sub_comp, comp_bbox, base_gray, top_gray, strong_cnt):
            recovered_out[y:y + rh, x:x + rw] |= sub_comp
    if not recovered_out.any():
        return recovered_out
    grown = grow(recovered_out, r + 1)
    return (grown & (~active_bubble_union)) | (grown & active_bubble_union & grow(strong, 2))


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


def _absorb_white_halo_rim(non_plain_cover, plain_cover, base_gray, top_gray, valid_top, diff):
    if not non_plain_cover.any():
        return non_plain_cover
    ring = grow(non_plain_cover, 3) & (~non_plain_cover) & (~plain_cover) & valid_top
    if not ring.any():
        return non_plain_cover
    b3 = cv2.blur(base_gray, (3, 3)).astype(np.int16)
    t3 = cv2.blur(top_gray, (3, 3)).astype(np.int16)
    cand = ring & (((b3 > 185) & ((b3 - t3) > 40)) | ((t3 > 185) & ((t3 - b3) > 40)))
    if not cand.any():
        return non_plain_cover
    n_lbl, lbl = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    hit = np.zeros(n_lbl, dtype=bool)
    hit[np.unique(lbl[cand & grow(non_plain_cover, 1)])] = True
    hit[0] = False
    added = grow(hit[lbl], 1) & ring & (diff > 25)
    return non_plain_cover | added


def _collect_changed_regions(raw, translated, rooms, room_parents, prior, base_gray, top_gray, r, valid_top):
    h, w = base_gray.shape[:2]
    diff, strong = _strong_ink_mask(base_gray, top_gray)
    strong &= valid_top
    edge = cv2.morphologyEx(base_gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edge_hi = (edge > 55) & (diff > 35) & valid_top
    text = np.zeros((h, w), bool)
    non_plain_cover = np.zeros((h, w), bool)
    active_plain_cores = np.zeros((h, w), bool)
    active_room_indices = set()
    for group in (raw, translated):
        for kind in (TEXT, EFFECT):
            for glyph in group[kind]:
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
                    if core_strong < max(3, n * (0.008 if kind == TEXT else 0.03)):
                        continue
                    sl_bbox = (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)
                    if _is_shifted_unchanged_art(nearby_s, sl_bbox, base_gray, top_gray, strong_cnt):
                        continue
                text[sl] |= nearby_s
                outline_s = edge_hi[sl] & nearby_s
                if inside:
                    active_room_indices.add(owner_idx)
                    parent_sub, parent_bbox = room_parents[owner_idx]
                    core_item = rooms[owner_idx]
                    # Clip glyph patch to safe interior core plus glyph itself so borders are not eaten before plain expansion.
                    core_s = _roi_to_window(core_item[0], core_item[1], sl) if isinstance(core_item, tuple) else core_item[sl]
                    non_plain_cover[sl] |= grow(glyph_s | outline_s, r + 1) & (core_s | glyph_s)
                    parent_s = _roi_to_window(parent_sub, parent_bbox, sl) if parent_sub.shape == (parent_bbox[1] - parent_bbox[0], parent_bbox[3] - parent_bbox[2]) else parent_sub[sl]
                    prot_s = glyph_s & (~parent_s)
                    if prot_s.any():
                        pb = _mask_bbox(prot_s)
                        if pb is not None:
                            py0, py1, px0, px1 = pb
                            wy0, wx0 = sl[0].start, sl[1].start
                            traced_roi = _trace_protruding_ink(
                                (prot_s[py0:py1, px0:px1], (wy0 + py0, wy0 + py1, wx0 + px0, wx0 + px1)),
                                base_gray,
                                top_gray,
                                r,
                            )
                            if traced_roi is not None:
                                _write_roi_or(non_plain_cover, traced_roi[0], traced_roi[1])
                else:
                    non_plain_cover[sl] |= grow(glyph_s | outline_s, r + 1)
    active_bubble_union = np.zeros((h, w), dtype=bool)
    for idx in active_room_indices:
        p_sub, p_bbox = room_parents[idx]
        if p_bbox is not None and p_sub.shape == (p_bbox[1] - p_bbox[0], p_bbox[3] - p_bbox[2]):
            _write_roi_or(active_bubble_union, p_sub, p_bbox)
        else:
            active_bubble_union |= p_sub
    prior_pad = _collect_changed_prior(
        prior, room_parents, active_bubble_union, strong, base_gray, top_gray, active_room_indices, r
    )
    if prior_pad.any():
        non_plain_cover |= prior_pad
        text |= prior_pad
    plain_cover = np.zeros((h, w), dtype=bool)
    for idx in active_room_indices:
        core = rooms[idx]
        parent, p_bbox = room_parents[idx]
        if _is_plain_paper_room(core, p_bbox, top_gray, base_gray):
            exp_roi = _expand_plain_room(core, parent, p_bbox, base_gray, top_gray, r)
            if exp_roi is not None:
                _write_roi_or(plain_cover, exp_roi[0], exp_roi[1])
                _write_roi_or(text, exp_roi[0], exp_roi[1])
            if isinstance(core, tuple):
                _write_roi_or(active_plain_cores, core[0], core[1])
            else:
                active_plain_cores |= core
        else:
            sl = _bbox_slices(p_bbox, r, h, w)
            core_s = _roi_to_window(core[0], core[1], sl) if isinstance(core, tuple) else core[sl]
            parent_s = _roi_to_window(parent, p_bbox, sl) if parent.shape == (p_bbox[1] - p_bbox[0], p_bbox[3] - p_bbox[2]) else parent[sl]
            rc_s = core_s & ((diff[sl] > 18) | ((base_gray[sl] < 225) & (top_gray[sl] > 200)) | ((top_gray[sl] < 225) & (base_gray[sl] > 200)))
            rim_s = grow(parent_s, r) & (~core_s) & (prior[sl] >= 128) & ((diff[sl] > 35) | strong[sl])
            rim_grow = grow(rim_s, r) if rim_s.any() else rim_s
            non_plain_cover[sl] |= (grow(rc_s, max(2, r // 2 + 1)) & core_s) | rim_grow
            text[sl] |= core_s | rim_grow
    # Close small gaps only on non-plain glyph patches so adjacent plain bubbles never bridge across borders.
    if non_plain_cover.any():
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        non_plain_cover = cv2.morphologyEx(non_plain_cover.astype(np.uint8), cv2.MORPH_CLOSE, close_k) > 0
        non_plain_cover = _absorb_white_halo_rim(non_plain_cover, plain_cover, base_gray, top_gray, valid_top, diff)
    plain_cover &= valid_top
    non_plain_cover &= valid_top
    text = (text | non_plain_cover) & valid_top
    cover = plain_cover | non_plain_cover
    return cover, plain_cover, text, active_plain_cores, strong


def _protect_external_lineart(cover, active_plain_cores, base_gray, top_gray):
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
        return keep_mask[s_labels] & ~active_plain_cores
    return np.zeros_like(shared)


def compose(base, top, raw, translated, prior):
    h, w = base.shape[:2]
    r = max(2, min(9, round(min(h, w) / 430)))
    base_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    top_gray = cv2.cvtColor(top, cv2.COLOR_RGB2GRAY)
    valid_top = ~_detect_oob_border(base_gray, top_gray)
    bubbles = _solidify_and_merge_bubbles_roi(raw[BUBBLE], translated[BUBBLE], h, w)
    rooms, room_parents = _extract_bubble_rooms(bubbles, r, h, w)
    cover, plain_cover, text, active_plain_cores, strong = _collect_changed_regions(
        raw, translated, rooms, room_parents, prior, base_gray, top_gray, r, valid_top
    )
    protected_shared = _protect_external_lineart(
        cover, active_plain_cores, base_gray, top_gray
    )
    if cover.any():
        final_cover = _prune_zero_strong_fragments(cover & ~protected_shared, plain_cover, strong)
        result = final_cover.astype(np.uint8) * 255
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


def _sample_roma_correspondences(sel, warp, h, w, max_pts):
    ph, pw = sel.shape[:2]
    ys, xs = np.where(sel)
    if xs.size == 0:
        return None, None
    step = max(1, xs.size // max_pts)
    ys, xs = ys[::step], xs[::step]
    p_base = np.stack([(xs + 0.5) / pw * w, (ys + 0.5) / ph * h], axis=1).astype(np.float32)
    p_top = np.stack([(warp[ys, xs, 0] + 1.0) * 0.5 * w, (warp[ys, xs, 1] + 1.0) * 0.5 * h], axis=1).astype(np.float32)
    return p_base, p_top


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


def _fit_panel_transform(sel, paste_mask, warp, dx, dy, h, w):
    p_base, p_top = _sample_roma_correspondences(sel, warp, h, w, 4000)
    p_bbox = _mask_bbox(paste_mask)
    if p_base is not None and len(p_base) >= 128 and p_bbox is not None:
        pw_box = max(1, p_bbox[3] - p_bbox[2])
        ph_box = max(1, p_bbox[1] - p_bbox[0])
        span_x = float(p_base[:, 0].max() - p_base[:, 0].min())
        span_y = float(p_base[:, 1].max() - p_base[:, 1].min())
        # Require points to span the panel before fitting 6-DOF affine to avoid corner leverage drift.
        if span_x >= 0.30 * pw_box and span_y >= 0.30 * ph_box:
            M, inl = cv2.estimateAffine2D(p_top, p_base, method=cv2.RANSAC, ransacReprojThreshold=1.5)
            if M is not None and inl is not None and int(inl.sum()) >= 64:
                sv = np.linalg.svd(M[:, :2], compute_uv=False)
                if 0.95 <= float(sv[1]) and float(sv[0]) <= 1.05:
                    return M.astype(np.float32)
    tx, ty = float(np.median(dx[sel])), float(np.median(dy[sel]))
    if float(np.hypot(tx, ty)) < 0.4:
        return None
    return np.float32([[1.0, 0.0, -tx], [0.0, 1.0, -ty]])


def _apply_roma_warp(base, top, raw, warp, confidence):
    h, w = base.shape[:2]
    ph, pw = confidence.shape
    y, x = np.mgrid[:ph, :pw]
    dx = ((warp[:, :, 0] + 1.0) * 0.5 - (x + 0.5) / pw) * w
    dy = ((warp[:, :, 1] + 1.0) * 0.5 - (y + 0.5) / ph) * h
    valid = (confidence > 0.65) & (np.hypot(dx, dy) < min(w, h) * 0.04)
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
    if int(valid.sum()) < 128:
        return top.copy()
    a_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    b_gray = cv2.cvtColor(top, cv2.COLOR_RGB2GRAY)
    valid_full = cv2.resize(valid.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    if not valid_full.any():
        return top.copy()
    result = top.copy()
    # Tier 1: global RANSAC homography to remove residual page-wide scale/rotation and cover border bubbles.
    p_base, p_top = _sample_roma_correspondences(valid, warp, h, w, 8000)
    if p_base is not None and len(p_base) >= 128:
        H, inl = cv2.findHomography(p_top, p_base, cv2.RANSAC, 1.5)
        if inl is not None and int(inl.sum()) >= 64 and _is_valid_homography(H, w, h):
            cand = cv2.warpPerspective(top, H, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            if cv2.absdiff(a_gray, cv2.cvtColor(cand, cv2.COLOR_RGB2GRAY))[valid_full].mean() + 0.02 < cv2.absdiff(a_gray, b_gray)[valid_full].mean():
                result = cand
    # Tier 2: per-panel RANSAC affine (with translation fallback) warped directly from `top` (single resample).
    panels = raw[PANEL]
    atomic_regions = _build_atomic_text_regions(raw, h, w) if panels else []
    cur_gray = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)
    for panel in panels or [np.ones((h, w), bool)]:
        paste_mask = _solidify_panel_mask(panel, atomic_regions, h, w) if panels else panel
        p_bbox = _mask_bbox(paste_mask)
        if p_bbox is None:
            continue
        sel = valid & (cv2.resize(paste_mask.astype(np.uint8), (pw, ph)) > 0)
        if int(sel.sum()) < 128:
            continue
        matrix = _fit_panel_transform(sel, paste_mask, warp, dx, dy, h, w)
        if matrix is None:
            continue
        py0, py1, px0, px1 = p_bbox
        pm_roi = paste_mask[py0:py1, px0:px1]
        keep_roi = pm_roi & valid_full[py0:py1, px0:px1]
        if not keep_roi.any():
            continue
        M_roi = matrix.astype(np.float64)
        M_roi[0, 2] -= px0
        M_roi[1, 2] -= py0
        cand_roi = cv2.warpAffine(
            top,
            M_roi,
            (px1 - px0, py1 - py0),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        cand_gray_roi = cv2.cvtColor(cand_roi, cv2.COLOR_RGB2GRAY)
        a_roi = a_gray[py0:py1, px0:px1]
        cur_roi = cur_gray[py0:py1, px0:px1]
        if cv2.absdiff(a_roi, cand_gray_roi)[keep_roi].mean() + 0.12 < cv2.absdiff(a_roi, cur_roi)[keep_roi].mean():
            result[py0:py1, px0:px1][pm_roi] = cand_roi[pm_roi]
            cur_roi[pm_roi] = cand_gray_roi[pm_roi]
    return result


@torch.inference_mode()
def refine(base,top,raw,root,detector=None):
    global _KEEP_BOTH_OOM_DISABLED, _ROMA_DEVICE
    t_roma = time.perf_counter()
    h,w=base.shape[:2]
    target_device = _resolve_device()
    use_cuda = target_device == 'cuda'
    use_gpu = target_device in ('cuda', 'mps')
    keep_both = use_cuda and _should_keep_both_on_cuda()
    if not keep_both and detector is not None and detector.device in ('cuda', 'mps'):
        detector.move_to('cpu')
    model = None
    try:
        if hasattr(torch, 'set_float32_matmul_precision'):
            torch.set_float32_matmul_precision("highest")
        def _run_match():
            nonlocal model
            global _ROMA_DEVICE
            if model is None:
                model = load_roma(root)
            if _ROMA_DEVICE != target_device:
                model.to(target_device)
                _ROMA_DEVICE = target_device
            _set_roma_device(target_device)
            with (torch.autocast('cuda', dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()) if target_device == 'cuda' else contextlib.nullcontext()):
                return model.match(base.copy(),top.copy())
        try:
            pred=_run_match()
        except torch.cuda.OutOfMemoryError:
            if not keep_both:
                raise
            _log('warn', 'roma_oom_downgrade', device='cuda', reason='cuda_oom_offload_detector')
            _KEEP_BOTH_OOM_DISABLED = True
            keep_both = False
            if detector is not None and detector.device == 'cuda':
                detector.move_to('cpu')
            _release_cuda()
            pred=_run_match()
        except (RuntimeError, TypeError, NotImplementedError) as _exc:
            if target_device != 'mps':
                raise
            _log('warn', 'roma_oom_downgrade', device='mps', reason=str(_exc)[:200])
            if detector is not None and getattr(detector, '_on_device', detector.device) == 'mps':
                detector.move_to('cpu')
            if model is not None:
                model.to('cpu')
            _set_roma_device('cpu')
            _ROMA_DEVICE = 'cpu'
            _release_cuda()
            target_device = 'cpu'
            pred=_run_match()
        warp=pred['warp_AB'].float().cpu().numpy().squeeze()
        confidence=pred['overlap_AB'].float().cpu().numpy().squeeze()
        del pred
    finally:
        if use_gpu and not keep_both:
            if model is not None:
                model.to('cpu')
            _set_roma_device('cpu')
            _ROMA_DEVICE = 'cpu'
            _release_cuda()
    if warp.ndim!=3 or warp.shape[-1]!=2 or confidence.shape!=warp.shape[:2]:
        raise ValueError('unexpected RoMa shape')
    roma_ms = round((time.perf_counter() - t_roma) * 1000)
    t_warp = time.perf_counter()
    warped = _apply_roma_warp(base, top, raw, warp, confidence)
    warp_ms = round((time.perf_counter() - t_warp) * 1000)
    free_mb, _ = _cuda_vram_mb()
    _log(
        'info',
        'roma_refine',
        roma_ms=roma_ms,
        warp_ms=warp_ms,
        keep_both=keep_both,
        vram_free_mb=free_mb,
    )
    return warped

def read_bytes(stream,n):
    data=stream.read(n)
    if len(data)!=n:
        raise EOFError()
    return data

def serve(root,reader,writer):
    detector=Detector(_resolve_model_path(root, 'MANGA_KOHARU_WEIGHTS', 'koharu.safetensors'))
    while True:
        header=reader.read(12)
        if not header: return
        t_page = time.perf_counter()
        w,h,flags=struct.unpack('<III',header)
        run_roma = bool(flags & 1)
        align_only = bool(flags & 2)
        if min(w,h)<1 or w*h>100_000_000: raise ValueError('invalid geometry')
        def receive(channels):
            return np.frombuffer(read_bytes(reader,w*h*channels),np.uint8).reshape(h,w,channels)
        base,top,prior=receive(3),receive(3),receive(1)[:,:,0]
        raw = []
        raw_ms = 0
        if not align_only or run_roma:
            t0 = time.perf_counter()
            raw = detector.detect(base)
            raw_ms = round((time.perf_counter() - t0) * 1000)
        roma_ms = 0
        if run_roma:
            t1 = time.perf_counter()
            top = refine(base, top, raw, root, detector=detector)
            roma_ms = round((time.perf_counter() - t1) * 1000)
        translated = None
        top_ms = 0
        compose_ms = 0
        raw_objs = sum(map(len,raw))
        if align_only:
            mask = np.zeros((h,w),dtype=np.uint8)
            text = np.zeros((h,w),dtype=np.uint8)
            top_objs = 0
        else:
            t2 = time.perf_counter()
            translated = detector.detect(top)
            top_ms = round((time.perf_counter() - t2) * 1000)
            t3 = time.perf_counter()
            mask,text=compose(base,top,raw,translated,prior)
            compose_ms = round((time.perf_counter() - t3) * 1000)
            top_objs = sum(map(len,translated))
        writer.write(struct.pack('<4sIII',b'KHL1',int(detector.device in ('cuda', 'mps')),raw_objs,top_objs))
        for a in (top,mask,text): writer.write(memoryview(np.ascontiguousarray(a)))
        writer.flush()
        total_ms = round((time.perf_counter() - t_page) * 1000)
        if align_only:
            _log(
                'info',
                'koharu_align_only_done',
                width=w,
                height=h,
                roma=run_roma,
                raw_objs=raw_objs,
                elapsed_ms=total_ms,
            )
        else:
            mask_px = int(np.count_nonzero(mask >= 128))
            _log(
                'info',
                'page_done',
                w=w,
                h=h,
                roma=run_roma,
                raw_ms=raw_ms,
                roma_ms=roma_ms,
                top_ms=top_ms,
                compose_ms=compose_ms,
                total_ms=total_ms,
                raw_objs=raw_objs,
                top_objs=top_objs,
                mask_px=mask_px,
                device=detector.device,
            )
        del base,top,prior,raw,translated,mask,text
        if detector.device == 'cuda' and torch.cuda.is_available():
            try:
                if int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()) > 1024 ** 3:
                    torch.cuda.empty_cache()
            except Exception:
                pass
        else:
            _release_cuda()

if __name__=='__main__':
    with contextlib.redirect_stdout(sys.stderr):
        serve(Path(__file__).resolve().parents[1],sys.stdin.buffer,sys.__stdout__.buffer)

