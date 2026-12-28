import json
import struct
import sys
import numpy as np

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
MASK_COVERAGE_TEXT_ONLY, MASK_COVERAGE_PLAIN_BUBBLE = 0, 1

_DEFAULT_ALIGN_OPTS = {
    'warp_mode': WARP_AUTO,
    'nonrigid_strength': 1,
    'resample_filter': RESAMPLE_LANCZOS4,
    'tone_match': TONE_OFF,
    'sharpen_level': SHARPEN_OFF,
    'mask_expand': MASK_STANDARD,
    'mask_coverage': MASK_COVERAGE_TEXT_ONLY,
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


def read_bytes(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise EOFError()
    return data


def _parse_align_options(raw_bytes):
    wm, ns, rf, tm, sh, me, mc, _r7 = struct.unpack('<BBBBBBBB', raw_bytes)
    return {
        'warp_mode': wm if wm in (0, 1, 2, 3) else 0,
        'nonrigid_strength': ns if ns in (0, 1, 2) else 1,
        'resample_filter': rf if rf in (0, 1) else 0,
        'tone_match': tm if tm in (0, 1, 2, 3) else 0,
        'sharpen_level': sh if sh in (0, 1, 2, 3) else 0,
        'mask_expand': me if me in (0, 1, 2) else 1,
        'mask_coverage': mc if mc in (0, 1) else 0,
    }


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
        mask_coverage=opts['mask_coverage'],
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
        recovered_ink_px=counts.get('recovered_ink_px', 0),
        oob_plain_px=counts.get('oob_plain_px', 0),
        device=device,
        **shared,
    )
