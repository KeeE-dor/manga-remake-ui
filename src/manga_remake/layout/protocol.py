"""Shared layout constants and structured logging."""

import json
import sys

# 4 类检测标签编号，必须与模型输出及下游分组索引保持一致
TEXT, EFFECT, BUBBLE, PANEL = range(4)

WARP_AUTO, WARP_GLOBAL_H, WARP_PANEL_AFFINE, WARP_SMOOTH_NONRIGID = range(4)
RESAMPLE_LANCZOS4, RESAMPLE_CUBIC = 0, 1
TONE_OFF, TONE_AUTO, TONE_GENTLE, TONE_STRONG = range(4)
SHARPEN_OFF, SHARPEN_LIGHT, SHARPEN_MEDIUM, SHARPEN_STRONG = range(4)

_DEFAULT_ALIGN_OPTS = {
    'warp_mode': WARP_AUTO,
    'nonrigid_strength': 1,
    'resample_filter': RESAMPLE_LANCZOS4,
    'tone_match': TONE_OFF,
    'denoise_level': 0,
    'sharpen_level': SHARPEN_OFF,
}

# 平滑非刚性残差场强度预设：(fine_sigma, max_strain, max_res_frac)
_NONRIGID_PRESETS = {
    0: (2.4, 0.05, 0.025),
    1: (1.8, 0.08, 0.035),
    2: (1.2, 0.10, 0.050),
}

# 边缘门控锐化预设：(amount, sigma, threshold)
_SHARPEN_PRESETS = {
    SHARPEN_LIGHT: (0.35, 1.0, 14),
    SHARPEN_MEDIUM: (0.65, 1.1, 12),
    SHARPEN_STRONG: (1.00, 1.2, 10),
}


def _log(level, event, **fields):
    """Write layout events to stderr."""
    payload = {'level': str(level).lower(), 'event': str(event)}
    for k, v in fields.items():
        if v is not None:
            payload[k] = v
    if sys.stderr is None:
        return
    try:
        sys.stderr.write(
            '@KHL_LOG ' + json.dumps(payload, ensure_ascii=False, separators=(',', ':'), default=str) + '\n'
        )
        sys.stderr.flush()
    except OSError:
        pass
