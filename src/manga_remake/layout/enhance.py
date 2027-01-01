"""译图色阶匹配、边缘门控锐化、扫描白边裁切与越界像素清理。

位于 `scripts/layout` 增强层（仅依赖 `protocol`），由入口 `scripts/koharu_layout.py`
在 RoMa 几何对齐之后调用：先做色阶匹配与扫描白边裁切（为 `mask.compose` 提供更干净的
`valid_bounds`），合成结束后再做锐化与越界区像素清理。
"""

import cv2
import numpy as np

from ..domain.config import TopDenoiseLevel as Denoise
from .protocol import _log, TONE_AUTO, TONE_GENTLE, TONE_OFF, _SHARPEN_PRESETS


def _build_tone_lut(b_lo, b_hi, t_lo, t_hi, strength, gamma):
    """构造分段连续 gamma 色阶 LUT：暗部/亮部线性锚定端点防止断层，中间调按 gamma 曲线映射。"""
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
    """将黑白译图的墨迹黑位与纸白亮位对齐到底图；彩图、暗像素不足或反差过平场景直接跳过。"""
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
    # 彩图保护：95 分位通道差 >= 18 视为彩色画面，避免灰度统计 LUT 破坏色彩平衡
    if float(np.percentile(sat_b, 95)) >= 18.0 or float(np.percentile(sat_t, 95)) >= 18.0:
        return top, 'skip_color'
    bg = cv2.cvtColor(b_sub, cv2.COLOR_RGB2GRAY)[ib_s]
    tg = cv2.cvtColor(t_sub, cv2.COLOR_RGB2GRAY)[ib_s]
    bg_dark, tg_dark = bg[bg < 140], tg[tg < 160]
    # 暗像素不足（如大面积纯白页）会导致黑位分位数失稳，直接跳过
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
    # 即使整页判定为黑白图，仍保留局部高饱和像素（如彩标/印章）的原色
    cmask = cv2.threshold(sat, 24, 255, cv2.THRESH_BINARY)[1]
    if cv2.countNonZero(cmask):
        cv2.copyTo(top, cmask, lut_top)
    return lut_top, status


_DENOISE_PRESETS = {Denoise.LIGHT: (3, 10), Denoise.MEDIUM: (5, 18), Denoise.STRONG: (7, 28)}


def _auto_denoise_level(top):
    """Estimate noise on sparse, low-contrast 8x8 patches, ignoring ink edges."""
    h, w = top.shape[:2]
    if min(h, w) < 8:
        return Denoise.OFF
    patches = np.lib.stride_tricks.sliding_window_view(top[:, :, 1], (8, 8))[::32, ::32]
    flat = patches[np.ptp(patches, axis=(-2, -1)) < 48]
    if len(flat) < 8:
        return Denoise.OFF
    # Adjacent differences reduce the influence of smooth gradients.
    noise = np.median(np.abs(np.diff(flat.astype(np.int16), axis=2)))
    if noise < 2:
        return Denoise.OFF
    return Denoise.LIGHT if noise < 5 else Denoise.MEDIUM


def _apply_top_denoise(top, level):
    if not level:
        return top
    chosen = _auto_denoise_level(top) if level == Denoise.AUTO else level
    _log("info", "top_denoise", requested=int(level), applied=int(chosen))
    if not chosen:
        return top
    diameter, sigma = _DENOISE_PRESETS[chosen]
    return cv2.bilateralFilter(top, d=diameter, sigmaColor=sigma, sigmaSpace=sigma)


def _apply_top_sharpen(top, level):
    """边缘门控非锐化掩蔽：仅在梯度超过阈值处分级增强，避免放大平坦纸面的扫描噪点。"""
    preset = _SHARPEN_PRESETS.get(level)
    if preset is None:
        return top
    amount, sigma, thresh = preset
    src = top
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


def _trim_residual_white_slit(ib_m, bg_m, tg_m, rows, start_cols, max_extra=8):
    """主白边裁切后再按行向内逐像素吞掉残留的细白缝，防止底图暗线处透出白边。"""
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
    """通过视图旋转/转置复用单边扫描逻辑，裁掉译图四边疑似扫描白边并收缩 `in_bounds`。"""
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


def _clean_oob_pixels(base, top, in_bounds, mask):
    """清理几何越界区像素：蒙版外回填底图保持连续，蒙版内涂纸白中位色以擦除残留日文。"""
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
