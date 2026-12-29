"""RoMa 稠密配准与分层几何对齐流水线（全局单应性 -> 平滑非刚性残差场 -> 分格仿射细化）。

位于 `scripts/layout` 算法编排层（依赖 `protocol`、`geometry`、`runtime`），由入口
`scripts/koharu_layout.py` 调用。下游输出对齐后的译图、有效像素边界 `in_bounds`、
同步变换后的 `warped_top_prior` 与梯度余弦对齐指标。
"""

import contextlib
import time

import cv2
import numpy as np
import torch

from . import runtime
from .geometry import _as_roi, _bbox_slices, _mask_bbox, _roi_to_window
from .protocol import (
    BUBBLE,
    EFFECT,
    PANEL,
    RESAMPLE_CUBIC,
    RESAMPLE_LANCZOS4,
    TEXT,
    WARP_AUTO,
    WARP_GLOBAL_H,
    WARP_PANEL_AFFINE,
    _DEFAULT_ALIGN_OPTS,
    _NONRIGID_PRESETS,
    _log,
)


def _build_atomic_text_regions(raw, h, w):
    """合并气泡/文字/拟声词为不可撕裂原子区，防止噪声分格掩膜切穿字符。"""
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
    """闭运算填充 RF-DETR 分格掩膜内部孔洞，再按 55% 重叠阈值对原子文字区做整块吸纳或排除。"""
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
        sub_paste[sub_mask] = overlap >= area * 0.55
    return paste


def _interp_flag(resample_filter):
    if resample_filter == RESAMPLE_CUBIC:
        return cv2.INTER_CUBIC
    return getattr(cv2, 'INTER_LANCZOS4', cv2.INTER_CUBIC)


def _precompute_grad_half(gray):
    """将参考图降采样至长边 <= 1024 并计算平滑 Sobel 梯度，作为对齐验收门控基准。"""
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
    """计算有效区域内的梯度方向余弦相似度，对亮度/对比度差异不敏感，适合跨版本漫画对齐验收。"""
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
    """筛选 RoMa 置信度 > 0.65 且映射在图内的对应点，并剔除文字/拟声词区以避免译文差异污染几何拟合。"""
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


def _is_valid_homography_for_dims(H, tw, th, w, h):
    """单应性几何合法性校验：映射后四角须保持凸多边形、正向面积比在 [0.45, 2.20] 且与画幅重叠 >= 45%。"""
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


def _is_valid_homography(H, w, h):
    if not _is_valid_homography_for_dims(H, w, h, w, h):
        return False
    corners = np.float32([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]])
    mapped = cv2.perspectiveTransform(corners, H).reshape(4, 2)
    area_ratio = cv2.contourArea(mapped) / max(1.0, float(w * h))
    if not (0.85 <= area_ratio <= 1.15):
        return False
    max_shift = float(np.max(np.hypot(mapped[:, 0] - corners[:, 0, 0], mapped[:, 1] - corners[:, 0, 1])))
    return max_shift <= min(w, h) * 0.08


def _refine_homography(H, inl_mask, p_top, p_base, tw, th, w, h, ransac_th):
    """在粗 RANSAC 单应性基础上做收紧内点重拟合，仅在几何合法时采纳精化结果。"""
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
    """拟合全局单应性矩阵；要求至少 128 个采样点与 64 个 RANSAC 内点并通过几何校验。"""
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
    """置信度加权归一化卷积，防止低置信度/空白区域将残差位移向量拉向 0。"""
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
    """在逆单应性坐标上拟合平滑非刚性残差场（MAD 限幅 + 粗网格归一化卷积 + 最大应变限幅）。"""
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
    """构建非刚性重映射并计算梯度余弦得分，供上层门控决定是否替代全局单应性。"""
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
    """对单个分格从原生译图坐标直接拟合 2D 仿射变换，校验点跨度与奇异值缩放比例以防病态扭曲。"""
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
    """局部 ROI 应用分格仿射变换；仅当梯度余弦得分净提升 > 0.015 时才覆盖画布与先验。"""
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
    """按检测分格逐格尝试原生仿射细化，弥补全局/平滑变换无法处理的跨分格排版位移。"""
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
    """拟合全局单应性并按梯度余弦验收门控决定是否采纳（同尺寸要求更严格的正增益）。"""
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


def _resize_prior_fallback(top_prior, w, h):
    if top_prior is None:
        return None
    if top_prior.shape[:2] == (h, w):
        return top_prior.copy()
    return cv2.resize(top_prior, (w, h), interpolation=cv2.INTER_LINEAR)


def _invoke_roma_on_device(model, base, top, root, dev, roma_loader=None, *, runtime_state=None):
    if model is None:
        model = roma_loader(root) if roma_loader is not None else runtime.load_roma(root)
    if runtime_state is not None:
        changed = runtime_state.roma_device != dev
        if changed or (roma_loader is not None and hasattr(model, 'to')):
            model.to(dev)
        if changed:
            runtime_state.roma_device = dev
            runtime._set_roma_device(dev)
    elif roma_loader is not None and hasattr(model, 'to'):
        model.to(dev)
    elif runtime_state is None and runtime._ROMA_DEVICE != dev:
        model.to(dev)
        runtime._ROMA_DEVICE = dev
    if runtime_state is None:
        runtime._set_roma_device(dev)
    ctx = torch.autocast('cuda', dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()) if dev == 'cuda' else contextlib.nullcontext()
    with ctx:
        return model, model.match(base.copy(), top.copy())


def _offload_roma_to_cpu(model, *, runtime_state=None):
    if model is not None:
        model.to('cpu')
    runtime._set_roma_device('cpu')
    if runtime_state is not None:
        runtime_state.roma_device = 'cpu'
    else:
        runtime._ROMA_DEVICE = 'cpu'
    runtime._release_cuda()


def _run_roma_match(base, top, root, detector, target_device, keep_both, roma_loader=None, *, allow_cpu_fallback=True, runtime_state=None):
    """执行 RoMa 推理并协作管理双模型显存：CUDA OOM 时永久降级并卸载 Detector；MPS 异常时回退 CPU。"""
    use_gpu = target_device in ('cuda', 'mps')
    model = None
    try:
        if hasattr(torch, 'set_float32_matmul_precision'):
            torch.set_float32_matmul_precision("highest")
        try:
            model, pred = _invoke_roma_on_device(model, base, top, root, target_device, roma_loader=roma_loader, runtime_state=runtime_state)
        except torch.cuda.OutOfMemoryError:
            if not keep_both:
                raise
            _log('warn', 'roma_oom_downgrade', device='cuda', reason='cuda_oom_offload_detector')
            if runtime_state is not None:
                runtime_state.keep_both_oom_disabled = True
            else:
                runtime._KEEP_BOTH_OOM_DISABLED = True
            keep_both = False
            if detector is not None and detector.device == 'cuda':
                detector.move_to('cpu')
            runtime._release_cuda()
            model, pred = _invoke_roma_on_device(model, base, top, root, target_device, roma_loader=roma_loader, runtime_state=runtime_state)
        except (RuntimeError, TypeError, NotImplementedError) as _exc:
            if target_device != 'mps' or not allow_cpu_fallback:
                raise
            _log('warn', 'roma_oom_downgrade', device='mps', reason=str(_exc)[:200])
            if detector is not None and getattr(detector, '_on_device', detector.device) == 'mps':
                detector.move_to('cpu')
            _offload_roma_to_cpu(model, runtime_state=runtime_state)
            model, pred = _invoke_roma_on_device(model, base, top, root, 'cpu', roma_loader=roma_loader, runtime_state=runtime_state)
        warp = pred['warp_AB'].float().cpu().numpy().squeeze()
        confidence = pred['overlap_AB'].float().cpu().numpy().squeeze()
        del pred
    finally:
        if use_gpu and not keep_both:
            _offload_roma_to_cpu(model, runtime_state=runtime_state)
    return warp, confidence, keep_both


@torch.inference_mode()
def refine(base, top, raw, root, detector=None, options=None, return_bounds=False, top_prior=None, *, device_override=None, allow_cpu_fallback=True, roma_loader=None, runtime_state=None):
    """对外配准入口：调度 Detector/RoMa 显存卸载策略，完成稠密匹配、分层几何变形与指标日志上报。"""
    t_roma = time.perf_counter()
    opts = _DEFAULT_ALIGN_OPTS if options is None else options
    target_device = runtime._resolve_device(device_override, allow_cpu_fallback=allow_cpu_fallback)
    keep_both = (target_device == 'cuda') and runtime._should_keep_both_on_cuda(state=runtime_state)
    if not keep_both and detector is not None and detector.device in ('cuda', 'mps'):
        detector.move_to('cpu')
    warp, confidence, keep_both = _run_roma_match(base, top, root, detector, target_device, keep_both, roma_loader=roma_loader, allow_cpu_fallback=allow_cpu_fallback, runtime_state=runtime_state)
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
    free_mb, _ = runtime._cuda_vram_mb()
    _log(
        'info', 'roma_refine', roma_ms=roma_ms, warp_ms=warp_ms, keep_both=keep_both, vram_free_mb=free_mb,
        warp_mode=opts['warp_mode'], strength=opts['nonrigid_strength'], resample=opts['resample_filter'],
        tone_match=opts['tone_match'], sharpen=opts['sharpen_level'], mask_expand=opts['mask_expand'],
        mask_coverage=opts['mask_coverage'],
        mode=metrics['mode'], p90_res=metrics['p90_res'], grad_before=metrics['grad_before'],
        grad_after=metrics['grad_after'], in_bounds_pct=in_bounds_pct, panel_hits=metrics['panel_hits'],
    )
    if not return_bounds:
        return warped
    return (warped, in_bounds, metrics, warped_prior) if top_prior is not None else (warped, in_bounds, metrics)
