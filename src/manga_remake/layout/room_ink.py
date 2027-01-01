"""仅文字模式的纯色气泡笔画提取，气泡识别与整泡覆盖策略留在编排层。"""

import cv2
import numpy as np

from .geometry import grow, select_connected
from .mask_review import contrast_unchanged


def _filter_room_changed_components(changed, real_seed, exp_bbox, base_gray, top_gray):
    """过滤白气泡内仅因 1-2px 偏移/毛刺触发极低密度种子的未改动小图标或装饰元素。"""
    y0, _y1, x0, _x1 = exp_bbox
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(changed.astype(np.uint8), connectivity=8)
    kept = np.zeros_like(changed)
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        sx, sy, rw, rh = (
            int(stats[i, k])
            for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)
        )
        sub = lbl[sy : sy + rh, sx : sx + rw] == i
        sc = int(np.count_nonzero(real_seed[sy : sy + rh, sx : sx + rw] & sub))
        # 按占比门控：小标点/浊音点种子占比高（> 3%），单独保留
        if sc < area * 0.03:
            gb = (y0 + sy, y0 + sy + rh, x0 + sx, x0 + sx + rw)
            if contrast_unchanged(gb, base_gray, top_gray, check_strokes=True):
                continue
        kept[sy : sy + rh, sx : sx + rw] |= sub
    return kept


def _faint_strokes(gray, ink, other_min, diff, median):
    """干净纸面上的浅色细线和小标点可能没有深色种子，排除零散网点和密集渐变。"""
    weak = ink & (gray >= 110) & (other_min > 225) & (diff > 35)
    if not weak.any():
        return weak
    # 相邻浅色笔画至少三个像素，且 9x9 周围接近纸面亮度。
    near = cv2.boxFilter(weak.astype(np.uint8), -1, (3, 3), normalize=False)
    paper = cv2.blur(gray, (9, 9)) >= max(230, int(median) - 16)
    rim = cv2.erode(np.where(weak, 255, gray).astype(np.uint8), np.ones((5, 5), np.uint8))
    return weak & (near >= 3) & paper & (rim >= max(232, int(median) - 12))


def room_changed_text_cover(exp_sub, exp_bbox, base_gray, top_gray, diff, strong, r):
    y0, y1, x0, x1 = exp_bbox
    bg_s, tg_s = base_gray[y0:y1, x0:x1], top_gray[y0:y1, x0:x1]
    diff_s, strong_s = diff[y0:y1, x0:x1], strong[y0:y1, x0:x1]
    b_vals, t_vals = bg_s[exp_sub], tg_s[exp_sub]
    if b_vals.size == 0:
        return np.zeros_like(exp_sub)
    b_bright, t_bright = b_vals[b_vals >= 180], t_vals[t_vals >= 180]
    b_med = float(np.median(b_bright)) if b_bright.size >= 16 else float(np.percentile(b_vals, 85))
    t_med = float(np.median(t_bright)) if t_bright.size >= 16 else float(np.percentile(t_vals, 85))
    b_ink = bg_s < min(215, int(b_med) - 24)
    t_ink = tg_s < min(215, int(t_med) - 24)
    raw_changed = exp_sub & (
        (b_ink & (~t_ink)) | (t_ink & (~b_ink)) | (b_ink & t_ink & (diff_s > 35)) | strong_s
    )
    k3 = np.ones((3, 3), np.uint8)
    b_min3, t_min3 = cv2.erode(bg_s, k3), cv2.erode(tg_s, k3)
    b3_s, t3_s = cv2.blur(bg_s, (3, 3)), cv2.blur(tg_s, (3, 3))
    b_core, t_core = min(185, int(b_med) - 45), min(185, int(t_med) - 45)
    b_clear, t_clear = min(210, int(b_med) - 20), min(210, int(t_med) - 20)
    real_seed = exp_sub & (
        strong_s
        | _faint_strokes(bg_s, b_ink, t_min3, diff_s, b_med)
        | _faint_strokes(tg_s, t_ink, b_min3, diff_s, t_med)
        | ((bg_s < b_core) & (b3_s < 200) & (t_min3 > t_clear) & (diff_s > 55))
        | ((tg_s < t_core) & (t3_s < 200) & (b_min3 > b_clear) & (diff_s > 55))
    )
    changed = select_connected(raw_changed, real_seed, connectivity=8)
    inner = exp_sub & (~grow(~exp_sub, min(6, max(4, r + 1))))
    if inner.any():
        k7 = np.ones((7, 7), np.uint8)
        shifted_rim = (~inner) & (cv2.erode(bg_s, k7) < 165) & (cv2.erode(tg_s, k7) < 165)
        changed = select_connected(changed & (~shifted_rim), inner, connectivity=8)
    if not changed.any():
        return changed
    kept = _filter_room_changed_components(changed, real_seed, exp_bbox, base_gray, top_gray)
    return grow(kept, max(2, r)) & exp_sub if kept.any() else kept
