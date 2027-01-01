"""纯 CPU 局部比对。仅在双图都支持未改动时排除候选，保留无法判定的笔画。"""

from dataclasses import dataclass

import cv2
import numpy as np


def _grad_cosine(a, b):
    ax, ay = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    bx, by = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    dot = float(np.sum(ax * bx + ay * by, dtype=np.float64))
    na = float(np.sum(ax * ax + ay * ay, dtype=np.float64))
    nb = float(np.sum(bx * bx + by * by, dtype=np.float64))
    return dot / (float(np.sqrt(na * nb)) + 1e-6)


def _is_halftone_contrast_unchanged(bp, tw, offset, bh, bw, bp_std, tw_std):
    """去网点平滑尺度的未改动校验：兼容压暗/非线性色调压黑的网点背景，并排除擦白/涂黑真实改字。"""
    if min(bh, bw) < 16 or max(bp_std, tw_std) < 12.0:
        return False
    sigma = min(2.5, min(bh, bw) / 10.0)
    bp_h = cv2.GaussianBlur(bp, (0, 0), sigma)
    tw_h = cv2.GaussianBlur(tw, (0, 0), sigma)
    bh_std, th_std = float(bp_h.std()), float(tw_h.std())
    if bh_std >= 8.0 and th_std >= 8.0:
        _, ncc_h, _, loc_h = cv2.minMaxLoc(cv2.matchTemplate(tw_h, bp_h, cv2.TM_CCOEFF_NORMED))
        if ncc_h >= 0.55:
            tp_h = tw_h[loc_h[1] : loc_h[1] + bh, loc_h[0] : loc_h[0] + bw]
            gcos_h = _grad_cosine(bp_h, tp_h)
            if (ncc_h >= 0.80 and gcos_h >= 0.82) or gcos_h >= 0.88:
                return True
    if bh_std < 10.0 and th_std < 10.0 and max(bp_std, tw_std) >= 28.0:
        dy, dx = offset
        tp_c = tw[dy : dy + bh, dx : dx + bw]
        # 搜索窗外围可能带有边线，必须验证候选本身两侧均有高频纹理。
        if min(bp_std, float(tp_c.std())) < 5.0:
            return False
        bp_mean = float(bp_h.mean())
        tp_mean = float(cv2.GaussianBlur(tp_c, (0, 0), sigma).mean())
        # 仅当双图均处于非白纸/非纯黑的灰阶网点区间时才视为纯网点压暗，防止漏掉擦成纯白的网点字
        if 25.0 < bp_mean < 210.0 and 20.0 < tp_mean < 210.0:
            return True
    return False


def _distinct_stroke(base, top):
    """局部真实增删优先于整块的高相关性，双向检查深色笔画与反白字。"""
    core = np.ones((3, 3), np.uint8)
    near = np.ones((5, 5), np.uint8)
    for a, b in ((base, top), (top, base)):
        if np.any(((cv2.dilate(a, core) < 100) & (cv2.erode(b, near) > 155))[2:-2, 2:-2]):
            return True
        if np.any(((cv2.erode(a, core) > 200) & (cv2.dilate(b, near) < 90))[2:-2, 2:-2]):
            return True
    return False


def contrast_unchanged(bbox, base_gray, top_gray, pad=3, *, check_strokes=False):
    """检测仅亮度/对比度或网点压暗导致的伪差异（未改动线稿防误杀）：含原始与去网点平滑两尺度校验。"""
    y0, y1, x0, x1 = bbox
    bh, bw = y1 - y0, x1 - x0
    h, w = base_gray.shape[:2]
    if bh < 8 or bw < 8 or bh * bw > int(h * w * 0.25):
        return False
    sy0, sy1 = max(0, y0 - pad), min(h, y1 + pad)
    sx0, sx1 = max(0, x0 - pad), min(w, x1 + pad)
    bp, tw = base_gray[y0:y1, x0:x1], top_gray[sy0:sy1, sx0:sx1]
    if tw.shape[0] < bh or tw.shape[1] < bw:
        return False
    bp_std, tw_std = float(bp.std()), float(tw.std())
    if bp_std >= 12.0 and tw_std >= 12.0:
        _, ncc, _, loc = cv2.minMaxLoc(cv2.matchTemplate(tw, bp, cv2.TM_CCOEFF_NORMED))
        if ncc >= 0.78:
            tp = tw[loc[1] : loc[1] + bh, loc[0] : loc[0] + bw]
            bs, ts = cv2.GaussianBlur(bp, (3, 3), 0.9), cv2.GaussianBlur(tp, (3, 3), 0.9)
            if _grad_cosine(bs, ts) >= 0.72:
                return not check_strokes or not _distinct_stroke(bp, tp)
    if not _is_halftone_contrast_unchanged(bp, tw, (y0 - sy0, x0 - sx0), bh, bw, bp_std, tw_std):
        return False
    return not _distinct_stroke(bp, top_gray[y0:y1, x0:x1])


def non_halftone_light(gray):
    """区分真实白字笔画与均匀网点白点：仅保留 3x3 实白或局部亮于周围背景的亮笔画。"""
    g3 = cv2.blur(gray, (3, 3))
    g5 = cv2.blur(gray, (5, 5)).astype(np.int16)
    g15 = cv2.blur(gray, (15, 15)).astype(np.int16)
    return (g3 >= 195) | ((g5 - g15) >= 20)


def only_screen_dots(base, top, strong):
    """裁切后窄于模板最小宽度时，不让暗网点中的孤立亮点激活整块先验。"""
    if not strong.any():
        return False
    low, high = np.minimum(base, top), np.maximum(base, top)
    if (high[strong] <= 195).any() or (low[strong] >= 95).any():
        return False
    return not (strong & non_halftone_light(high)).any()


def _matching_ink(a, b, region):
    # 深色核心允许对应到稍浅的抗锯齿边缘，新增/删除任一方向有残差就保留。
    a, b = (cv2.GaussianBlur(im, (3, 3), 0.8) for im in (a, b))
    kernel = np.ones((5, 5), np.uint8)
    for source, target in ((a, b), (b, a)):
        ink = region & (source < 100)
        if np.count_nonzero(ink) < 32 or np.any(ink & (cv2.erode(target, kernel) >= 155)):
            return False
    return True


def _same_island(a, b, region):
    smooth_a, smooth_b = (cv2.GaussianBlur(im, (0, 0), 1.3) for im in (a, b))
    u, v = smooth_a[region], smooth_b[region]
    if min(u.std(), v.std()) < 12 or np.corrcoef(u, v)[0, 1] < 0.95:
        return False
    return _matching_ink(a, b, region) and _matching_ink(255 - smooth_a, 255 - smooth_b, region)


@dataclass
class MaskReview:
    """每页单独持有证据，避免改变已注册的 mask.regions、mask.prune 插件调用约定。"""

    glyphs: np.ndarray | None = None
    strong: np.ndarray | None = None

    def protect(self, mask, text, plain, base, top, valid, radius):
        if self.glyphs is None or not self.glyphs.any() or not mask.any():
            return 0
        # 邻近碎片一同复核，整泡覆盖和越界延拓保持不变。
        candidate = mask & ~plain
        kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
        grouped = cv2.dilate(candidate.astype(np.uint8), kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
        removed = 0
        for i in range(1, count):
            x, y, w, h, area = map(int, stats[i])
            if area < 150 or area > mask.size // 4:
                continue
            sl = np.s_[y : y + h, x : x + w]
            region = candidate[sl] & (labels[sl] == i)
            size = int(region.sum())
            if size < 150 or not (region & self.glyphs[sl]).any() or not valid[sl].all():
                continue
            if (region & self.strong[sl]).sum() > size * 0.02:
                continue
            if not _same_island(base[sl], top[sl], region):
                continue
            if contrast_unchanged((y, y + h, x, x + w), base, top):
                mask[sl][region] = False
                text[sl][region] = False
                removed += size
        return removed
