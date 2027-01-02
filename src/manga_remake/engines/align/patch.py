"""Two-resolution patch verification used by the legacy render stage."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .geometry import corners, project, ransac
from .sampling import warp

_MAX_COST = 225 * 35
_PRUNE_MIN_CANDIDATES = 256
_COL_OFFS = np.arange(15, dtype=np.intp)[None, :]
_GROUP_ROWS = np.arange(3, dtype=np.intp)[:, None]


def gray(rgb):
    return ((rgb @ np.array([2126, 7152, 722], np.int32)) // 10000).astype(np.uint8)


def _bounds(size):
    n = max(1, size // 4)
    scale = np.float32(size / n)
    start = np.arange(n, dtype=np.float32) * scale
    return np.ceil(start).astype(int), np.minimum(size, np.ceil(start + scale).astype(int))


def thumbnail(image):
    y0, y1 = _bounds(image.shape[0])
    x0, x1 = _bounds(image.shape[1])
    summed = cv2.integral(image, sdepth=cv2.CV_64F)
    strips = summed[y1] - summed[y0]
    counts = (y1 - y0)[:, None] * (x1 - x0)
    return ((strips[:, x1] - strips[:, x0] + counts // 2) // counts).astype(np.int16)


def centered_mae(a, b):
    x, y = a-a.mean(), b-b.mean()
    if abs(x).mean() < 1 and abs(y).mean() < 1:
        return float(abs(a.mean() - b.mean()))
    return float(abs(x - y).mean())


class _CoarseSearchIndex:
    """Precomputed exact integer lookup tables for 15x15 step=1 patch search."""

    def __init__(self, image):
        img = np.ascontiguousarray(image, dtype=np.int16)
        hs, ws = img.shape
        self.img = img
        self.img_flat = img.ravel()
        self.width = ws
        h_pref = np.zeros((hs, ws + 1), dtype=np.int64)
        np.cumsum(img, axis=1, dtype=np.int64, out=h_pref[:, 1:])
        h_diff = h_pref[:, 15:] - h_pref[:, :-15]
        del h_pref
        self.row_sum_15 = h_diff.astype(np.int32)
        del h_diff
        v_pref = np.zeros((hs + 1, ws), dtype=np.int64)
        np.cumsum(img, axis=0, dtype=np.int64, out=v_pref[1:, :])
        v_diff = v_pref[15:, :] - v_pref[:-15, :]
        del v_pref
        self.col_sum_15 = v_diff.astype(np.int32)
        del v_diff
        r_pref = np.zeros((hs + 1, self.row_sum_15.shape[1]), dtype=np.int64)
        np.cumsum(self.row_sum_15, axis=0, dtype=np.int64, out=r_pref[1:, :])
        r_diff = r_pref[15:, :] - r_pref[:-15, :]
        del r_pref
        r_diff //= 225
        self.mean_map = r_diff.astype(np.int16)
        del r_diff
        self.group_offs = tuple(
            ((3 * g + _GROUP_ROWS) * ws + _COL_OFFS).ravel() for g in range(5)
        )


class _SearchScratch:
    """Reusable per-thread scratch buffers for lower-bound evaluation."""

    def __init__(self):
        self.shape = None
        self.lb_row = None
        self.lb_col = None
        self.tmp = None
        self.m15 = None
        self.idx_arange = None

    def ensure(self, side_y, side_x):
        shape = (side_y, side_x)
        if self.shape != shape:
            self.shape = shape
            self.lb_row = np.empty(shape, dtype=np.int32)
            self.lb_col = np.empty(shape, dtype=np.int32)
            self.tmp = np.empty(shape, dtype=np.int32)
            self.m15 = np.empty(shape, dtype=np.int32)
            self.idx_arange = np.arange(side_y * side_x, dtype=np.intp)
        return self.lb_row, self.lb_col, self.tmp, self.m15, self.idx_arange


def _prepare_ref(a, x, y, step):
    edge = step * 7
    ref = a[y - edge : y + edge + 1 : step, x - edge : x + edge + 1 : step].astype(np.int16)
    if not 14 <= np.count_nonzero(ref < 110) <= 200:
        return None
    ref -= ref.sum() // 225
    return ref


def _compute_lower_bound(index, ref_c, y0, x0, side_y, side_x, means, lb_row, lb_col, tmp, m15):
    np.copyto(m15, means)
    m15 *= 15
    ref_row = ref_c.sum(axis=1, dtype=np.int32)
    row_sum = index.row_sum_15
    lb_row.fill(0)
    for r in range(15):
        np.subtract(row_sum[y0 + r : y0 + r + side_y, x0 : x0 + side_x], m15, out=tmp)
        tmp -= int(ref_row[r])
        np.abs(tmp, out=tmp)
        lb_row += tmp
    if int(lb_row.min()) >= _MAX_COST:
        return None
    ref_col = ref_c.sum(axis=0, dtype=np.int32)
    col_sum = index.col_sum_15
    lb_col.fill(0)
    for c in range(15):
        np.subtract(col_sum[y0 : y0 + side_y, x0 + c : x0 + c + side_x], m15, out=tmp)
        tmp -= int(ref_col[c])
        np.abs(tmp, out=tmp)
        lb_col += tmp
    np.maximum(lb_row, lb_col, out=lb_row)
    return lb_row


def _eval_candidates(index, ref_groups, y0, x0, side_x, means_flat, cand_idx, best_cost, best_idx, chunk_size):
    img_flat = index.img_flat
    width = index.width
    group_offs = index.group_offs
    step = max(1, int(chunk_size))
    for start in range(0, len(cand_idx), step):
        ck = cand_idx[start : start + step]
        cy = ck // side_x
        cx = ck - cy * side_x
        base_off = (y0 + cy) * width + (x0 + cx)
        c_means = means_flat[ck]
        partial = np.zeros(len(ck), dtype=np.int32)
        for g in range(5):
            vals = img_flat[base_off[:, None] + group_offs[g]]
            vals -= c_means[:, None]
            vals -= ref_groups[g]
            np.abs(vals, out=vals)
            partial += vals.sum(axis=1, dtype=np.int32)
            alive = (partial < best_cost) | ((partial == best_cost) & (ck < best_idx))
            if not alive.any():
                ck = ck[:0]
                break
            if not alive.all():
                ck, base_off, c_means, partial = ck[alive], base_off[alive], c_means[alive], partial[alive]
        if len(ck):
            pos = int(partial.argmin())
            cand_cost = int(partial[pos])
            cand_k = int(ck[pos])
            if cand_cost < best_cost or (cand_cost == best_cost and cand_k < best_idx):
                best_cost, best_idx = cand_cost, cand_k
    return best_cost, best_idx


def _search_indexed(index, ref_c, y0, x0, side_y, side_x, dx, dy, radius, chunk_size, scratch):
    if side_y <= 0 or side_x <= 0:
        return None
    if scratch is None:
        scratch = _SearchScratch()
    lb_row, lb_col, tmp, m15, idx_arange = scratch.ensure(side_y, side_x)
    means = index.mean_map[y0 : y0 + side_y, x0 : x0 + side_x]
    lb = _compute_lower_bound(index, ref_c, y0, x0, side_y, side_x, means, lb_row, lb_col, tmp, m15)
    if lb is None:
        return None
    lb_flat = lb.ravel()
    k0 = int(lb_flat.argmin())
    if int(lb_flat[k0]) >= _MAX_COST:
        return None
    iy0, ix0 = divmod(k0, side_x)
    patch0 = index.img[y0 + iy0 : y0 + iy0 + 15, x0 + ix0 : x0 + ix0 + 15]
    cost0 = int(np.abs((patch0 - means[iy0, ix0]) - ref_c).sum(dtype=np.int32))
    total = side_y * side_x
    best_cost, best_idx = (cost0, k0) if cost0 < _MAX_COST else (_MAX_COST, total)
    keep = (lb_flat < best_cost) | ((lb_flat == best_cost) & (idx_arange < best_idx))
    keep[k0] = False
    cand_idx = np.flatnonzero(keep)
    if len(cand_idx):
        means_flat = means.reshape(-1)
        best_cost, best_idx = _eval_candidates(
            index, ref_c.reshape(5, 45), y0, x0, side_x, means_flat, cand_idx, best_cost, best_idx, chunk_size
        )
    if best_cost >= _MAX_COST:
        return None
    iy, ix = divmod(best_idx, side_x)
    return dx + ix - radius, dy + iy - radius


def _search_direct(ref_c, region, dx, dy, radius, step, chunk_size):
    win_size = step * 14 + 1
    if region.shape[0] < win_size or region.shape[1] < win_size:
        return None
    windows = np.lib.stride_tricks.sliding_window_view(region, (win_size, win_size))
    side_y, side_x = windows.shape[:2]
    total = side_y * side_x
    flat = windows.reshape(total, win_size, win_size)
    best_cost, best_idx = _MAX_COST, total
    batch = max(1, int(chunk_size))
    for start in range(0, total, batch):
        data = flat[start : start + batch, ::step, ::step].astype(np.int16)
        data -= data.sum((1, 2), dtype=np.int32, keepdims=True) // 225
        data -= ref_c
        np.abs(data, out=data)
        costs = data.sum((1, 2), dtype=np.int32)
        pos = int(costs.argmin())
        cand_cost = int(costs[pos])
        if cand_cost < best_cost:
            best_cost, best_idx = cand_cost, start + pos
    if best_cost >= _MAX_COST:
        return None
    iy, ix = divmod(best_idx, side_x)
    return dx + ix - radius, dy + iy - radius


def _search_with_index(a, index, x, y, dx, dy, radius, *, chunk_size=512, use_pruning=True, scratch=None):
    ref = _prepare_ref(a, x, y, 1)
    if ref is None:
        return None
    ext = 7 + radius
    y0, x0 = y + dy - ext, x + dx - ext
    if y0 < 0 or x0 < 0:
        region = index.img[y0 : y + dy + ext + 1, x0 : x + dx + ext + 1]
        return _search_direct(ref, region, dx, dy, radius, 1, chunk_size)
    y1 = min(index.img.shape[0], y + dy + ext + 1)
    x1 = min(index.img.shape[1], x + dx + ext + 1)
    side_y, side_x = y1 - y0 - 14, x1 - x0 - 14
    if not use_pruning or side_y * side_x < _PRUNE_MIN_CANDIDATES:
        return _search_direct(ref, index.img[y0:y1, x0:x1], dx, dy, radius, 1, chunk_size)
    return _search_indexed(index, ref, y0, x0, side_y, side_x, dx, dy, radius, chunk_size, scratch)


def _search(a, b, x, y, dx, dy, radius, step, *, chunk_size=512, use_pruning=True):
    ref = _prepare_ref(a, x, y, step)
    if ref is None:
        return None
    ext = step * 7 + radius
    region = b[y + dy - ext : y + dy + ext + 1, x + dx - ext : x + dx + ext + 1]
    if step == 1 and use_pruning:
        side_y, side_x = region.shape[0] - 14, region.shape[1] - 14
        if side_y > 0 and side_x > 0 and side_y * side_x >= _PRUNE_MIN_CANDIDATES:
            local_index = _CoarseSearchIndex(region)
            return _search_indexed(local_index, ref, 0, 0, side_y, side_x, dx, dy, radius, chunk_size, None)
    return _search_direct(ref, region, dx, dy, radius, step, chunk_size)


def _match_anchor(i, a, b, sa, sb, radius, margin, index, chunk_size, use_pruning, scratch):
    x = margin + (sa.shape[1] - 2 * margin) * (i % 12) // 11
    y = margin + (sa.shape[0] - 2 * margin) * (i // 12) // 11
    if index is not None:
        offset = _search_with_index(
            sa, index, x, y, 0, 0, radius, chunk_size=chunk_size, use_pruning=use_pruning, scratch=scratch
        )
    else:
        offset = _search(sa, sb, x, y, 0, 0, radius, 1, chunk_size=chunk_size, use_pruning=use_pruning)
    if offset is None:
        return None
    fx, fy = 4 * x, 4 * y
    fine = _search(a, b, fx, fy, 4 * offset[0], 4 * offset[1], 4, 3, chunk_size=chunk_size, use_pruning=False)
    if fine is None:
        return None
    return (fx + fine[0], fy + fine[1]), (fx, fy)


def _matches(a, b, sa, sb, radius, *, chunk_size=512, use_pruning=True, workers=1):
    margin = radius + 9
    use_index = (
        use_pruning
        and sb.shape[0] >= 15
        and sb.shape[1] >= 15
        and (2 * radius + 1) ** 2 >= _PRUNE_MIN_CANDIDATES
    )
    index = _CoarseSearchIndex(sb) if use_index else None
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(
                pool.map(
                    lambda i: _match_anchor(
                        i, a, b, sa, sb, radius, margin, index, chunk_size, use_pruning, None
                    ),
                    range(144),
                )
            )
        for item in results:
            if item is not None:
                yield item
        return
    scratch = _SearchScratch()
    for i in range(144):
        item = _match_anchor(i, a, b, sa, sb, radius, margin, index, chunk_size, use_pruning, scratch)
        if item is not None:
            yield item


def _estimate(points, shape, radius, metrics):
    metrics["patch_matches"] = len(points)
    if len(points) < 12:
        return None
    src, dst = np.asarray(points, float).transpose(1, 0, 2)
    matrix, ids = ransac(src, dst, np.clip(min(shape)*.0035, 2.5, 7.5), 256)
    metrics["patch_inliers"] = len(ids)
    if matrix is None or len(ids) < 12 or (len(ids) < 16 and len(ids)*2 < len(points)):
        return None
    quadrants = dst[ids] > np.array(shape[::-1]) / 2
    if len(np.unique(quadrants, axis=0)) < 3:
        return None
    edge = corners(shape)
    delta = abs(project(matrix, edge) - edge).max()
    if not .6 <= delta <= 5 * radius or np.linalg.matrix_rank(matrix) < 3:
        return None
    try:
        return np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return None


def _error(a, b):
    return int(abs((a-int(a.mean())) - (b-int(b.mean()))).sum())


def register(base, top, metrics):
    shape = base.shape[:2]
    if min(shape) < 400 or top.shape != base.shape:
        return None
    a, b = gray(base), gray(top)
    sa, sb = thumbnail(a), thumbnail(b)
    radius = min(56, max(5, min(shape)//42))
    points = list(_matches(a, b, sa, sb, radius))
    inverse = _estimate(points, shape, radius, metrics)
    if inverse is None:
        return None
    corrected = warp(top, shape, lambda xy: project(inverse, xy), fill=base)
    before = _error(sa, sb)
    after = _error(sa, thumbnail(gray(corrected)))
    metrics.update(patch_mae_before=before/sa.size, patch_mae_after=after/sa.size)
    return corrected if after * 100 < before * 97 else None
