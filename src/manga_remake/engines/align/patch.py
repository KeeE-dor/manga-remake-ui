"""Two-resolution patch verification used by the legacy render stage."""
import cv2
import numpy as np

from .geometry import corners, project, ransac
from .sampling import warp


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


def _search(a, b, x, y, dx, dy, radius, step):
    edge = step * 7
    ref = a[y-edge:y+edge+1:step, x-edge:x+edge+1:step].astype(np.int16)
    if not 14 <= np.count_nonzero(ref < 110) <= 200:
        return None
    ref -= ref.sum() // 225
    ext = edge + radius
    region = b[y+dy-ext:y+dy+ext+1, x+dx-ext:x+dx+ext+1]
    windows = np.lib.stride_tricks.sliding_window_view(region, (edge*2+1,)*2)
    data = windows[:, :, ::step, ::step].astype(np.int16)
    data -= data.sum((2, 3), dtype=np.int32, keepdims=True) // 225
    costs = abs(data - ref).sum((2, 3), dtype=np.int32)
    iy, ix = np.unravel_index(costs.argmin(), costs.shape)
    if costs[iy, ix] >= 225 * 35:
        return None
    return dx+ix-radius, dy+iy-radius


def _matches(a, b, sa, sb, radius):
    margin = radius + 9
    for i in range(144):
        x = margin + (sa.shape[1]-2*margin)*(i % 12)//11
        y = margin + (sa.shape[0]-2*margin)*(i // 12)//11
        offset = _search(sa, sb, x, y, 0, 0, radius, 1)
        if offset is None:
            continue
        x, y = 4*x, 4*y
        fine = _search(a, b, x, y, 4*offset[0], 4*offset[1], 4, 3)
        if fine is not None:
            yield (x+fine[0], y+fine[1]), (x, y)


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
    return np.linalg.inv(matrix)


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
