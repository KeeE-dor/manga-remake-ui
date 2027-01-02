"""Deterministic top-to-base RANSAC, quality checks and inverse TPS."""
import numpy as np


def project(matrix, xy):
    points = xy @ matrix[:2, :2].T + matrix[:2, 2]
    divisor = xy @ matrix[2, :2] + matrix[2, 2]
    return points / np.where(abs(divisor) < 1e-12, np.nan, divisor)[..., None]


def _normalize(xy):
    center = xy.mean(axis=0)
    radius = np.linalg.norm(xy - center, axis=1).mean()
    if radius < 1e-12:
        return None, None
    scale = np.sqrt(2) / radius
    x, y = -scale * center
    return (xy - center) * scale, np.array([[scale, 0, x], [0, scale, y], [0, 0, 1]])


def fit(src, dst):
    if len(src) < 4 or not (np.isfinite(src).all() and np.isfinite(dst).all()):
        return None
    a, ta = _normalize(src)
    b, tb = _normalize(dst)
    if a is None or b is None:
        return None
    block = np.column_stack((a, np.ones(len(a))))
    rows = np.zeros((len(a), 2, 9))
    rows[:, 0, :3] = block
    rows[:, 1, 3:6] = block
    rows[:, :, 6:] = -b[..., None] * block[:, None]
    rows = rows.reshape(-1, 9)
    eigenvalues, vectors = np.linalg.eigh(rows.T @ rows)
    if eigenvalues[1] <= eigenvalues[-1] * np.finfo(float).eps * 9:
        return None
    h = np.linalg.solve(tb, vectors[:, 0].reshape(3, 3) @ ta)
    if abs(h[2, 2]) > 1e-12:
        h /= h[2, 2]
    return h if np.isfinite(h).all() and np.linalg.matrix_rank(h) == 3 else None


def _samples(n, iterations):
    state, mask = 0x5EEDCAFEBABE1234, (1 << 64) - 1
    for _ in range(iterations):
        indices = []
        while len(indices) < 4:
            state ^= (state << 13) & mask
            state ^= state >> 7
            state ^= (state << 17) & mask
            index = state % n
            if index not in indices:
                indices.append(index)
        yield indices


def ransac(src, dst, threshold, iterations=1000):
    best, model = np.empty(0, int), None
    if len(src) < 4:
        return model, best
    for ids in _samples(len(src), iterations):
        matrix = fit(src[ids], dst[ids])
        if matrix is None:
            continue
        err = project(matrix, src) - dst
        valid = np.flatnonzero((err * err).sum(axis=1) <= threshold**2)
        if valid.size > best.size:
            best, model = valid, matrix
    if best.size < 4:
        return None, best
    refit = fit(src[best], dst[best])
    return (model if refit is None else refit), best


def _basis(points, control):
    square = np.sum((points[:, None] - control)**2, axis=2)
    kernel = np.where(square > 1e-12, square * np.log(square + 1e-12), 0.)
    return np.column_stack((kernel, np.ones(len(points)), points))


def fit_tps(base, top):
    n = min(64, len(base))
    indices = np.floor(np.arange(n) * (len(base) / n)).astype(int)
    centers = base[indices]
    matrix = np.zeros((n + 3, n + 3))
    matrix[:n] = _basis(centers, centers)
    matrix[:n, :n] += np.eye(n) * 1e-3
    matrix[n:, :n] = matrix[:n, n:].T
    try:
        coeff = np.linalg.solve(matrix, np.vstack((top[indices], np.zeros((3, 2)))))
    except np.linalg.LinAlgError:
        return None
    return lambda points: _basis(points, centers) @ coeff


def grid_inverse(tps, shape, step=16):
    h, w = shape
    xs, ys = [np.minimum(np.arange(0, n + step, step), n - 1) for n in (w, h)]
    nodes = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    values = np.concatenate([tps(nodes[i:i+1024]) for i in range(0, len(nodes), 1024)])
    grid = values.reshape(len(ys), len(xs), 2)

    def interpolate(xy):
        safe = np.where(np.isfinite(xy), xy, 0.0)
        ix, iy = (safe // step).astype(int).transpose(2, 0, 1)
        ix = np.clip(ix, 0, len(xs) - 2)
        iy = np.clip(iy, 0, len(ys) - 2)
        a = ((safe[..., 0] - xs[ix]) / np.maximum(xs[ix+1] - xs[ix], 1))[..., None]
        b = ((safe[..., 1] - ys[iy]) / np.maximum(ys[iy+1] - ys[iy], 1))[..., None]
        upper = grid[iy, ix]*(1-a) + grid[iy, ix+1]*a
        lower = grid[iy+1, ix]*(1-a) + grid[iy+1, ix+1]*a
        return upper*(1-b) + lower*b
    return interpolate


def corners(shape):
    h, w = shape
    return np.array([[0., 0.], [w, 0.], [w, h], [0., h]])


def _signed_area(points):
    if len(points) < 3:
        return 0.
    x, y = np.asarray(points).T
    return float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) * .5


def _clip(poly, axis, edge, keep_below):
    if not len(poly):
        return []
    result = []
    prev = poly[-1]
    for point in poly:
        inside = point[axis] <= edge if keep_below else point[axis] >= edge
        was_inside = prev[axis] <= edge if keep_below else prev[axis] >= edge
        if inside != was_inside:
            delta = point[axis] - prev[axis]
            t = (edge - prev[axis]) / delta if abs(delta) >= 1e-12 else 0.
            result.append(prev + t * (point - prev))
        if inside:
            result.append(point)
        prev = point
    return result


def quality(src, dst, mapping, src_hw, dst_hw, limit, metrics):
    for points in (src, dst):
        low, high = np.linalg.eigvalsh(np.cov(points.T))
        if high <= 0 or low < .001 * high:
            return "degenerate_distribution"
    errors = np.sort(np.linalg.norm(mapping(src) - dst, axis=1))
    errors = errors[np.isfinite(errors)]
    if not errors.size:
        return "invalid_projection"
    metrics.update(median_px=float(np.median(errors)), p95_px=float(errors[int(.95*(len(errors)-1)+.5)]))
    if metrics["median_px"] > limit:
        return "high_reprojection_error"
    quad = mapping(corners(src_hw))
    if not np.isfinite(quad).all():
        return "invalid_projection"
    area = dst_hw[0] * dst_hw[1]
    ratio = _signed_area(quad) / area
    for axis, bound in enumerate(dst_hw[::-1]):
        quad = _clip(_clip(quad, axis, 0., False), axis, bound, True)
    overlap = abs(_signed_area(quad)) / area
    metrics.update(area_ratio=ratio, overlap=overlap)
    if not .2 <= ratio <= 5:
        return "flipped_or_extreme_scale"
    if overlap < .25:
        return "low_overlap"
    return None
