"""RGB resampling in (x,y) pixel coordinates. Sizes here are (height,width)."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
import os
import threading

import numpy as np

_DEFAULT_WARP_BLOCK_ROWS = 48
_DEFAULT_WARP_WORKERS = min(6, max(1, (os.cpu_count() or 1) // 2))
_HARD_MAX_WARP_WORKERS = max(8, _DEFAULT_WARP_WORKERS)
_PARALLEL_MIN_PIXELS = 262144
_WARP_POOL_LOCK = threading.Lock()
_WARP_POOLS: dict[int, ThreadPoolExecutor] = {}


def _coefficients(src, dst):
    ratio = src / dst
    scale = max(1., ratio)
    center = (np.arange(dst)[:, None] + .5) * ratio
    first = np.floor(center - 3 * scale).astype(int)
    indices = first + np.arange(2 * int(np.ceil(3 * scale)) + 1)
    x = (indices + .5 - center) / scale
    weights = np.where((indices >= 0) & (indices < src) & (abs(x) < 3),
                       np.sinc(x) * np.sinc(x / 3), 0.)
    weights /= weights.sum(axis=1, keepdims=True)
    peak = weights.max()
    bits = next((p for p in range(22) if peak * (2 << p) + .5 >= 32768), 21)
    fixed = np.sign(weights) * np.floor(abs(weights) * (1 << bits) + .5)
    return indices.clip(0, src - 1), fixed.astype(np.int32), bits


def _resize_axis(rgb, size):
    if len(rgb) == size:
        return rgb
    ix, coeff, bits = _coefficients(len(rgb), size)
    out = np.empty((size, *rgb.shape[1:]), np.uint8)
    # fast_image_resize uses a signed integer convolution and clips between passes.
    for i in range(0, size, 32):
        rows = slice(i, i + 32)
        acc = np.einsum("ij,ijwc->iwc", coeff[rows], rgb[ix[rows]], dtype=np.int32)
        out[rows] = ((acc + (1 << (bits - 1))) >> bits).clip(0, 255)
    return out


def resize(rgb, shape):
    vertical = _resize_axis(rgb, shape[0])
    return np.ascontiguousarray(_resize_axis(vertical.swapaxes(0, 1), shape[1]).swapaxes(0, 1))


def direct_resize(rgb, shape):
    h, w = shape
    dims = np.array(rgb.shape[:2], np.float32)
    factor = np.min(np.array(shape, np.float32) / dims)
    th, tw = np.maximum(1, np.floor(dims * factor + .5).astype(int))
    out = np.full((h, w, 3), 255, np.uint8)
    y, x = (h - th) // 2, (w - tw) // 2
    out[y:y+th, x:x+tw] = resize(rgb, (th, tw))
    return out


class _SampleWorkspace:
    """Reusable per-strip buffers to avoid repeated float64 allocations."""

    def __init__(self, capacity: int = 0):
        self.capacity = 0
        self.flat_idx = np.empty(0, dtype=np.intp)
        self.pix_u8 = np.empty((0, 3), dtype=np.uint8)
        self.term_f64 = np.empty((0, 3), dtype=np.float64)
        self.row_f64 = np.empty((0, 3), dtype=np.float64)
        self.acc_f64 = np.empty((0, 3), dtype=np.float64)
        if capacity > 0:
            self.ensure(capacity)

    def ensure(self, n: int):
        if n > self.capacity:
            self.capacity = n
            self.flat_idx = np.empty(n, dtype=np.intp)
            self.pix_u8 = np.empty((n, 3), dtype=np.uint8)
            self.term_f64 = np.empty((n, 3), dtype=np.float64)
            self.row_f64 = np.empty((n, 3), dtype=np.float64)
            self.acc_f64 = np.empty((n, 3), dtype=np.float64)
        return (
            self.flat_idx[:n],
            self.pix_u8[:n],
            self.term_f64[:n],
            self.row_f64[:n],
            self.acc_f64[:n],
        )


class _ThreadWarpState(threading.local):
    def __init__(self):
        self.workspace = _SampleWorkspace()


_THREAD_WARP_STATE = _ThreadWarpState()


def _cubic_axis(coords, size):
    start = np.floor(coords).astype(int)
    frac = (coords - start)[..., None]
    f2, f3 = frac**2, frac**3
    weights = (-.5*frac + f2 - .5*f3, 1 - 2.5*f2 + 1.5*f3,
               .5*frac + 2*f2 - 1.5*f3, -.5*f2 + .5*f3)
    return [((start + i - 1).clip(0, size - 1), w) for i, w in enumerate(weights)]


def _cubic_axis_flat(coords, size, stride=1):
    start = np.floor(coords).astype(np.intp)
    frac = (coords - start)[:, None]
    f2, f3 = frac**2, frac**3
    weights = (
        -.5 * frac + f2 - .5 * f3,
        1 - 2.5 * f2 + 1.5 * f3,
        .5 * frac + 2 * f2 - 1.5 * f3,
        -.5 * f2 + .5 * f3,
    )
    hi = size - 1
    if stride == 1:
        return [((start + i - 1).clip(0, hi), w) for i, w in enumerate(weights)]
    return [((start + i - 1).clip(0, hi) * stride, w) for i, w in enumerate(weights)]


def _accumulate_cubic(flat, xs, ys, workspace):
    n = xs[0][0].size
    flat_idx, pix_u8, term_f64, row_f64, acc_f64 = workspace.ensure(n)
    pix_buf = pix_u8 if flat.dtype == np.uint8 else np.empty((n, 3), dtype=flat.dtype)
    ix0, wx0 = xs[0]
    x_rest = xs[1:]
    for j, (y_off, wy) in enumerate(ys):
        np.add(y_off, ix0, out=flat_idx)
        np.take(flat, flat_idx, axis=0, out=pix_buf)
        np.multiply(pix_buf, wx0, out=row_f64)
        for ix, wx in x_rest:
            np.add(y_off, ix, out=flat_idx)
            np.take(flat, flat_idx, axis=0, out=pix_buf)
            np.multiply(pix_buf, wx, out=term_f64)
            np.add(row_f64, term_f64, out=row_f64)
        np.multiply(row_f64, wy, out=row_f64)
        if j == 0:
            np.copyto(acc_f64, row_f64)
        else:
            np.add(acc_f64, row_f64, out=acc_f64)
    np.add(acc_f64, 0.5, out=acc_f64)
    np.floor(acc_f64, out=acc_f64)
    np.clip(acc_f64, 0.0, 255.0, out=acc_f64)
    return acc_f64


def _fill_array(out, fill, mask=None):
    if isinstance(fill, (int, np.integer)) and 0 <= fill <= 255:
        value = np.uint8(fill)
        if mask is None:
            out.fill(value)
        else:
            np.copyto(out, value, where=mask)
        return
    src = np.broadcast_to(fill, out.shape)
    if mask is None:
        np.copyto(out, src, casting="unsafe")
    else:
        np.copyto(out, src, where=mask, casting="unsafe")


def _sample_into(flat, h, w, xy, fill, out, workspace):
    if out.size == 0:
        return out
    x = xy[..., 0]
    y = xy[..., 1]
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    if not inside.any():
        _fill_array(out, fill)
        return out
    all_inside = bool(inside.all())
    inside_flat = inside.reshape(-1)
    x_flat = x.reshape(-1)
    y_flat = y.reshape(-1)
    if all_inside and x_flat.dtype == np.float64 and y_flat.dtype == np.float64:
        xc, yc = x_flat, y_flat
    else:
        xc = np.where(inside_flat, x_flat, 0.)
        yc = np.where(inside_flat, y_flat, 0.)
    xs = _cubic_axis_flat(xc, w, stride=1)
    ys = _cubic_axis_flat(yc, h, stride=w)
    acc_f64 = _accumulate_cubic(flat, xs, ys, workspace)
    np.copyto(out.reshape(-1, 3), acc_f64, casting="unsafe")
    if not all_inside:
        _fill_array(out, fill, ~inside[..., None])
    return out


def sample(rgb, xy, fill=255):
    xy_arr = np.asarray(xy)
    h, w = rgb.shape[:2]
    out = np.empty((*xy_arr.shape[:-1], 3), np.uint8)
    if out.size == 0:
        return out
    flat = np.ascontiguousarray(rgb).reshape(-1, 3)
    return _sample_into(flat, h, w, xy_arr, fill, out, _SampleWorkspace())


def _get_warp_pool(workers: int) -> ThreadPoolExecutor:
    with _WARP_POOL_LOCK:
        pool = _WARP_POOLS.get(workers)
        if pool is None:
            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="align-warp")
            _WARP_POOLS[workers] = pool
        return pool


def _mapped_strip(rows, width, inverse):
    # Callbacks may mutate or retain the grid. Give every call an independent strip.
    xy = np.empty((rows.stop - rows.start, width, 2), dtype=np.intp)
    xy[..., 0] = np.arange(width)
    xy[..., 1] = np.arange(rows.start, rows.stop)[:, None]
    return inverse(xy)


def _warp_strip(flat, src_h, src_w, coords, rows, fill, out):
    strip_fill = 255 if fill is None else fill[rows]
    _sample_into(flat, src_h, src_w, coords, strip_fill, out[rows], _THREAD_WARP_STATE.workspace)


def _warp_blocks(rgb, shape, inverse, fill=None, *,
                 block_rows=_DEFAULT_WARP_BLOCK_ROWS, workers=None):
    h, w = shape
    out = np.empty((h, w, 3), np.uint8)
    if h == 0 or w == 0:
        return out
    src_h, src_w = rgb.shape[:2]
    flat = np.ascontiguousarray(rgb).reshape(-1, 3)
    step = max(1, int(block_rows))
    strips = [slice(y, min(y + step, h)) for y in range(0, h, step)]
    req_workers = _DEFAULT_WARP_WORKERS if workers is None else int(workers)
    use_parallel = req_workers > 1 and len(strips) >= 2 and h * w >= _PARALLEL_MIN_PIXELS
    if not use_parallel:
        workspace = _SampleWorkspace()
        for rows in strips:
            coords = _mapped_strip(rows, w, inverse)
            strip_fill = 255 if fill is None else fill[rows]
            _sample_into(flat, src_h, src_w, coords, strip_fill, out[rows], workspace)
        return out

    pool_workers = min(req_workers, len(strips), _HARD_MAX_WARP_WORKERS)
    pool = _get_warp_pool(pool_workers)
    pending = deque()
    try:
        for rows in strips:
            if len(pending) == pool_workers:
                pending.popleft().result()
            # Keep callback order and snapshot results before a callback reuses its output.
            coords = _mapped_strip(rows, w, inverse).copy()
            pending.append(pool.submit(_warp_strip, flat, src_h, src_w, coords, rows, fill, out))
        for future in pending:
            future.result()
    finally:
        wait(pending)
    return out


def warp(rgb, shape, inverse, fill=None):
    return _warp_blocks(rgb, shape, inverse, fill)
