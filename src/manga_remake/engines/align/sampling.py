"""RGB resampling in (x,y) pixel coordinates. Sizes here are (height,width)."""
import numpy as np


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


def _cubic_axis(coords, size):
    start = np.floor(coords).astype(int)
    frac = (coords - start)[..., None]
    f2, f3 = frac**2, frac**3
    weights = (-.5*frac + f2 - .5*f3, 1 - 2.5*f2 + 1.5*f3,
               .5*frac + 2*f2 - 1.5*f3, -.5*f2 + .5*f3)
    return [((start + i - 1).clip(0, size - 1), w) for i, w in enumerate(weights)]


def sample(rgb, xy, fill=255):
    h, w = rgb.shape[:2]
    x, y = xy[..., 0], xy[..., 1]
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    xs = _cubic_axis(np.where(inside, x, 0.), w)
    ys = _cubic_axis(np.where(inside, y, 0.), h)
    acc = np.zeros((*inside.shape, 3), float)
    for iy, wy in ys:
        acc += wy * sum(rgb[iy, ix] * wx for ix, wx in xs)
    return np.where(inside[..., None], np.floor(acc + .5).clip(0, 255), fill).astype(np.uint8)


def warp(rgb, shape, inverse, fill=None):
    h, w = shape
    out = np.empty((h, w, 3), np.uint8)
    for y in range(0, h, 48):
        rows = slice(y, min(y + 48, h))
        xy = np.stack(np.meshgrid(np.arange(w), np.arange(y, rows.stop)), -1)
        out[rows] = sample(rgb, inverse(xy), 255 if fill is None else fill[rows])
    return out
