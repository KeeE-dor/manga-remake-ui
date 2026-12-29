"""Kornia keypoints in original image coordinates."""
import cv2
import numpy as np

from ...inference.preprocess import preprocess_xfeat_rgb
from .sampling import resize


def _descriptors(grid, x, y):
    h, w = grid.shape[:2]
    fx = np.clip((x.astype(np.float32) + .5) / 8 - .5, 0, w - 1.0001)
    fy = np.clip((y.astype(np.float32) + .5) / 8 - .5, 0, h - 1.0001)
    ix, iy = fx.astype(int), fy.astype(int)
    a, b = (fx - ix)[:, None].astype(np.float32), (fy - iy)[:, None].astype(np.float32)
    upper = (1-a)*grid[iy, ix] + a*grid[iy, ix+1]
    lower = (1-a)*grid[iy+1, ix] + a*grid[iy+1, ix+1]
    return (1-b)*upper + b*lower


def decode(outputs, shape):
    heat = outputs["heatmap"][0, 0]
    rel = outputs["reliability"][0, 0]
    h, w = heat.shape
    if heat.shape != rel.shape:
        rel = rel.repeat(8, 0).repeat(8, 1)[:h, :w]
    score = heat * rel
    peaks = (heat > .05) & np.isfinite(score) & (score > .0001)
    peaks &= heat == cv2.dilate(heat, np.ones((5, 5), np.uint8))
    peaks[:4] = peaks[-4:] = False
    peaks[:, :4] = peaks[:, -4:] = False
    y, x = np.nonzero(peaks)
    order = np.argsort(-score[y, x], kind="stable")[:1024]
    y, x = y[order], x[order]
    grid = outputs["descriptors"][0].transpose(1, 2, 0)
    desc = _descriptors(grid, x, y)
    norm = np.linalg.norm(desc, axis=1)
    ok = np.isfinite(norm) & (norm > 1e-6)
    return np.column_stack((x * shape[1] / w, y * shape[0] / h))[ok], desc[ok] / norm[ok, None]


def extract(manager, rgb, token):
    dims = np.array(rgb.shape[:2], np.float32)
    scale = min(np.float32(1024) / dims.max(), 1.)
    shape = np.maximum(32, np.floor(dims * scale / 32 + .5).astype(int) * 32)
    tensor = preprocess_xfeat_rgb([resize(rgb, shape)])
    outputs = manager.run_batch("xfeat_backbone.onnx", tensor, cancel_token=token)
    return decode(outputs, rgb.shape[:2])


def mutual(top, base):
    if not len(top) or not len(base):
        return np.empty((0, 2), int)
    distance, index = cv2.batchDistance(top, base, cv2.CV_32F, normType=cv2.NORM_L2, K=min(2, len(base)))
    _, reverse = cv2.batchDistance(base, top, cv2.CV_32F, normType=cv2.NORM_L2, K=1)
    ok = reverse[index[:, 0], 0] == np.arange(len(top))
    if len(base) > 1:
        ok &= distance[:, 0] <= .8 * distance[:, 1]
    return np.column_stack((np.flatnonzero(ok), index[ok, 0]))
