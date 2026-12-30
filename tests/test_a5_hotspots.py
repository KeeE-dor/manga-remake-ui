"""A5 equivalence against the original dense operations."""
import cv2
import numpy as np
from PIL import Image
import pytest

from manga_remake.engines.blend import blend_soft_alpha
from manga_remake.inference.preprocess import preprocess_ctd_1024_rgb
from manga_remake.layout.geometry import _mask_bbox, grow, select_connected


@pytest.mark.parametrize("radius", [1, 10, 23, 24, 25, 28, 35, 42, 49, 56, 63, 70, 77, 84])
def test_grow_preserves_exact_ellipse_and_clipped_edges(radius):
    mask = np.zeros((321, 401), bool)
    mask[160, 200] = True
    mask[0, 0] = mask[-1, -1] = mask[7, -1] = mask[-1, 2] = True
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    for src in (mask, mask[::-1, ::2], mask[:5, :9], ~mask):
        expected = cv2.dilate(src.astype(np.uint8), kernel) > 0
        np.testing.assert_array_equal(grow(src, radius), expected, strict=True)


@pytest.mark.parametrize("connectivity", [4, 8])
def test_connected_across_page_and_bbox(connectivity):
    rng = np.random.default_rng(17)
    page = rng.random((300, 400)) > 0.74
    page[99:101, :] = True
    page[101:, 200] = True
    for src in (page, page[::-2, ::-1], ~page, np.zeros_like(page)):
        ys, xs = np.where(src)
        bbox = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) if ys.size else None
        assert _mask_bbox(src) == bbox
        seed = rng.random(src.shape) > 0.97
        _, labels = cv2.connectedComponents(src.astype(np.uint8), connectivity=connectivity)
        expected = np.isin(labels, np.unique(labels[src & seed]))
        np.testing.assert_array_equal(select_connected(src, seed, connectivity), expected, strict=True)


def test_ctd_input_identical_for_strided_tiles_resize_and_padding():
    ramp = np.arange(32 * 64 * 3, dtype=np.uint8).reshape(32, 64, 3)
    batch = (ramp[:, 8:40], ramp[::-1, ::-2], ramp, ramp[:13, :9])
    result, meta = preprocess_ctd_1024_rgb(batch, target_size=32)
    assert meta == [(32, 32, 32, 32)] * 2 + [(32, 64, 16, 32), (13, 9, 32, 22)]
    for rgb, tensor, (_, _, h, w) in zip(batch, result, meta, strict=True):
        ref = np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR))
        expected = np.zeros_like(tensor)
        expected[:, :h, :w] = (ref.astype(np.float32) / 255.0).transpose(2, 0, 1)
        np.testing.assert_array_equal(tensor, expected, strict=True)


@pytest.mark.parametrize("partial", [0, 1, 127, 254, 255])
def test_binary_and_single_soft_pixel_keep_exact_rounding_and_ownership(partial):
    rng = np.random.default_rng(5)
    base = rng.integers(256, size=(310, 300, 3), dtype=np.uint8)
    top = base[::-1, ::-2].copy()
    mask = rng.choice(np.array([0, 255], np.uint8), size=(300, 160))
    mask[256, 149] = partial
    expected = base.copy()
    alpha = mask[:, :150, None].astype(np.uint16)
    expected[:300, :150] = (base[:300, :150] * (255 - alpha) + top[:300] * alpha + 127) // 255
    result = blend_soft_alpha(base, top, mask)
    base.fill(0)
    top.fill(0)
    mask.fill(0)
    np.testing.assert_array_equal(result, expected, strict=True)
