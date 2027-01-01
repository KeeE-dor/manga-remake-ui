"""Independent CTD probability and threshold checks without loading model weights."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from manga_remake.inference.ctd import predict_prob_map, _tiled


class Session:
    def __init__(self, levels):
        self.levels = iter(levels)
        self.calls = 0

    def get_inputs(self):
        return [SimpleNamespace(name="rgb")]

    def run(self, names, inputs):
        assert names == ["seg"] and inputs["rgb"].shape == (1, 3, 1024, 1024)
        self.calls += 1
        out = np.full((1, 1, 1024, 1024), next(self.levels), np.float32)
        return [out]


def test_restore_probability_crop_then_bilinear():
    grid = np.zeros((1, 1, 1024, 1024), np.float32)
    grid[0, 0, :512, :] = np.linspace(-0.1, 1.1, 1024)
    grid[0, 0, 512:, :] = 1
    session = Session([])
    session.run = lambda *_: [grid]
    actual = predict_prob_map(session, np.zeros((50, 100, 3), np.uint8), tiled_inference=False)
    clipped = np.clip(grid[0, 0, :512], 0, 1)
    ref = np.asarray(Image.fromarray((clipped * 255 + .5).astype(np.uint8)).resize(
        (100, 50), Image.Resampling.BILINEAR))
    np.testing.assert_array_equal(actual, ref)
    assert np.count_nonzero(actual >= 128) == 2500


@pytest.mark.parametrize("width", [112, 1856])
def test_legacy_disable_does_not_disable_fixed_tiling(width):
    session = Session([.5, .5, .5])
    image = np.zeros((64, width, 3), np.uint8)
    actual = predict_prob_map(session, image, small_text_enhancement=False,
                              tiled_inference=True, tile_size=64, tile_overlap=16)
    assert session.calls == (1 if width <= 1024 else 3)
    assert actual.shape == image.shape[:2] and (actual == 128).all()


def test_overlap_ramp_at_128_and_last_tile():
    session = Session([0, 1])
    actual = _tiled(session, np.zeros((64, 112, 3), np.uint8), tile_size=64, tile_overlap=16)
    expected = np.repeat([0, *range(15, 241, 15), 255], [48, *([1]*16), 48])
    assert session.calls == 2
    np.testing.assert_array_equal(actual, np.broadcast_to(expected, actual.shape))
    assert not (actual[:, :56] >= 128).any() and (actual[:, 56:] >= 128).all()


@pytest.mark.parametrize("tiled", [False, True])
def test_large_ctd_defaults_to_global_and_local(tiled):
    session = Session([.5, 0, 1])
    actual = predict_prob_map(session, np.zeros((384, 1856, 3), np.uint8), tiled_inference=tiled)
    assert session.calls == 3
    assert (actual[:, :832] == 128).all() and (actual[:, 1024:] == 255).all()
    assert (actual >= 128).all()


@pytest.mark.parametrize("shape", [(1, 2, 1024, 1024), (1, 0, 1024, 1024), (1, 1, 512, 512)])
def test_reject_malformed_ctd_channels(shape):
    session = Session([])
    session.run = lambda *_: [np.zeros(shape, np.float32)]
    with pytest.raises(ValueError, match="Invalid CTD"):
        predict_prob_map(session, np.zeros((12, 10, 3), np.uint8), tiled_inference=False)
