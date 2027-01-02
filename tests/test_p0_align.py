import numpy as np

from manga_remake.engines.align.geometry import fit, grid_inverse, project
from manga_remake.layout.align import _build_nonrigid_maps, _fit_smooth_residual_field


def test_masked_residual_does_not_contaminate_neighbors():
    y, x = np.indices((48, 48), dtype=float)
    x += 1
    x[24, 24] = np.nan
    rx, ry, p90 = _fit_smooth_residual_field(
        x, y, np.eye(3), np.isfinite(x), np.ones_like(x), 48, 48, 48, 48, "smooth", 1
    )
    np.testing.assert_allclose(rx, 1., atol=1e-4)
    np.testing.assert_allclose(ry, 0.)
    assert p90 == 1.


def test_projective_horizon_preserves_valid_coordinates_on_both_sides():
    matrix = np.array([[1., 0., 0.], [0., 1., 0.], [1., 0., -2.]])
    residual = np.zeros((3, 5), np.float32)
    mx, my = _build_nonrigid_maps(matrix, residual, residual, 5, 3)
    y, x = np.indices((3, 5))
    expected = project(matrix, np.stack((x, y), axis=-1))
    np.testing.assert_allclose(np.stack((mx, my), axis=-1), expected, equal_nan=True)


def test_projective_near_zero_denominator_masks_nan():
    a = np.float32(2.5e-6)
    c = np.nextafter(np.float32(-2) * a, np.float32(0))
    matrix = np.array([[1., 0., 0.], [0., 1., 0.], [float(a), 0., float(c)]])
    residual = np.zeros((3, 5), np.float32)
    mx, my = _build_nonrigid_maps(matrix, residual, residual, 5, 3)
    assert np.isnan(mx[0, 2]) and np.isnan(my[0, 2])
    y, x = np.indices((3, 5))
    expected = project(matrix, np.stack((x, y), axis=-1))
    np.testing.assert_allclose(np.stack((mx, my), axis=-1), expected, rtol=1e-5, equal_nan=True)


def test_homography_fit_rejects_degenerate_data_and_preserves_translation():
    points = np.array([[0., 0.], [16., 0.], [0., 8.], [16., 8.]])
    translated = points + [-3, 2]
    np.testing.assert_allclose(project(fit(points, translated), points), translated)
    assert fit(points, np.zeros_like(points)) is None
    assert fit(points, np.column_stack((points[:, 0], points[:, 0]))) is None
    points[0, 0] = np.nan
    assert fit(points, translated) is None


def test_grid_inverse_clamps_outside_and_handles_nonfinite_query():
    inverse = grid_inverse(lambda points: points, (32, 32))
    xy = np.array([[[-100., 500.], [np.nan, np.inf], [15., 31.]]])
    result = inverse(xy)
    assert result.shape == (1, 3, 2)
    assert result[0, 2].tolist() == [15., 31.]
