"""Check the projection branch, the stored float32 remap and effective focal diagnostics."""

import numpy as np
import pytest

from tiltcal import Camera
from tiltcal.diagnostics import check_projection


def matrix(fx=80, fy=80, cx=100, cy=75):
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def assert_consistent(src, grid, valid, dest):
    assert grid.shape == (*dest.size[::-1], 2)
    assert grid.dtype == np.float32 and valid.dtype == bool
    assert np.isfinite(grid).all() and np.all(grid[~valid] == -1)
    uv = grid[valid]
    assert len(uv) and np.all((uv >= 0) & (uv <= np.subtract(src.size, 1)))
    y, x = np.nonzero(valid)
    xy = np.column_stack((x, y))
    # Bound the test's OpenCV Jacobian allocations too.
    step = max(1, len(uv) // 1024)
    forward = src.project(dest.rays(xy[::step]))
    backward = dest.project(src.rays(uv[::step]))
    np.testing.assert_allclose(forward, uv[::step], atol=4e-5)
    assert np.max(np.linalg.norm(backward - xy[::step], axis=1)) <= 0.2


def test_reentry_on_barrel_lens_with_invertible_source_corners():
    size = (640, 480)
    src = Camera(matrix(500, 500, 319.5, 239.5), [-0.2, 0, 0, 0, 0], size)
    src.rays([[0, 0], [639, 479]])
    grid, valid, dest = src.rectification(K=matrix(150, 150, 319.5, 239.5))
    # An in-bounds test alone admits this point on the far side of the fold.
    wrong = src.project(dest.rays([[0, 240]]))
    assert 220 < wrong[0, 0] < 221
    assert dest.project(src.rays(wrong))[0, 0] > 289
    assert not valid[240, 0] and not valid[240, 639]
    assert valid[240, 320] and valid[240, 410]
    y, x = np.nonzero(valid)
    assert np.max(np.hypot(x - 319.5, y - 239.5)) < 150 / np.sqrt(0.6)
    assert_consistent(src, grid, valid, dest)


@pytest.mark.parametrize(
    "model,d,output_f",
    [
        ("equidistant", [-0.35, 0, 0, 0], 40),
        ("rational_polynomial", [0, 0, 0, 0, 0, -1, 0, 0], 20),
        # Two stationary points. The local radial slope is positive again.
        ("plumb_bob", [-1, 0.3, 0, 0, 0], 70),
        # Tangential distortion can also produce a false in-bounds match.
        ("plumb_bob", [0, 0, 0, -0.25], 60),
    ],
)
def test_fold_pole_or_failed_inverse_is_local(model, d, output_f):
    src = Camera(matrix(), d, (201, 151), model)
    grid, valid, dest = src.rectification(K=matrix(output_f, output_f))
    wrong = src.project(dest.rays([[200, 75]]))
    assert 0 <= wrong[0, 0] <= 200
    assert not valid[75, 200] and valid[75, 100]
    assert_consistent(src, grid, valid, dest)


@pytest.mark.parametrize(
    "model,d",
    [
        ("plumb_bob", [-0.06, 0.01, 0.001, -0.001, 0]),
        ("rational_polynomial", [-0.06, 0.01, 0, 0, 0, 0.02, 0, 0]),
        ("equidistant", [-0.02, 0.001, 0, 0]),
        ("fov", [0.98]),
        ("fov", [-0.98]),
        ("fov", [0]),
    ],
)
def test_valid_resize_round_trip_across_multiple_blocks(model, d):
    src = Camera(matrix(164, 170, 145.2, 94.7), d, (300, 192), model)
    grid, valid, dest = src.rectification(size=(230, 115))
    assert valid.all()
    np.testing.assert_allclose(dest.focal, src.focal * [230 / 300, 115 / 192])
    assert_consistent(src, grid, valid, dest)


def test_out_of_bounds_and_overflow_are_invalid_per_pixel():
    src = Camera(matrix(), np.zeros(5), (201, 151))
    grid, valid, dest = src.rectification()
    assert valid.all()
    np.testing.assert_allclose(grid, np.indices((151, 201))[::-1].transpose(1, 2, 0), atol=1e-10)
    grid, valid, dest = src.rectification(size=(5, 5), K=matrix(1e-310, 1e-310, 2, 2))
    assert valid.sum() == 1 and valid[2, 2]
    assert np.all(grid[~valid] == -1)
    np.testing.assert_array_equal(grid[2, 2], [100, 75])


@pytest.mark.parametrize("size", [True, (True, 20), (0, 5), (5, -2), (2.5, 5), (3, 4, 5)])
def test_bad_output_size(size):
    with pytest.raises(ValueError, match="dimensions"):
        Camera(matrix(), np.zeros(5), (201, 151)).rectification(size=size)


def test_invalid_calibration():
    src = Camera(matrix(), np.zeros(5), (201, 151))
    for f in (np.nan, np.inf, 0, -12):
        with pytest.raises(ValueError):
            src.rectification(K=matrix(f, 100))
    with pytest.raises(ValueError, match="Unstable"):
        Camera(matrix(), [np.finfo(float).max, 0, 0, 0], (201, 151)).rectification()
    with pytest.raises(ValueError, match="source image size"):
        Camera(matrix(), np.zeros(5)).rectification()


def projection(p, alt):
    model = "fov" if len(p) == 5 else "plumb_bob"
    result = {
        "width": 640,
        "height": 480,
        "distortion_model": model,
        "params": p,
        "sensitivity": [alt],
        "candidates": [dict(params=p, score=0.0, name=model)],
    }
    return check_projection(result)


def test_fov_warning_uses_effective_focal_even_with_constant_raw_f():
    p = [500, 500, 319.5, 239.5, 1.5]
    alt = [*p[:4], 1.7]
    diagnostic, flags = projection(p, alt)
    # Independent local derivative of the DSO forward projection.
    gain = (np.tan(1.7 / 2) / 1.7) / (np.tan(1.5 / 2) / 1.5)
    assert diagnostic["max_focal_change_pct"] == pytest.approx((gain - 1) * 100)
    assert any("Focal length" in flag for flag in flags)
    assert diagnostic["parameter_ranges"] == [p, alt]


def test_different_raw_f_same_effective_focal_and_pinhole_limit():
    p = [500, 500, 319.5, 239.5, 0]
    omega = 0.9
    f = 500 * omega / (2 * np.tan(omega / 2))
    diagnostic, flags = projection(p, [f, f, 319.5, 239.5, omega])
    assert diagnostic["max_focal_change_pct"] == pytest.approx(0)
    assert not any("Focal length" in flag for flag in flags)
    other, _ = projection([*p, 0.0], [500, 450, 319.5, 239.5, 0, 0])
    assert other["max_focal_change_pct"] == pytest.approx(10)


def test_extreme_fov_derivative_and_linear_limit():
    tiny = Camera(matrix(), [np.nextafter(0.0, 1.0)], (201, 151), "fov")
    np.testing.assert_allclose(tiny.focal, [80, 80])
    assert tiny.rectification()[1].all()
    large = Camera(matrix(np.finfo(float).max), [1.5], (201, 151), "fov")
    with pytest.raises(ValueError, match="focal"):
        large.rectification()


def test_remap_size_limit_and_outside_sensor():
    src = Camera(matrix(), np.zeros(5), (201, 151))
    with pytest.raises(ValueError, match="32767"):
        src.rectification(size=(32767, 10))
    grid, valid, _ = src.rectification(size=(8, 8), K=matrix(cx=-1e3, cy=-1e3))
    assert not valid.any() and np.all(grid == -1)
