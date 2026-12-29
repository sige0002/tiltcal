import json

import cv2 as cv
import numpy as np
import pytest

from tiltcal import Camera, camera_info, solve
from tiltcal.adjust import _derivatives
from tiltcal.diagnostics import _grid, rays
from tiltcal.fisheye import AngularLens, _start

LENS = AngularLens((752, 496), 267.0, -0.015, 3, -7, 0.005, -0.0005)
PTS = np.array([[0.0, 0, 1], [0.23, -0.55, 1.1], [-1.2, 0.4, 0.65], [2.1, -0.82, 0.16]])


def test_matches_opencv_and_inverts():
    lens = LENS
    expected = cv.fisheye.projectPoints(
        PTS[:, None], np.zeros(3), np.zeros(3), lens.K, np.array([-0.015, 0.005, -0.0005, 0])
    )[0][:, 0]
    np.testing.assert_allclose(lens.project(PTS), expected, atol=1e-9)
    uv = lens.unwarp(expected)
    np.testing.assert_allclose((uv - lens.center) / lens.f, PTS[:, :2] / PTS[:, 2:], atol=1e-8)
    assert np.isnan(lens.unwarp(np.array([[1100.0, 20.0]]))).all()
    result = dict(
        params=lens.native(lens.size), distortion_model="equidistant", width=752, height=496
    )
    cam = Camera.read(result)
    np.testing.assert_allclose(cam.project(PTS), expected, atol=1e-8)
    assert camera_info(result)["distortion_model"] == "equidistant"
    np.testing.assert_allclose(
        rays(result["params"], lens.size), cam.rays(_grid(*lens.size))[:, :2], atol=1e-9
    )
    with pytest.raises(ValueError):
        Camera.read(dict(result, distortion_model="plumb_bob"))


def test_angular_derivatives():
    pose, shared = _derivatives(PTS, LENS, 6)
    step = 1e-6
    for j, delta in enumerate(np.eye(6) * step):
        actual = (LENS.step(delta).project(PTS) - LENS.step(-delta).project(PTS)) / (2 * step)
        np.testing.assert_allclose(shared[:, :, j], actual, atol=1e-6)
        a = PTS @ cv.Rodrigues(delta[:3])[0].T + delta[3:]
        b = PTS @ cv.Rodrigues(-delta[:3])[0].T - delta[3:]
        np.testing.assert_allclose(
            pose[:, :, j], (LENS.project(a) - LENS.project(b)) / (2 * step), atol=1e-6
        )
    assert _derivatives(PTS, LENS, 0)[1].shape == (4, 2, 0)


def test_start_preserves_central_scale_and_detects_limited_coverage():
    from tiltcal.adjust import State
    from tiltcal.fov import FovLens

    f = FovLens((640, 480), 205, 3.0)
    initial = _start(State(f, None, None, None)).lens
    assert initial.f == f.f and not initial.covers_sensor()
    assert not AngularLens((640, 480), 310, -0.3).covers_sensor()
    assert AngularLens((640, 480), 400, 0.01).covers_sensor()
    result = solve(np.zeros((12, 120, 160), np.uint8), geometry="fisheye")
    assert result["params"] is None and result["status"] == "insufficient"
    json.dumps(result, allow_nan=False)


def test_distorted_radius_is_not_an_angle_limit():
    K = np.array([[212, 0, 255.5], [0, 212, 255.5], [0, 0, 1]])
    uv = [[255.5 + (np.pi / 2 + 0.0005) * 212 / np.sqrt(2)] * 2]
    flat = Camera(K, np.zeros(4), (512, 512), "equidistant")
    with pytest.raises(ValueError, match="hemisphere"):
        flat.rays(uv)
    for k1, points in [(0.0005, uv), (0.05, [[511, 511], [255.5, 255.5]])]:
        lens = Camera(K, [k1, 0, 0, 0], (512, 512), "equidistant")
        xyz = lens.rays(points)
        theta = np.arctan(np.hypot(*xyz[:, :2].T))
        np.testing.assert_allclose(
            theta * (1 + k1 * theta**2),
            np.linalg.norm(np.asarray(points) - 255.5, axis=1) / 212,
            atol=1e-13,
        )
        np.testing.assert_allclose(lens.project(xyz), points, atol=1e-10)
