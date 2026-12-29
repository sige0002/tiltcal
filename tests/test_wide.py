"""Independent DSO convention, analytic Jacobians and non-pinhole plane checks."""

import json

import cv2 as cv
import numpy as np
import pytest

from tiltcal import Camera, camera_info, plane_points, solve, verify_plane
from tiltcal.adjust import _derivatives, project
from tiltcal.fov import FovLens
from tiltcal.reconstruct import _rays

POINTS = np.array([[0.0, 0.0, 1.0], [0.25, -0.37, 1.2], [-0.72, 0.35, 0.94], [1.5, 0.8, 0.5]])
K = np.array([[363.0, 0.0, 356.0], [0.0, 366.0, 283.0], [0.0, 0.0, 1.0]])
FOV = Camera(K, [0.88], (720, 576), "fov")
FISH = Camera(K, [-0.021, 0.001, -0.001, 0.001], (720, 576), "equidistant")
REGULAR = Camera(K, [0.006, -0.0002, 0.0001, -0.0001, 0.0], [720, 576])


@pytest.mark.parametrize("lens", [FOV, FISH, REGULAR, Camera(K, [0.0], (720, 576), "fov")])
def test_known_lens_roundtrip(lens):
    xyz = POINTS if lens.model != "plumb_bob" else POINTS[:3]
    px = lens.project(xyz)
    np.testing.assert_allclose(lens.rays(px), xyz / xyz[:, 2:], atol=2e-7)
    grid, valid, dest = lens.rectification(size=(144, 115))
    assert grid.dtype == np.float32 and valid.dtype == bool and valid[50, 70]
    assert dest.size == (144, 115)
    inputs = dest.rays([[50.0, 60.0], [107.0, 80.0]])
    np.testing.assert_allclose(lens.project(inputs), grid[[60, 80], [50, 107]], atol=3e-5)
    with pytest.raises(ValueError):
        lens.project([[0.0, 0.0, -1.0]])


def test_fov_convention_and_derivatives():
    f, omega = 320.0, 0.83
    effective = 2 * f * np.tan(omega / 2) / omega
    lens = FovLens((720, 576), effective, omega * 720 / f, 2.0, -4.0)
    np.testing.assert_allclose(lens.params, [f, f, 361.5, 283.5, omega])
    np.testing.assert_allclose(lens.native((1080, 864)), [480.0, 480.0, 542.5, 425.5, omega])
    ref = []
    for x, y, z in POINTS:
        r = np.hypot(x, y) / z
        rd = np.arctan(2 * r * np.tan(omega / 2)) / omega
        ref.append(lens.center + f * rd * np.array([x, y]) / (z * r) if r else lens.center)
    np.testing.assert_allclose(project(POINTS, lens), ref)
    np.testing.assert_allclose(_rays(np.array(ref), lens), POINTS / POINTS[:, 2:])
    pose, shared = _derivatives(POINTS, lens, 4)

    def predict(delta):
        return project(POINTS @ cv.Rodrigues(delta[:3])[0].T + delta[3:6], lens.step(delta[6:]))

    numeric = np.stack([(predict(d) - predict(-d)) / 2e-6 for d in np.eye(10) * 1e-6], axis=-1)
    np.testing.assert_allclose(np.concatenate((pose, shared), axis=-1), numeric, atol=1e-6)
    p, j = lens.unwarp(np.array(ref), jacobian=True)
    assert np.isfinite(p).all()
    for d in np.eye(2):
        n = (lens.unwarp(ref + 1e-5 * d) - lens.unwarp(ref - 1e-5 * d)) / 2e-5
        np.testing.assert_allclose(n, j @ d, atol=3e-6)


@pytest.mark.parametrize("camera", [FOV, FISH, REGULAR])
def test_measured_plane(camera):
    xy = np.array(
        [[-200, -180], [185, -190], [170, 135], [-210, 150], [11, -38], [105, 83.0]], float
    )
    R = cv.Rodrigues(np.array([0.12, 0.23, 0.19]))[0]
    uv = camera.project(xy @ R[:, :2].T + [20, 8, 447])
    check = verify_plane(camera, uv[:4], xy[:4], uv[4:], xy[4:])
    assert check["check_error"]["maximum"] < 1e-5
    assert check["uncorrected_homography"]["maximum"] > 0.001
    copy = json.loads(json.dumps(check, allow_nan=False))
    np.testing.assert_allclose(plane_points(copy, uv), xy, atol=1e-5)


def test_fov_is_not_opencv_k1():
    item = dict(distortion_model="fov", width=720, height=576, params=[363, 366, 356, 283, 0.88])
    np.testing.assert_allclose(Camera.read(item).project(POINTS), FOV.project(POINTS))
    with pytest.raises(ValueError, match="FOV"):
        camera_info(item)
    with pytest.raises(ValueError):
        Camera.read({**item, "distortion_model": "plumb_bob"})
    with pytest.raises(ValueError, match="hemisphere"):
        FOV.rays([[1350.0, 1200.0]])
    ros = dict(
        image_width=720,
        image_height=576,
        camera_matrix={"data": K.ravel().tolist()},
        distortion_coefficients={"data": FISH.distortion.tolist()},
        distortion_model="equidistant",
    )
    np.testing.assert_allclose(Camera.read(ros).project(POINTS), FISH.project(POINTS))


def test_wide_refuses_blank_clip():
    r = solve(np.zeros((10, 160, 160), np.uint8), geometry="fov")
    assert r["status"] == "insufficient" and r["params"] is None
    json.dumps(r, allow_nan=False)
