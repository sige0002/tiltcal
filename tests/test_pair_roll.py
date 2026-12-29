"""A rolled sensor can make the default stereo initializer ambiguous."""

import cv2 as cv
import numpy as np
import pytest

from tiltcal import Camera, calibrate_pair


def place(board, i):
    rotation = np.array([0.3 * np.cos(0.8 * i), 0.55 * np.sin(i), -0.1 + 0.7 * np.cos(0.3 * i)])
    return board @ cv.Rodrigues(rotation)[0].T + [1.4 * np.sin(i), -0.5 * np.cos(i), 13 + i % 4]


def observation_pair(monkeypatch, angle):
    def camera(width, height):
        K = [[400, 0, (width - 1) / 2], [0, 400, (height - 1) / 2], [0, 0, 1]]
        return Camera(K, np.zeros(5), (width, height))

    right = camera(480, 640) if angle == 90 else camera(640, 480)
    cameras = camera(640, 480), right
    rng = np.random.default_rng(0)
    R = cv.Rodrigues(np.array([0.0, 0.0, np.radians(angle)]))[0]
    t = np.array([1.4, 0.1, 0.2])
    board = np.array([(x - 4, y - 2.5, 0) for y in range(6) for x in range(9)])
    images = [[], []]
    detections = {}
    for i in range(15):
        X = place(board, i)
        for side, xyz in enumerate((X, X @ R.T + t)):
            lens = cameras[side]
            pixels = xyz @ lens.K.T
            uv = pixels[:, :2] / pixels[:, 2:] + rng.normal(0, 0.2, (len(board), 2))
            assert np.all((uv >= 0) & (uv < lens.size))
            key = i + 15 * side
            images[side].append(np.full(lens.size[::-1], key, np.uint8))
            if angle == 90 and side and i % 2 == 0:
                uv = uv[::-1]
            detections[key] = uv.astype(np.float32)
    monkeypatch.setattr("tiltcal.pair.corners", lambda im, grid: detections[int(im[0, 0])])
    return images, cameras, R, t


@pytest.mark.parametrize("angle", [90, 179.99, 180, 180.01])
def test_known_roll_predicts_reserved_corners(monkeypatch, angle):
    images, cameras, R, t = observation_pair(monkeypatch, angle)
    result = calibrate_pair(*images, cameras=cameras)
    assert result["status"] == "candidate" and result["checks"] == 324
    assert result["fit_indices"] == list(range(12))
    assert result["error_px"]["p95"] < 1
    T = np.array(result["right_from_left"])
    np.testing.assert_allclose(T[:3, :3], R, atol=0.002)
    np.testing.assert_allclose(T[:3, 3], t, atol=0.02)


@pytest.mark.parametrize("unavailable", ["stereoCalibrate", "stereoCalibrateExtended"])
def test_one_failed_initialization_does_not_discard_a_good_fit(monkeypatch, unavailable):
    images, cameras, R, t = observation_pair(monkeypatch, 90)
    calls = []

    def fail(*args, **kwargs):
        calls.append(kwargs["flags"])
        raise cv.error("Unable to optimize from this starting point")

    monkeypatch.setattr(cv, unavailable, fail)
    result = calibrate_pair(*images, cameras=cameras)
    assert len(calls) == 1
    assert bool(calls[0] & cv.CALIB_USE_EXTRINSIC_GUESS) == (
        unavailable == "stereoCalibrateExtended"
    )
    assert result["status"] == "candidate" and result["checks"] == 324
    T = np.array(result["right_from_left"])
    np.testing.assert_allclose(T[:3, :3], R, atol=0.002)
    np.testing.assert_allclose(T[:3, 3], t, atol=0.02)


def test_upside_down_camera_with_rendered_images():
    K = np.array([[400.0, 0, 319.5], [0, 400.0, 239.5], [0, 0, 1]])
    camera = Camera(K, np.zeros(5), (640, 480))
    R = np.diag([-1.0, -1.0, 1.0])
    t = np.array([1.4, 0.1, 0.2])
    squares = np.indices((7, 10)).sum(axis=0) % 2
    texture = np.kron(squares, np.full((70, 70), 255)).astype(np.uint8)
    source = np.float32([[0, 0], [700, 0], [700, 490], [0, 490]]) - 0.5
    board = np.array([[-5, -3.5, 0], [5, -3.5, 0], [5, 3.5, 0], [-5, 3.5, 0]])
    images = [[], []]
    for i in range(2, 17):
        X = place(board, i)
        for frames, xyz in zip(images, (X, X @ R.T + t), strict=True):
            H = cv.getPerspectiveTransform(source, camera.project(xyz).astype(np.float32))
            image = cv.warpPerspective(texture, H, camera.size, borderValue=205)
            frames.append(cv.GaussianBlur(image, (5, 5), 0.7))

    result = calibrate_pair(*images, cameras=(camera, camera))
    assert result["status"] == "candidate" and result["checks"] == 324
    assert result["error_px"]["p95"] < 1
    T = np.array(result["right_from_left"])
    np.testing.assert_allclose(T[:3, :3], R, atol=0.003)
    np.testing.assert_allclose(T[:3, 3], t, atol=0.03)
