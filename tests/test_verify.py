"""Behavior of lens verification on independent metric points."""

import json

import cv2 as cv
import numpy as np
import pytest

from tiltcal import camera_info, plane_points, verify_board, verify_plane
from tiltcal.cli import main
from tiltcal.verify import _intersection, intrinsics

K = np.array([[570.0, 0, 325.0], [0, 560.0, 237.0], [0, 0, 1.0]])
D = np.array([-0.24, 0.06, -0.004, 0.002, 0.001])
XY = np.array(
    [
        [-150.0, -90.0],
        [150.0, -90.0],
        [150.0, 90.0],
        [-150.0, 90.0],
        [-80.0, 25.0],
        [40.0, 50.0],
        [170.0, 115.0],
    ]
)
ROT = np.array([0.34, 0.15, -0.21])
XYZ = np.array([11.0, 3.0, 570.0])
UV = cv.projectPoints(np.c_[XY, np.zeros(len(XY))], ROT, XYZ, K, D)[0][:, 0]


def test_independent_check_and_units():
    def verify(held, ref=XY[4:]):
        return verify_plane(K, UV[:4], XY[:4], held, ref, distortion=D, budget=0.1)

    good = verify(UV[4:])
    assert good["within_budget_on_samples"]
    assert good["check_error"]["maximum"] < 1e-5
    assert good["checks"][-1]["outside_fit_hull"]
    np.testing.assert_allclose(np.array(good["plane_to_camera"])[:3, 3], XYZ, atol=1e-5)
    np.testing.assert_allclose(plane_points(json.loads(json.dumps(good)), UV), XY, atol=1e-5)
    # Changing held-out truths or pixels can never improve the pose by re-fitting.
    bad = verify(UV[4:] + [2.0, -3.0])
    assert (
        bad["plane_to_camera"]
        == good["plane_to_camera"]
        == verify(UV[4:], XY[4:] + 1.0)["plane_to_camera"]
    )
    assert bad["within_budget_on_samples"] is False
    assert bad["check_pixels"]["median"] == pytest.approx(np.sqrt(13), abs=1e-5)
    assert verify_plane(K, UV[:4], XY[:4], UV[4:], XY[4:])["check_error"]["maximum"] > 0.1


def test_degeneracies_rejected():
    with pytest.raises(ValueError, match="disjoint"):
        verify_plane(K, UV[:4], XY[:4], UV[3:], XY[3:])
    with pytest.raises(ValueError, match="collinear"):
        verify_plane(K, UV[:4], [[1, 2], [3, 4], [5, 6], [7, 8]], UV[4:], XY[4:])
    with pytest.raises(ValueError, match="finite"):
        verify_plane(K, UV[:4], XY[:4], UV[4:] * np.nan, XY[4:])
    with pytest.raises(ValueError, match="four"):
        verify_plane(K, UV[:3], XY[:3], UV[4:], XY[4:])
    with pytest.raises(ValueError):
        intrinsics(K, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        intrinsics(np.diag([-1.0, 1.0, 1.0]))
    with pytest.raises(ValueError):
        intrinsics(dict(params=None))
    for ray in ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0]):
        with pytest.raises(ValueError):
            _intersection(np.column_stack([np.eye(3), [0, 0, 10]]), np.array([ray]))


def test_board_and_commands(tmp_path):
    # Different checker texture from the multi-view simulation.
    square = 35
    cells = (np.indices((7, 10)).sum(0) % 2).astype(np.uint8)
    gray = np.full((480, 640), 255, np.uint8)
    gray[110:355, 122:472] = np.kron(cells, np.ones((square, square), np.uint8) * 255)
    path = tmp_path / "angle & <test>.png"
    assert cv.imwrite(str(path), gray)
    cam = dict(
        status="review", width=640, height=480, params=[570.0, 570.0, 319.5, 239.5, 0.0, 0.0]
    )
    r = verify_board(camera_info(cam), path)
    assert r["usable"] == 1 and r["checks"] == 27 and r["unit"] == "square"
    assert r["error"]["maximum"] < 0.03
    with pytest.raises(ValueError, match="resolution"):
        verify_board(dict(cam, width=800), path)
    with pytest.raises(ValueError):
        verify_board(cam, path, budget_mm=1)
    with pytest.raises(ValueError):
        verify_board(cam, path, square_mm=0)
    with pytest.raises(ValueError):
        verify_board(cam, path, grid=(1, 9))
    camfile = tmp_path / "K.json"
    camfile.write_text(json.dumps(cam))
    args = ["verify", str(camfile), str(path), "--square-mm", "20", "--out"]
    assert main([*args, str(tmp_path / "report")]) == 0
    assert main([*args, str(tmp_path / "report")]) == 1
    data = json.loads((tmp_path / "report" / "checks.json").read_text())
    assert data["camera_status"] == "review" and data["unit"] == "mm"
    assert data["error"]["median"] == pytest.approx(20 * r["error"]["median"], abs=1e-7)
    assert path.name not in (tmp_path / "report" / "report.html").read_text()
    assert cv.imwrite(str(path), np.zeros_like(gray))
    assert main([*args, str(tmp_path / "blank")]) == 2
    assert verify_board(cam, path)["usable"] == 0
