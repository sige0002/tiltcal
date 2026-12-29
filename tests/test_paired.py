import hashlib
import json

import cv2 as cv
import numpy as np
import pytest

from tiltcal import Camera, verify_board
from tiltcal.board import split
from tiltcal.cli import main

CAM = dict(width=640, height=480, params=[560, 560, 319.5, 239.5, 0, 0])


def samples():
    return np.array([np.full((480, 640), c, np.uint8) for c in range(4)])


def test_both_use_same_detections_once(monkeypatch):
    xy, fit = split((9, 6))
    lens = Camera.read(CAM)
    uv = lens.project(np.c_[xy - [4, 3], np.full(len(xy), 12)])
    calls = []

    def corners(frame, grid):
        calls.append(frame[0, 0])
        return uv

    monkeypatch.setattr("tiltcal.board.corners", corners)
    data = samples()
    d = hashlib.sha256(data[0]).hexdigest()
    other = dict(CAM, params=[560, 560, 319.5, 239.5, 0.5, 0], frame_sha256_gray=[d])
    result = verify_board(CAM, data, against=other, square_mm=20, budget_mm=0.1)
    pair = result["paired"]
    assert calls == [1, 2, 3]
    assert pair["checks"] == 3 * (~fit).sum() and pair["indices"] == [1, 2, 3]
    assert pair["primary_error"]["maximum"] < 1e-6 and pair["other_error"]["maximum"] > 0.2
    assert pair["other_status"] == "exceeded" and result["status"] == "measured"
    assert "reason" in result["views"][0]
    for view in result["views"][1:]:
        assert view["result"]["fit_pixels"] == view["comparison"]["fit_pixels"]
    with pytest.raises(ValueError, match="resolution"):
        verify_board(lens, data, against=dict(CAM, width=320))


@pytest.mark.parametrize("swap", [True, False])
def test_unusable_lens_cannot_hide_failed_comparison(monkeypatch, swap):
    xy, _ = split((9, 6))
    uv = Camera.read(CAM).project(np.c_[xy - [4, 3], np.full(len(xy), 10)])
    monkeypatch.setattr("tiltcal.board.corners", lambda im, grid: uv)
    other = dict(CAM, params=[20, 20, 319.5, 239.5, 1.0], distortion_model="fov")
    a, b = (other, CAM) if swap else (CAM, other)
    r = verify_board(a, samples(), against=b)
    assert r["usable"] == (0 if swap else 4)
    p = r["paired"]
    assert p["other_usable"] == (4 if swap else 0)
    assert p["primary_error"] is p["other_error"] is None
    assert p["checks"] == 0 and any("No shared" in msg for msg in r["warnings"])


def test_against_cli_and_pixel_lookup(tmp_path, capsys):
    cells = (np.indices((7, 10)).sum(0) % 2).astype(np.uint8)
    im = np.full((480, 640), 255, np.uint8)
    im[100:380, 120:520] = np.kron(cells, np.full((40, 40), 255, np.uint8))
    path = tmp_path / "board.png"
    assert cv.imwrite(str(path), im)
    p = tmp_path / "camera.json"
    p.write_text(json.dumps(CAM))
    out = tmp_path / "report"
    args = ["verify", str(p), str(path), "--against", str(p), "--preview", "--out", str(out)]
    assert main([*args, "--strict"]) == 2  # only one plane pose
    result = json.loads((out / "checks.json").read_text())
    assert result["paired"]["primary_error"] == result["paired"]["other_error"]
    assert result["views"][0]["preview_jpeg"]
    assert "Paired p95" in capsys.readouterr().out
    args = ["points", str(out / "checks.json"), "--view", "1"]
    assert main([*args, "--uv", "320", "240", "--uv", "10", "10"]) == 0
    xy = json.loads(capsys.readouterr().out)
    assert xy["outside_fit_hull"] == [False, True]
    np.testing.assert_allclose(xy["xy"][0], [4, 2.5], atol=0.025)
    assert main([*args, "--uv", "640", "0"]) == 1
