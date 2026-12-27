import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest
import yaml

from tiltcal import Insufficient, calibrate
from tiltcal.cli import main
from tiltcal.demo import PARAMS, render
from tiltcal.report import html


def test_generated_plane_to_yaml(tmp_path):
    out = tmp_path / "demo"
    assert (
        main(["demo", "--out", str(out), "--free-center", "--resize", "400", "300", "--strict"])
        == 0
    )
    d = json.loads((out / "result.json").read_text())
    np.testing.assert_allclose(d["params"][:4], PARAMS[:4], atol=2.0)
    np.testing.assert_allclose(d["params"][4:], PARAMS[4:], atol=0.02)
    assert not d["flags"]
    assert d["width"] == 800
    assert yaml.safe_load((out / "camera.yaml").read_text())["image_width"] == 400
    assert (out / "report.html").stat().st_size > 12000
    assert main(["demo", "--out", str(out)]) == 1


@pytest.mark.parametrize("strict", [False, True])
def test_warned_candidate(tmp_path, monkeypatch, strict):
    d = {
        "params": list(PARAMS),
        "width": 800,
        "height": 600,
        "flags": ["warning"],
        "views": [],
        "median_px": 0.1,
    }
    monkeypatch.setattr("tiltcal.cli.calibrate", lambda *a, **kw: d)
    args = ["dummy", "--out", str(tmp_path)] + (["--strict"] if strict else [])
    assert main(args) == (2 if strict else 0)
    assert (tmp_path / "candidate.yaml").exists() == (not strict)
    assert not (tmp_path / "camera.yaml").exists()


def test_video_path(tmp_path):
    render(tmp_path / "frames")
    video = tmp_path / "demo.avi"
    writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"MJPG"), 10.0, (800, 600))
    try:
        if not writer.isOpened():
            pytest.skip("No MJPEG encoder in this OpenCV build")
        for frame in sorted(Path(tmp_path / "frames").glob("*.png")):
            writer.write(cv.imread(str(frame)))
    finally:
        writer.release()
    d = calibrate(video)
    assert abs(d["params"][0] / PARAMS[0] - 1) < 0.04
    assert d["coverage"] > 0.7


def test_refuse_blank_and_mixed_frames(tmp_path):
    for i in range(5):
        cv.imwrite(str(tmp_path / f"{i}.png"), np.zeros((120, 240), np.uint8))
    with pytest.raises(Insufficient):
        calibrate(tmp_path)
    cv.imwrite(str(tmp_path / "5.png"), np.zeros((150, 240), np.uint8))
    with pytest.raises(ValueError, match="dimensions"):
        calibrate(tmp_path)
    with pytest.raises(ValueError):
        calibrate(tmp_path, frames=2)


def test_report_escapes_filename():
    payload = "</script><p>danger</p>"
    assert payload not in html({"id": payload})
