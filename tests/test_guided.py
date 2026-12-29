"""Array interface, repeatability, distortion and sparse-data fallbacks."""

import json

import cv2 as cv
import numpy as np
import pytest

from tiltcal import analyze, solve
from tiltcal.api import _arrays
from tiltcal.flow import flow_tracks
from tiltcal.guided import _contrast, _mobile, _shape
from tiltcal.solver import Insufficient
from tiltcal.work_demo import TRUTH, sequence


def test_rgb_bgr_and_uniform_sampling():
    rgb = np.random.default_rng(7).integers(0, 256, (22, 160, 128, 3), dtype=np.uint8)
    a = list(_arrays(rgb, 8, "rgb"))
    b = list(_arrays(rgb[:, :, :, ::-1], 8, "bgr"))
    assert [i for i, _ in a] == [str(round(3 * i)) for i in range(8)]
    np.testing.assert_array_equal([u for _, u in a], [v for _, v in b])
    assert a[-1][1].shape == (160, 128)


def test_invalid_array_and_options():
    for images, kw in [
        ([np.zeros((120, 100), float)], {}),
        ([], {"frames": 4}),
        ([], {"color_order": "lab"}),
        ([], {"topic": "missing"}),
        ([], {"duration": 0.0}),
        ([], {"depth_mm": -1}),
        ([np.zeros((120, 120, 4), np.uint8)], {}),
    ]:
        with pytest.raises(ValueError):
            solve(images, **kw)
    blank = np.zeros((10, 144, 128), np.uint8)
    for frames in (blank, blank[:6]):
        r = analyze(frames, geometry="guided", check_gray=True)
        assert r["params"] is None and r["status"] == "insufficient"
        json.dumps(r, allow_nan=False)


def test_fixed_camera_does_not_turn_into_motion_on_retry():
    r = solve(sequence(10, fixed=True))
    assert r["params"] is None and r["status"] == "insufficient"
    assert r["evidence"]["flow_tracks"] == 0


def test_guided_synthetic_orbit():
    r = solve([frame for _, frame in sequence(12)])
    assert r["geometry"] == "bundle"
    assert r["evidence"]["pipeline"] == "guided"
    assert r["params"] is not None
    assert abs(r["params"][0] / TRUTH[0] - 1) < 0.05
    assert r["projection"]["reference"] is None
    json.dumps(r, allow_nan=False)


def test_dark_sequence_and_flow_tracks():
    x = np.random.default_rng(11).integers(2, 65, (168, 250), dtype=np.uint8)
    images = [
        cv.warpAffine(x, np.array([[1.0, 0.0, 3 * i], [0.0, 1.0, i]]), (250, 168)) for i in range(9)
    ]
    enhanced, gain = _contrast(images)
    assert gain > 1.0
    xy = _mobile(flow_tracks(enhanced), (250, 168))
    assert xy.shape[1] >= 35
    np.testing.assert_allclose(np.nanmedian(xy[1] - xy[0], axis=0), [3.0, 1.0], atol=0.2)
    with pytest.raises(Insufficient):
        _mobile(np.zeros((8, 100, 2)), (250, 168))


def test_no_dewarp_when_evidence_is_weak(monkeypatch):
    monkeypatch.setattr("tiltcal.guided.starts", lambda *a: [])
    monkeypatch.setattr("tiltcal.guided.distortion_grid", lambda *a: [(200.0, 0.0), (201.0, -0.4)])
    assert _shape(None, (320, 240), {}) == 0.0
    monkeypatch.setattr(
        "tiltcal.guided.distortion_grid", lambda *a: [(200.0, 0.0), (220.0, -0.4), (218.0, -0.8)]
    )
    assert _shape(None, (320, 240), {}) == pytest.approx(-0.6)
