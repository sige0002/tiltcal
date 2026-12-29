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


def test_do_not_count_the_same_track_twice():
    from tiltcal.guided import _additional

    raw = np.array([[[4.0 + i, 9.0], [25.0, 18.0 + i]] for i in range(5)])
    new = np.repeat(raw[:, :1, :], 5, axis=1)
    new[:, 0] += 0.4  # within a 0.6 px disk
    new[:, 1] += 0.5  # outside that disk
    new[2:, 2] = np.nan  # not enough common frames
    new[3:, 3] = np.nan
    new[2:, 4] = raw[2:, 1]
    new[-1, 4] += 2  # two separate matches to two different tracks
    np.testing.assert_equal(_additional(raw, new), new[:, [1, 2, 4]])
    np.testing.assert_equal(_additional(raw[:, :0], new), new)
    np.testing.assert_equal(_additional(raw, new[:, :0]), new[:, :0])


def test_full_frame_stretch_retains_pixel_centers():
    from tiltcal.adjust import Lens
    from tiltcal.bundle import _native
    from tiltcal.matches import sample

    frames = [(str(i), np.zeros((288, 384), np.uint8)) for i in range(8)]
    images, _, size = sample(frames, native_size=(768, 512))
    assert size == (384, 288) and images[0].shape == (512, 768)
    lens = Lens((768, 512), 650)
    np.testing.assert_allclose(_native(lens, size)[:4], [325, 365.625, 191.5, 143.5])
    for invalid in [True, (0, 1), (6000, 100), (640.0, 480), (320, 240, 3)]:
        with pytest.raises(ValueError):
            sample(frames, native_size=invalid)


@pytest.mark.parametrize("value", [float("nan"), -1, 0, True, "0.7", 10.0])
def test_initial_focal_ratio_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="initial focal ratio"):
        solve([], initial_focal_ratio=value)


def test_fourth_start_runs_without_setting_the_solution():
    r = solve(sequence(12), geometry="guided", initial_focal_ratio=1.21)
    assert r["evidence"]["pipeline"] == "guided"
    assert [t["initial_f_over_long_edge"] for t in r["evidence"]["starts"]] == [
        0.45,
        0.8,
        1.4,
        1.21,
    ]
    assert abs(r["params"][0] / TRUTH[0] - 1) < 0.05
    assert r["projection"]["reference"] is None
    json.dumps(r, allow_nan=False)
