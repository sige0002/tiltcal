"""Inspect policy points in the actual image frame, including lens disagreement."""

import json

import numpy as np
import pytest

from tiltcal import Camera, board_points, plane_points, verify_board
from tiltcal.board import split
from tiltcal.cli import main


def sample(monkeypatch, paired=True):
    lens = Camera([[400, 0, 335.5], [0, 400, 187.5], [0, 0, 1]], np.zeros(5), (672, 376))
    alt = Camera(lens.K, [-0.15, 0.03, 0, 0, 0], lens.size)
    xy, _ = split((9, 6))
    uv = lens.project(np.c_[xy - [4, 2.5], np.full(len(xy), 10.0)])
    monkeypatch.setattr("tiltcal.board.corners", lambda im, grid: uv)
    return verify_board(
        lens,
        [np.zeros((376, 672), np.uint8)],
        grid=(9, 6),
        square_mm=20,
        against=alt if paired else None,
    )


def test_policy_lookup(monkeypatch):
    report = sample(monkeypatch)
    uv = [[111.5, 111.0], [75.0, 92.0]]
    r = board_points(report, uv, view=1, letterbox=(224, 224))
    assert r["valid_roi"] == (0, 49, 224, 125) and r["unit"] == "mm"
    np.testing.assert_allclose(r["source_uv"][0], [335.5, 187.5])
    np.testing.assert_allclose(r["xy"][0], [80.0, 50.0], atol=1e-5)
    np.testing.assert_allclose(r["one_pixel_shift"], [376 / 125 / 2] * 2, atol=1e-6)
    checks = report["views"][0]
    expected = plane_points(checks["comparison"], r["source_uv"])
    np.testing.assert_allclose(expected, r["comparison"]["xy"])
    np.testing.assert_allclose(np.linalg.norm(expected - r["xy"], axis=1), r["comparison"]["delta"])
    assert r["comparison"]["delta"][1] > 0.05
    assert r["outside_fit_hull"] == [False, False]
    controls = board_points(report, uv, view=1, resize=(224, 125), pad=(0, 49, 0, 50))
    assert controls == r
    checks["comparison"]["unit"] = "square"
    with pytest.raises(ValueError, match="same plane"):
        board_points(report, uv, view=1, letterbox=(224, 224))


def test_crop_missing_comparison_and_bad_inputs(monkeypatch):
    report = sample(monkeypatch)
    del report["views"][0]["comparison"]
    result = board_points(
        report, [[0.0, 0.0], [49.5, 49.5]], view=1, crop=(236, 88, 200, 200), resize=(100, 100)
    )
    np.testing.assert_allclose(result["xy"][1], [80, 50], atol=1e-5)
    assert result["one_pixel_shift"][0] is None
    assert "comparison" not in result and any("comparison" in w for w in result["warnings"])
    with pytest.raises(ValueError, match="padding"):
        board_points(report, [[0, 0]], view=1, letterbox=(224, 224))
    with pytest.raises(ValueError, match="letterbox"):
        board_points(report, [[40, 40]], view=1, letterbox=(224, 224), pad=(1, 2, 3, 4))
    with pytest.raises(ValueError, match="existing"):
        board_points(report, [[0, 0]], view=0)


def test_lookup_exit_codes(monkeypatch, tmp_path, capsys):
    path = tmp_path / "checks.json"
    report = sample(monkeypatch)
    path.write_text(json.dumps(report))
    cmd = ["points", str(path), "--view", "1", "--letterbox", "224", "224", "--uv", "75", "92"]
    assert main(cmd + ["--max-delta", "0"]) == 2
    assert not json.loads(capsys.readouterr().out)["within_delta_on_samples"]
    assert main(cmd + ["--max-delta", "5"]) == 0
    assert json.loads(capsys.readouterr().out)["within_delta_on_samples"]
    assert main(cmd + ["--strict"]) == 2
    assert main(cmd + ["--uv", "3", "4"]) == 1
    assert main(cmd + ["--max-delta", "nan"]) == 1
    path.write_text(json.dumps(sample(monkeypatch, paired=False)))
    assert main(cmd + ["--max-delta", "5"]) == 2
