"""Test the role boundaries as well as the lens on rendered board poses."""

import json

import cv2 as cv
import numpy as np
import pytest

from tiltcal import Camera, calibrate_board, verify_board
from tiltcal.board import split
from tiltcal.cli import main
from tiltcal.target import _solve

K = np.array([[555.0, 0, 319.5], [0, 560.0, 239.5], [0, 0, 1.0]])
GRID = (9, 6)
SIZE = (640, 480)
XY, FIT = split(GRID)


def pose(i, static_tilt=False):
    t = i * 2 * np.pi / 23
    r = np.array([0.52 * np.cos(t), 0.43 * np.sin(t), 0.18 * np.sin(2 * t)])
    if static_tilt:
        r[:2] = 0.0
    return r, np.array([1.3 * np.cos(t), 0.7 * np.sin(2 * t), 15.8 + 1.25 * np.sin(t)])


def board(i):
    source = ((np.indices((7, 10)).sum(axis=0) % 2) * 255).astype(np.uint8)
    texture = np.repeat(np.repeat(source, 70, axis=0), 70, axis=1)
    xyz = np.array([[-5, -3.5, 0], [5, -3.5, 0], [5, 3.5, 0], [-5, 3.5, 0]])
    uv = cv.projectPoints(xyz, *pose(i), K, None)[0][:, 0]
    corners = np.array([[0, 0], [700, 0], [700, 490], [0, 490]], np.float32) - 0.5
    H = cv.getPerspectiveTransform(corners, uv.astype(np.float32))
    g = cv.warpPerspective(texture, H, SIZE, borderValue=200)
    return cv.GaussianBlur(g, (5, 5), 0.65)


def observations(static_tilt=False):
    xyz = np.c_[XY - XY.mean(0), np.zeros(len(XY))]
    rng = np.random.default_rng(53)
    uv = []
    for i in range(20):
        pts = cv.projectPoints(xyz, *pose(i, static_tilt), K, None)[0][:, 0]
        uv.append((pts + rng.normal(scale=0.12, size=pts.shape)).astype(np.float32))
    return [dict(frame=str(i)) for i in range(len(uv))], uv


def test_selection_and_holdout_do_not_reuse_views_or_score_corners():
    rows, uv = observations()
    answer = _solve(SIZE, rows, uv, GRID, None)
    assert answer["status"] in ("candidate", "review")
    assert "params" not in answer
    assert Camera.read(answer).size == SIZE
    check = answer["holdout"]
    # The last four frames are held out. Each uses half the corners for pose.
    assert answer["holdout_start"] == 16 and check["checks"] == 4 * 27
    assert answer["opencv"]["same_views"] and answer["opencv"]["checks"] == check["checks"]
    assert all(i < 16 for i in answer["fit"]["rows"])
    for option in answer["selection"]:
        for fold in option["folds"]:
            a, b = set(fold["fit_rows"]), set(fold["test_rows"])
            assert a.isdisjoint(b) and (a | b) <= set(range(16))

    # Changing only a held-out view's unused corner changes its error but
    # cannot change the fitted pose, selection, calibration or control fit.
    corner = np.flatnonzero(~FIT)[12]
    uv[-1][corner] += [8, 0]
    edited = _solve(SIZE, rows, uv, GRID, None)
    for key in ("K", "distortion", "selection", "selected_model", "fit"):
        assert answer[key] == edited[key]
    original = check["views"][-1]["result"]
    now = edited["holdout"]["views"][-1]["result"]
    assert original["plane_to_camera"] == now["plane_to_camera"]
    assert edited["holdout"]["error"]["maximum"] > 4 * check["error"]["maximum"]


def test_pitch_only_changes_physical_units_and_exceedance():
    rows, uv = observations()
    a = _solve(SIZE, rows, uv, GRID, None)
    b = _solve(SIZE, rows, uv, GRID, 20.0, 0.001)
    assert a["K"] == b["K"] and a["distortion"] == b["distortion"]
    assert b["status"] == "review" and b["holdout"]["status"] == "exceeded"
    assert b["holdout"]["unit"] == "mm"
    assert b["holdout"]["error"]["p95"] == pytest.approx(
        20 * a["holdout"]["error"]["p95"], rel=1e-4
    )


def test_parallel_and_repeated_poses_return_no_lens():
    rows, views = observations(static_tilt=True)
    for observations_ in (views, [views[0], views[0][::-1]] * 10, [None] * len(rows)):
        r = _solve(SIZE, rows, observations_, GRID, None)
        assert r["status"] == "insufficient" and r["warnings"]
        assert "K" not in r and "distortion" not in r
        with pytest.raises(ValueError):
            Camera.read(r)


def test_duplicated_or_missing_test_views_never_promote_training_images():
    rows, uv = observations()
    a = _solve(SIZE, rows, uv, GRID, None)
    uv[16:] = [uv[0], uv[1][::-1], None, None]
    b = _solve(SIZE, rows, uv, GRID, None)
    assert a["K"] == b["K"] and a["selection"] == b["selection"]
    assert b["status"] == "review"
    assert b["holdout"]["usable"] == b["holdout"]["checks"] == 0
    assert b["holdout"]["views"][1]["duplicate_of"] == 1


def test_cli_folder_roundtrip_and_new_view(tmp_path):
    data = tmp_path / "images"
    data.mkdir()
    for i in range(17):
        assert cv.imwrite(str(data / f"{i:02d}.png"), board(i))
    out = tmp_path / "lens"
    args = ["target", str(data), "--out", str(out), "--square-mm", "20", "--budget-mm", ".001"]
    assert main(args) == 2
    result = out / "result.json"
    model = Camera.read(result)
    np.testing.assert_allclose(model.focal, np.diag(K)[:2], rtol=0.04)
    assert (out / "report.html").exists()
    checks = json.loads((out / "checks.json").read_text())
    assert checks["usable"] >= 2 and checks["status"] == "exceeded"
    raw = result.read_bytes()
    parsed = json.loads(raw)
    assert checks["target"]["model"] == parsed["selected_model"]
    assert checks["target"]["opencv"] == parsed["opencv"]
    assert checks["target"]["retained"] == len(parsed["fit"]["rows"])
    assert checks["target"]["fold_focal_span"] >= 0
    assert main(args) == 1
    assert raw == result.read_bytes()
    assert verify_board(result, [board(20)], grid=GRID)["usable"] == 1


def test_board_video(tmp_path):
    path = tmp_path / "input.avi"
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 12, SIZE)
    if not writer.isOpened():
        pytest.skip("No MJPEG encoder available")
    try:
        for i in range(17):
            writer.write(cv.cvtColor(board(i), cv.COLOR_GRAY2BGR))
    finally:
        writer.release()
    result = calibrate_board(path, grid=GRID)
    assert result["sampled"] == 17 and result["holdout"]["usable"] >= 2
    np.testing.assert_allclose(Camera.read(result).focal, np.diag(K)[:2], rtol=0.05)


@pytest.mark.parametrize(
    "kw",
    [
        {"grid": (2, 9)},
        {"grid": None},
        {"square_mm": "31"},
        {"grid": (True, 4)},
        {"frames": 90},
        {"frames": False},
        {"square_mm": -1},
        {"square_mm": np.inf},
        {"budget_mm": 1},
        {"square_mm": 1, "budget_mm": float("nan")},
        {"color_order": "unknown"},
    ],
)
def test_bad_arguments(kw):
    with pytest.raises(ValueError):
        calibrate_board([], **kw)


def test_unreadable_or_mixed_resolution_inputs(tmp_path):
    with pytest.raises(ValueError, match="No calibration"):
        calibrate_board(tmp_path)
    with pytest.raises(ValueError, match="dimensions"):
        calibrate_board([board(0), board(1)[:, :-10]])
    out = tmp_path / "lens"
    assert cv.imwrite(str(tmp_path / "blank.png"), np.zeros((120, 160), dtype=np.uint8))
    assert main(["target", str(tmp_path), "--out", str(out)]) == 2
    assert json.loads((out / "result.json").read_text())["status"] == "insufficient"
    assert not (out / "report.html").exists()


def test_exact_duplicate_input_and_stream_cap():
    def images():
        for i in range(16):
            yield str(i), board(0)
        raise RuntimeError("iterator read too far")

    r = calibrate_board(images(), frames=16)
    assert r["status"] == "insufficient" and r["development"] == 1
    assert r["views"][-1]["reason"] == "Repeated image"
    assert r["views"][-1]["duplicate_of"] == 0


def test_robust_rejection_uses_training_errors_only():
    rows, detections = observations()
    detections[6] = detections[6].copy()
    detections[6][19] += [25, -18]
    answer = _solve(SIZE, rows, detections, GRID, None)
    assert 6 in answer["fit"]["rejected"]
    assert 6 in answer["opencv"]["fit_rows"]
    assert answer["views"][6]["used_for_fit"] is False
    assert all(v["index"] >= 16 for v in answer["holdout"]["views"])


def test_tangential_terms_and_k3_survive_the_camera_round_trip():
    distortion = np.array([-0.20, 0.04, 0.003, -0.003, 0.22])
    xyz = np.c_[XY - XY.mean(0), np.zeros(len(XY))]
    uv = [
        cv.projectPoints(xyz, *pose(i), K, distortion)[0][:, 0].astype(np.float32)
        for i in range(20)
    ]
    answer = _solve(SIZE, [dict(frame=str(i)) for i in range(20)], uv, GRID, None)
    lens = Camera.read(json.loads(json.dumps(answer, allow_nan=False)))
    assert answer["selected_model"] == "brown5"
    np.testing.assert_allclose(lens.K, K, atol=1e-3)
    np.testing.assert_allclose(lens.distortion, distortion, atol=1e-3)
    assert answer["holdout"]["error"]["maximum"] < 0.0001
