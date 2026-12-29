"""Known two-camera geometry with independently shuffled board orientations."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from tiltcal import Camera, calibrate_pair, save_pair
from tiltcal.cli import main
from tiltcal.pair import _sources


def rig(monkeypatch, grid=(9, 6), wide=False, terms=None, count=15):
    K = np.array([[385.0, 0, 319.5], [0, 385.0, 239.5], [0, 0, 1]])
    a = Camera(K, [-0.08, 0.005, 0.0, 0.0, 0.0], (640, 480))
    b = Camera(K, [0.85], (640, 480), "fov") if wide else a
    if terms:
        d = [
            -0.12,
            0.02,
            0.002,
            -0.002,
            0.003,
            0.18,
            -0.04,
            0.02,
            0.005,
            -0.02,
            0.02,
            -0.01,
            0.03,
            -0.04,
        ]
        a, b = [Camera(K, d[:n], (640, 480)) for n in terms]
    pixels = {}
    board = np.indices(grid[::-1])[::-1].reshape(2, -1).T.astype(float)
    board -= board.mean(axis=0)
    xyz = np.c_[board, np.zeros(len(board))]
    R = cv.Rodrigues(np.array([0.02, 0.05, -0.08]))[0]
    t = np.array([-1.4, 0.3, 0.1])
    streams = [[], []]
    for i in range(count):
        angle = np.array([0.25 * np.cos(0.81 * i), 0.5 * np.sin(i), -0.1 + 0.1 * i])
        X = xyz @ cv.Rodrigues(angle)[0].T + [1.1 * np.sin(i), -0.5 * np.cos(i), 13 + i % 4]
        for j, p in enumerate((a.project(X), b.project(X @ R.T + t))):
            key = 100 * j + i
            img = np.full((480, 640), key, np.uint8)
            streams[j].append(img)
            turn = i % (4 if grid[0] == grid[1] else 2)
            if j:
                p = np.rot90(
                    p.reshape(*grid[::-1], 2), turn if grid[0] == grid[1] else 2 * turn
                ).reshape(-1, 2)
            pixels[key] = np.ascontiguousarray(p, np.float32)
    monkeypatch.setattr("tiltcal.pair.corners", lambda gray, grid: pixels[int(gray[0, 0])])
    return streams, (a, b), np.c_[R, t]


@pytest.mark.parametrize("grid,wide", [((9, 6), False), ((6, 6), False), ((9, 6), True)])
def test_transfer_direction_order_and_units(monkeypatch, grid, wide, tmp_path):
    streams, cameras, T = rig(monkeypatch, grid, wide)
    r = calibrate_pair(*streams, grid=grid, cameras=cameras, square_mm=23)
    assert r["status"] == "candidate" and r["reserved"] == 3
    T[:, 3] *= 23
    np.testing.assert_allclose(np.array(r["right_from_left"])[:3], T, atol=0.001)
    assert r["translation_unit"] == "mm" and r["error_px"]["maximum"] < 0.001
    assert r["checks"] == 6 * np.prod(grid)
    save_pair(r, tmp_path)
    with pytest.raises(ValueError, match="empty"):
        save_pair(r, tmp_path)
    loaded = json.loads((tmp_path / "pair.json").read_text())
    assert loaded["views"][0]["role"] == "fit"
    assert loaded["views"][-1]["role"] == "check"
    # Prior fit and validation images cannot be used for another check.
    children = [tmp_path / f"{s}.json" for s in ["left", "right"]]
    again = calibrate_pair(*streams, grid=grid, cameras=children)
    assert again["checks"] == 0 and again["status"] == "review"


def test_swaps_are_reported_and_holdout_is_never_used_for_fit(monkeypatch):
    (a, b), cameras, T = rig(monkeypatch)
    b[3], b[8] = b[8], b[3]
    r = calibrate_pair(a, b, cameras=cameras)
    assert r["status"] == "review" and set(r["fit_indices"]) == set(range(12)) - {3, 8}
    assert r["views"][3]["reason"] == "Inconsistent pair geometry"
    np.testing.assert_allclose(np.array(r["right_from_left"])[:3], T, atol=0.001)
    b[13], b[14] = b[14], b[13]
    changed = calibrate_pair(a, b, cameras=cameras, budget_px=0.1)
    np.testing.assert_array_equal(changed["right_from_left"], r["right_from_left"])
    assert changed["error_px"]["maximum"] > 2
    assert any("budget" in w for w in changed["warnings"])


def test_numeric_pairing_and_invalid_inputs(tmp_path, monkeypatch):
    (a, b), cameras, _ = rig(monkeypatch)
    left, right = tmp_path / "a", tmp_path / "b"
    left.mkdir()
    right.mkdir()
    for i, (p, q) in enumerate(zip(a, b, strict=True)):
        assert cv.imwrite(str(left / f"A{i}.png"), p)
        assert cv.imwrite(str(right / f"B{i:02}.png"), q)
    K = tmp_path / "camera.json"
    K.write_text(
        json.dumps(
            dict(
                K=cameras[0].K.tolist(),
                distortion=cameras[0].distortion.tolist(),
                image_size=cameras[0].size,
            )
        )
    )
    args = [
        "pair",
        str(left),
        str(right),
        "--cameras",
        str(K),
        str(K),
        "--out",
        str(tmp_path / "result"),
    ]
    assert main(args + ["--strict"]) == 0
    assert main(args) == 1
    (left / "A0.png").unlink()
    with pytest.raises(ValueError, match="Unmatched"):
        calibrate_pair(left, right)
    with pytest.raises(ValueError, match="equal length"):
        calibrate_pair(a, b[:7], cameras=cameras)
    with pytest.raises(ValueError, match="Supply"):
        calibrate_pair(a, b, cameras=[K])
    with pytest.raises(ValueError):
        calibrate_pair(a, b, cameras=cameras, square_mm=-1)
    assert main(["pair", str(left), str(right)]) == 1
    with pytest.raises(ValueError):
        list(_sources(Path("a.mp4"), Path("b.mp4"), 30, "rgb"))


def test_same_sensor_cannot_be_both_cameras(monkeypatch, tmp_path):
    (a, b), cameras, _ = rig(monkeypatch)
    K = cameras[1].K.copy()
    K[0, 2] += 1
    wrong = Camera(K, cameras[0].distortion, cameras[0].size)
    with pytest.raises(ValueError, match="matched board"):
        calibrate_pair(a, a, cameras=(cameras[0], wrong))
    empty = tmp_path / "empty.json"
    empty.write_text("null")
    with pytest.raises(ValueError, match="empty"):
        calibrate_pair(a, b, cameras=(empty, empty))
    for label, frames in [("left", a), ("right", b)]:
        path = tmp_path / label
        path.mkdir()
        for i, im in enumerate(frames, 1):
            assert cv.imwrite(str(path / f"{i}.png"), im)
    result = calibrate_pair(tmp_path / "left", tmp_path / "right", cameras=cameras)
    assert [r["left"] for r in result["views"][-3:]] == ["13.png", "14.png", "15.png"]


@pytest.mark.parametrize("terms", [(5, 8), (8, 8), (12, 5), (12, 12), (5, 14), (14, 14)])
def test_extended_lens_models_stay_fixed(monkeypatch, terms):
    streams, cameras, T = rig(monkeypatch, terms=terms)
    result = calibrate_pair(*streams, cameras=cameras)
    np.testing.assert_allclose(np.array(result["right_from_left"])[:3], T, atol=1e-4)
    assert result["error_px"]["maximum"] < 0.001


def test_check_copy_and_crossed_histories(monkeypatch):
    (a, b), cameras, _ = rig(monkeypatch)
    original = calibrate_pair(a, b, cameras=cameras)
    crossed = calibrate_pair(a, b, cameras=original["cameras"][::-1])
    assert crossed["checks"] == 0
    assert all("history" in r["reason"] for r in crossed["views"][-3:])
    b[-1] = a[1]
    copy = calibrate_pair(a, b, cameras=cameras)
    assert copy["fit_indices"] == original["fit_indices"]
    np.testing.assert_array_equal(copy["right_from_left"], original["right_from_left"])
    assert "Identical" in copy["views"][-1]["reason"]
    assert copy["status"] == "review"


def test_one_bad_pair_is_visible_even_when_pooled_p95_is_low(monkeypatch):
    (a, b), cameras, _ = rig(monkeypatch, count=55)
    from tiltcal.pair import corners as pixels

    def shifted(gray, grid):
        p = pixels(gray, grid)
        return p + np.array([9.0, 0.0], np.float32) if int(gray[0, 0]) == 154 else p

    monkeypatch.setattr("tiltcal.pair.corners", shifted)
    result = calibrate_pair(a, b, cameras=cameras, frames=55)
    assert result["status"] == "review"
    assert any("pair 54" in w for w in result["warnings"])
    assert result["views"][-1]["left_to_right_px"]["p95"] > 8


def test_adjacent_pairs_that_also_fit_are_flagged_without_changing_pose(monkeypatch):
    # A fixed angular step about the board center is equivalent to an
    # additional camera transform. Even a synchronized observation is ambiguous.
    (a, b), _, _ = rig(monkeypatch)
    camera = Camera([[470.0, 0, 319.5], [0, 470.0, 239.5], [0, 0, 1]], np.zeros(5), (640, 480))
    cameras = (camera, camera)
    xy = np.indices((6, 9))[::-1].reshape(2, -1).T.astype(float)
    board = np.c_[xy - xy.mean(0), np.zeros(54)]

    def detection(gray, grid):
        side, i = divmod(int(gray[0, 0]), 100)
        r = cv.Rodrigues(np.array([0.0, np.radians(-35 + 5 * i), 0.0]))[0]
        return cameras[side].project(board @ r.T + [-1.5 * side, 0.0, 15.0]).astype(np.float32)

    monkeypatch.setattr("tiltcal.pair.corners", detection)
    result = calibrate_pair(a, b, cameras=cameras, budget_px=1.0, square_mm=25.0)
    assert result["status"] == "review"
    assert any("Shifting" in w for w in result["warnings"])
    assert result["error_px"]["maximum"] < 0.001
    assert abs(result["baseline"] - 37.5) < 0.001
    assert len(result["shift_tests"]) == 2
    for alternative in result["shift_tests"]:
        assert alternative["plausible"] and alternative["pairs"] == 11
        assert abs(alternative["rotation_delta_deg"] - 5) < 0.001
        assert alternative["translation_delta"] > 30
    b[-1] = a[0]
    again = calibrate_pair(a, b, cameras=cameras, square_mm=25.0)
    assert again["shift_tests"] == result["shift_tests"]
