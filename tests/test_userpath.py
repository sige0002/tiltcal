"""Exercise calibration reuse and live workspace checks across the public API and CLI."""

import hashlib
import json

import cv2 as cv
import numpy as np
import pytest

from tiltcal import Camera, solve, verify_board
from tiltcal.cli import main
from tiltcal.session import _attach_repeat


def _digest(im):
    return hashlib.sha256(im.tobytes()).hexdigest()


def _board(offset):
    im = np.full((480, 640), 207, np.uint8)
    cells = (np.indices((7, 10)).sum(axis=0) % 2).astype(np.uint8)
    x = 145 + offset
    im[110:355, x : x + 350] = np.kron(cells, np.full((35, 35), 255, np.uint8))
    return im


def _lens():
    return dict(
        schema="tiltcal.work.v1",
        status="candidate",
        width=640,
        height=480,
        params=[570.0, 570.0, 319.5, 239.5, 0.0, 0.0],
    )


def test_verify_excludes_fit_selection_holdout_and_duplicate_checks(tmp_path):
    training, tuning, held, fresh = [_board(x) for x in (0, 12, -8, 55)]
    result = dict(
        schema="tiltcal.target.v1",
        status="candidate",
        K=Camera.read(_lens()).K.tolist(),
        distortion=[0.0] * 5,
        image_size=[640, 480],
        views=[
            dict(role="development", used_for_fit=True, sha256_gray=_digest(training)),
            dict(role="development", used_for_fit=False, sha256_gray=_digest(tuning)),
            dict(role="holdout", sha256_gray=_digest(held)),
        ],
    )
    path = tmp_path / "result.json"
    path.write_text(json.dumps(result))
    checks = verify_board(path, [training, tuning, held, fresh, fresh.copy()])
    assert checks["sampled"] == 5 and checks["usable"] == 1 and checks["checks"] == 27
    assert [i for i, row in enumerate(checks["views"]) if "result" in row] == [3]
    assert checks["views"][4]["duplicate_of"] == 3
    assert any("Excluded 4" in msg for msg in checks["warnings"])
    src = tmp_path / "renamed.png"
    assert cv.imwrite(str(src), training)
    out = tmp_path / "report"
    assert main(["verify", str(path), str(src), "--strict", "--out", str(out)]) == 2
    check = json.loads((out / "checks.json").read_text())
    assert check["status"] == "insufficient" and check["checks"] == 0
    assert "calibration" in check["views"][0]["reason"]


@pytest.mark.parametrize("command", ["solve", "work"])
def test_sample_hashes_match_file_folder_and_array_pixels(tmp_path, command):
    folder = tmp_path / "stills"
    folder.mkdir()
    rgb = np.full((120, 150, 3), [193, 145, 121], np.uint8)
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    for i in range(8):
        assert cv.imwrite(str(folder / f"{i}.png"), rgb[:, :, ::-1])
    out = tmp_path / "out"
    assert main([command, str(folder), "--frames", "8", "--out", str(out)]) == 0
    result = json.loads((out / "cam-01" / "result.json").read_text())
    assert result["frame_sha256_gray"] == [_digest(gray)] * 8
    if command == "solve":
        frames = (rgb for _ in range(8))
        assert solve(frames, check_gray=True)["frame_sha256_gray"] == result["frame_sha256_gray"]
    camera = _lens() | dict(width=150, height=120, frame_sha256_gray=result["frame_sha256_gray"])
    report = verify_board(camera, folder / "0.png")
    assert report["views"][0]["reason"] == "Lens estimation image"


@pytest.mark.parametrize("shared", [0, 1, 4, 8])
def test_repeat_overlap_is_reported_without_claiming_identical_fits_are_evidence(shared):
    def entry(name, indices):
        return dict(
            name=name,
            result=_lens()
            | dict(
                flags=[],
                frame_sha256_gray=[str(i) for i in indices],
                projection=dict(depth_mm=500, budget_mm=None),
            ),
        )

    rows = [entry("A", range(8)), entry("B", range(8 - shared, 16 - shared))]
    _attach_repeat(rows)
    for row in rows:
        r = row["result"]
        comparison = r["projection"]["repeat"]
        if shared >= 4:
            assert comparison is None and r["status"] == "review"
            assert any("separate recording" in note for note in r["flags"])
        else:
            assert r["status"] == "candidate" and comparison["max_mm"] == 0
            assert comparison.get("shared_frames", 0) == shared
            assert bool(r.get("repeat_notice")) == bool(shared)


@pytest.mark.parametrize(
    "model,coefficients,u",
    [
        ("plumb_bob", [-1.61543069, 0.77245931, 0.0, 0.0], 393.0),
        ("equidistant", [-1.66260336, 0.79234475, 0.0, 0.0], 337.0),
    ],
)
def test_reprojection_alone_does_not_establish_a_valid_workspace_ray(model, coefficients, u):
    K = [[100, 0, 300], [0, 100, 240], [0, 0, 1]]
    camera = Camera(K, coefficients, (640, 480), model)
    center = [[305, 240]]
    np.testing.assert_allclose(camera.project(camera.rays(center)), center, atol=1e-5)
    # Both inversions return a finite point on the outer branch in OpenCV.
    with pytest.raises(ValueError, match="inversion"):
        camera.rays([[u, 240]])
