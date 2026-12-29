"""Integration, failure paths and the interpretation of metric checks."""

import json

import cv2 as cv
import numpy as np
import pytest
import yaml

from tiltcal import analyze, analyze_many, camera_info, save_session
from tiltcal.cli import main
from tiltcal.demo import render
from tiltcal.diagnostics import check_projection
from tiltcal.matches import _clip
from tiltcal.session import html
from tiltcal.stream import _stills
from tiltcal.work_demo import TRUTH, sequence


def result(f=500.0, cx=319.5):
    p = [f, f, cx, 239.5, 0.0, 0.0]
    return dict(
        params=p,
        width=640,
        height=480,
        sensitivity=[p] * 4,
        candidates=[dict(name="pinhole", params=p, score=0.0)],
    )


def test_reference_does_not_disappear_when_refits_agree(tmp_path):
    r = result()
    ref = camera_info(result(cx=339.5))
    source = tmp_path / "compare.yaml"
    source.write_text(yaml.safe_dump(ref))
    p, flags = check_projection(r, depth_mm=500.0, reference=source, budget_mm=10.0)
    assert p["refits"]["max_mm"] == 0
    np.testing.assert_allclose(p["reference"]["grid_mm"], 20.0)
    assert len(flags) == 1 and "reference" in flags[0]
    p, _ = check_projection(r, depth_mm=250.0, reference=ref)
    assert p["reference"]["max_mm"] == pytest.approx(10.0)
    ref["image_width"] = 800
    with pytest.raises(ValueError, match="resolution"):
        check_projection(r, reference=ref)
    ref["image_width"] = 640
    ref["distortion_model"] = "equidistant"
    with pytest.raises(ValueError, match="Unsupported"):
        check_projection(r, reference=ref)


def test_models_compared_at_equal_training_support():
    d = result(1000.0)
    d["candidates"] = [
        dict(name=name, params=result(600.0)["params"], score=score)
        for name, score in [("A", 0.05), ("B", 0.06)]
    ]
    p, flags = check_projection(d)
    assert p["models"]["max_mm"] == 0.0
    assert p["split"]["max_mm"] > 100
    assert any("all tracks" in f for f in flags)


def test_demo_with_motion_and_stationary_foreground(tmp_path):
    out = tmp_path / "session"
    assert main(["work", "demo", "--frames", "16", "--strict", "--out", str(out)]) == 2
    data = json.loads((out / "session.json").read_text())
    a, b = [e["result"] for e in data["cameras"]]
    assert a["runtime"]["opencv"] == cv.__version__
    assert a["status"] == "candidate"
    np.testing.assert_allclose(a["params"][:4], TRUTH[:4], atol=6)
    assert a["projection"]["reference"]["max_mm"] < 6
    assert b["status"] == "insufficient" and b["params"] is None
    assert b["evidence"]["stationary_pairs"] > 0
    assert (out / "cam-01" / "candidate.yaml").is_file()
    assert not list((out / "cam-02").glob("*.yaml"))
    assert main(["work", "demo", "--out", str(out)]) == 1
    data["cameras"][1]["name"] = "</script><iframe src=evil>"
    assert "<iframe" not in html(data)
    assert "__SESSION_DATA__" not in html(data)


def test_video_window_and_png_share_pixels(tmp_path):
    rng = np.random.default_rng(3)
    path = tmp_path / "movie.avi"
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    if not writer.isOpened():
        pytest.skip("OpenCV build has no MJPEG writer")
    for _ in range(25):
        writer.write(rng.integers(0, 256, (120, 160, 3), dtype=np.uint8))
    writer.release()
    saved = list(_clip(path, 8, 0.5, 1.0))
    assert [saved[0][0], saved[-1][0]] == ["5", "14"]
    reader = cv.VideoCapture(str(path))
    for i in range(15):
        ok, image = reader.read()
        assert ok
        if i >= 5:
            assert cv.imwrite(str(tmp_path / f"{i:02d}.png"), image)
    reader.release()
    for (_, a), (_, b) in zip(saved, _stills(tmp_path, 8)):
        np.testing.assert_array_equal(a, b)


def test_crop_is_selected_without_a_camera_hint(tmp_path):
    render(tmp_path / "plane")
    images = (
        (str(i), cv.imread(str(p), 0)[:, 160:])
        for i, p in enumerate(sorted((tmp_path / "plane").glob("*.png")))
    )
    r = analyze(images, geometry="auto", frames=12)
    assert r["geometry"] == "plane"
    assert "+center" in r["model_name"]
    np.testing.assert_allclose(r["params"][:4], [685.0, 685.0, 239.5, 299.5], atol=3)


def test_repeat_checks_both_inputs_and_withholds_on_failure(tmp_path):
    session = analyze_many({"first": sequence(12), "second": sequence(12, True)}, repeat=True)
    assert [e["result"]["status"] for e in session["cameras"]] == ["review", "insufficient"]
    assert "repeat" in session["cameras"][0]["result"]["projection"]
    save_session(session, tmp_path / "failure")
    assert not list((tmp_path / "failure").rglob("*.yaml"))
    with pytest.raises(ValueError, match="empty"):
        save_session(session, tmp_path / "failure")


def test_malformed_source_keeps_other_rows(tmp_path):
    folder = tmp_path / "empty"
    folder.mkdir()
    out = tmp_path / "out"
    assert main(["work", str(tmp_path / "missing"), str(folder), "--out", str(out)]) == 1
    data = json.loads((out / "session.json").read_text())
    assert [c["result"]["status"] for c in data["cameras"]] == ["error", "insufficient"]
    assert (
        main(["work", str(folder), "--repeat", str(folder), "--out", str(tmp_path / "another")])
        == 1
    )
    for kwargs in (
        {"frames": 81},
        {"frames": 7},
        {"depth_mm": float("nan")},
        {"geometry": "sphere"},
        {"budget_mm": 0},
    ):
        with pytest.raises(ValueError):
            analyze([], **kwargs)


def test_one_bit_guard_keeps_original_and_detects_disagreement():
    from tiltcal.stream import _probe

    base = result()
    base.update(status="candidate", frames=["0"], flags=[])
    base["projection"], _ = check_projection(base, budget_mm=10.0)
    alternate = result(f=420.0) | dict(status="candidate", frames=["0"], flags=[])
    _probe(base, alternate)
    assert base["params"][0] == 500
    assert base["quantization_check"]["focal_change_pct"] == pytest.approx(16.0)
    assert any("quantization" in flag for flag in base["flags"])
    assert base["projection"]["quantization"]["max_mm"] > 10.0


def test_repeat_budget_applies_to_both_recordings():
    from tiltcal.session import _attach_repeat

    a, b = result(), result(cx=340.0)
    for r in (a, b):
        r.update(status="candidate", flags=[], frames=["0"])
        r["projection"], _ = check_projection(r, budget_mm=10.0)
    _attach_repeat([dict(name=name, result=r) for name, r in (("one", a), ("two", b))])
    assert a["status"] == b["status"] == "review"
    assert b["repeat_name"] == "one"
    assert a["projection"]["repeat"]["max_mm"] == pytest.approx(20.5)


def test_compare_target_camera_and_full_resolution(tmp_path):
    import json

    from tiltcal import Camera

    cam = Camera.read(result())
    target = dict(K=cam.K.tolist(), distortion=cam.distortion.tolist(), image_size=cam.size)
    path = tmp_path / "result.json"
    path.write_text(json.dumps(target))
    for ref in [path, target, cam, result(), camera_info(result())]:
        diff, _ = check_projection(result(), reference=ref)
        assert diff["reference"]["max_mm"] < 1e-9
    with pytest.raises(ValueError, match="resolution"):
        check_projection(result(), reference=Camera.read(cam.K))
