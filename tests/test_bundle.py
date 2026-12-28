"""Geometry checks independent of any recorded camera, plus a public CLI smoke test."""

import json

import cv2 as cv
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tiltcal import analyze
from tiltcal.adjust import Lens, State, _derivatives, fit, focal_sensitivity, project
from tiltcal.bundle import _native
from tiltcal.cli import main
from tiltcal.reconstruct import _rays, errors, triangulate
from tiltcal.tracks import _assemble
from tiltcal.work_demo import TRUTH


def test_camera_against_opencv_and_finite_differences():
    k = Lens((720, 512), 478.0, -0.62, -12.0, 8.0, 0.26)
    xyz = np.array([[0.59, -0.35, 1.4], [-0.43, 0.37, 1.2], [-1.0, 0.9, 2.4]])
    truth = cv.projectPoints(xyz, np.zeros(3), np.zeros(3), k.K, np.array([k.k1, k.k2, 0.0, 0.0]))[
        0
    ][:, 0]
    np.testing.assert_allclose(project(xyz, k), truth)
    np.testing.assert_allclose(_rays(truth, k), xyz / xyz[:, 2:])
    pose, lens = _derivatives(xyz, k, 5)

    def perturb(d):
        shift = Rotation.from_rotvec(d[:3]).apply(xyz) + d[3:6]
        return project(shift, k.step(d[6:]))

    eps = 2e-6
    numeric = np.stack([(perturb(d) - perturb(-d)) / (2 * eps) for d in eps * np.eye(11)], axis=2)
    np.testing.assert_allclose(np.concatenate((pose, lens), axis=2), numeric, atol=1e-6)
    assert k.covers_sensor()
    assert not Lens((720, 512), 478.0, -0.9).covers_sensor()


def test_working_resize_accounts_for_pixel_centers():
    k = Lens((960, 641), 590.0, -0.3, 8.0, -5.0, 0.08)
    f, g, x, y, a, b = _native(k, (1536, 1025))
    assert (f, g) == pytest.approx((590 * 1.6, 590 * 1025 / 641))
    assert (x, y) == pytest.approx((488 * 1.6 - 0.5, 315.5 * 1025 / 641 - 0.5))
    assert (a, b) == pytest.approx((k.k1, k.k2))


def scene(turn=True):
    rng = np.random.default_rng(94)
    lens = Lens((800, 600), 575.0, -0.27, 12.0, -8.0, 0.12)
    pts = rng.uniform([-1.1, -0.8, 2.1], [1.1, 0.8, 4.2], (420, 3))
    angle = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    omega = np.stack((0.2 * np.sin(2 * angle), 0.31 * np.sin(angle), 0.15 * np.cos(angle)), 1)
    rot = Rotation.from_rotvec(omega * int(turn)).as_matrix()
    cen = np.stack((0.28 * np.sin(angle), 0.35 * np.cos(angle), 0.12 * np.cos(3 * angle)), 1)
    shift = -(rot @ cen[:, :, None])[:, :, 0]
    xy = np.stack([project(pts @ r.T + t, lens) for r, t in zip(rot, shift)])
    valid = ((xy > 0) & (xy < lens.size)).all(2)
    xy[~valid] = np.nan
    return State(lens, rot, shift, pts), xy, valid


def test_schur_recovers_off_axis_intrinsics_and_unknown_structure():
    true, xy, mask = scene()
    initial = State(Lens((800, 600), 544.0), true.R, true.t, true.X)
    trial = fit(initial, xy, mask, count=5, steps=40, sigma=1.0, regularize=0.0)
    np.testing.assert_allclose(trial.lens.params, true.lens.params, atol=0.003)
    assert np.median(errors(trial, xy)[mask]) < 0.001
    assert initial.lens.f == 544.0
    np.testing.assert_array_equal(true.R[0], trial.R[0])
    assert focal_sensitivity(trial, mask, 5) < 1
    assert focal_sensitivity(trial, mask, 5) > 0


def test_translation_only_is_unobservable_with_free_structure():
    state, _, mask = scene(False)
    gain = focal_sensitivity(state, mask, 5)
    assert gain is None or gain > 100


def test_triangulation_rejects_spurious_observation_and_zero_baseline():
    s, xy, mask = scene()
    j = np.flatnonzero(mask.all(0))[0]
    xy[1, j] += [40, 35]
    model, keep = triangulate(s, xy)
    assert keep[:, j].sum() == len(xy) - 1
    assert not keep[1, j]
    np.testing.assert_allclose(model.X[j], s.X[j], atol=1e-5)
    s.t[:] = 0
    pure = np.stack([project(s.X @ r.T, s.lens) for r in s.R])
    _, keep = triangulate(s, pure)
    assert not keep.any()


def test_conflicting_matches_cannot_overwrite_a_track_node():
    features = [(np.array([[n, 0], [n, 1]]),) for n in range(3)]
    edges = [
        (0.4, (0, 0), (1, 0)),
        (0.6, (1, 0), (2, 0)),
        (0.4, (2, 0), (0, 0)),
        (0.2, (1, 0), (0, 1)),
    ]
    actual = _assemble(features, edges, 3)
    assert actual.shape == (3, 1, 2)
    np.testing.assert_array_equal(actual[:, 0, 1], np.zeros(3))


def test_short_or_untextured_bundle():
    blank = [(str(i), np.zeros((128, 142), np.uint8)) for i in range(8)]
    for src in (blank[:6], blank):
        r = analyze(src, geometry="bundle")
        assert r["status"] == "insufficient" and r["params"] is None
    with pytest.raises(ValueError, match="positive"):
        analyze(blank, geometry="bundle", budget_mm=-1)


def test_bundle_cli_with_a_fixed_control(tmp_path):
    out = tmp_path / "bundle"
    assert (
        main(
            [
                "work",
                "demo",
                "--geometry",
                "bundle",
                "--strict",
                "--frames",
                "12",
                "--out",
                str(out),
            ]
        )
        == 2
    )
    a, b = [e["result"] for e in json.loads((out / "session.json").read_text())["cameras"]]
    assert b["status"] == "insufficient" and b["evidence"]["stationary_pairs"] > 0
    assert a["status"] == "candidate"
    assert len(a["sensitivity"]) == 4
    assert a["projection"]["reference"]["max_mm"] < 4
    assert (out / "cam-01" / "candidate.yaml").exists()
    assert not (out / "cam-02" / "candidate.yaml").exists()
    assert a["candidates"][0]["heldout_tracks"] >= 7
    assert a["evidence"]["landmarks"] >= 100
    np.testing.assert_allclose(a["params"][:4], TRUTH[:4], atol=2)
    assert (out / "report.html").is_file()


def test_failed_lm_updates_are_not_evidence_for_stability(monkeypatch):
    from tiltcal.bundle import _refits

    def singular(*args, **kwargs):
        raise np.linalg.LinAlgError("Synthetic failed update")

    state, xy, mask = scene()
    monkeypatch.setattr(np.linalg, "solve", singular)
    assert _refits(state, xy, mask, state.lens.size, 5) == []


def test_gray_check_on_single_pass_iterator_retains_primary_and_refuses_yaml(monkeypatch, tmp_path):
    from tiltcal import analyze_many, bundle, save_session
    from tiltcal.diagnostics import check_projection

    calls = []

    def frames():
        shared = np.empty((100, 120), np.uint8)
        for i in range(8):
            shared.fill(i * 2 + 1)
            yield str(i), shared

    def solve(stream, *, reference, depth_mm, budget_mm):
        samples = list(stream)
        calls.append([int(frame[0, 0]) for name, frame in samples])
        p = (
            [100.0, 100.0, 59.5, 49.5, 0.0, 0.0]
            if len(calls) == 1
            else [180.0, 180.0, 59.5, 49.5, 0.0, 0.0]
        )
        result = dict(
            schema="tiltcal.work.v1",
            geometry="bundle",
            model_name="Pinhole",
            width=120,
            height=100,
            params=p,
            frames=[s for s, _ in samples],
            flags=[],
            guidance=[],
            status="candidate",
            sensitivity=[p] * 4,
            candidates=[dict(name="Pinhole", params=p, score=0.0)],
        )
        result["projection"], _ = check_projection(result, depth_mm=depth_mm, budget_mm=budget_mm)
        return result

    monkeypatch.setattr(bundle, "analyze", solve)
    session = analyze_many({"test": frames()}, geometry="bundle", check_gray=True)
    result = session["cameras"][0]["result"]
    assert calls == [list(range(1, 16, 2)), list(range(0, 16, 2))]
    assert result["status"] == "review"
    assert result["params"][0] == 100.0
    assert result["quantization_check"]["focal_change_pct"] == pytest.approx(80.0)
    assert result["projection"]["quantization"]["max_mm"] > 10.0
    save_session(session, tmp_path)
    assert not list(tmp_path.rglob("*.yaml"))
    with pytest.raises(ValueError, match="bundle"):
        analyze([], geometry="plane", check_gray=True)


def test_reference_is_read_only_after_reconstruction(monkeypatch):
    from tiltcal import bundle, camera_info

    sequence = [(str(i), np.full((128, 142), i, np.uint8)) for i in range(10)]

    def intercept(images, facts):
        assert all(a.shape == (128, 142) for a in images)
        assert facts == {}
        return np.zeros((10, 50, 2)), facts

    def end(*args):
        p = [100.0, 100.0, 70.5, 63.5, 0.0, 0.0]
        return dict(
            geometry="bundle",
            width=142,
            height=128,
            params=p,
            sensitivity=[p] * 4,
            candidates=[dict(name="fixed", params=p, score=0.0)],
            flags=[],
            guidance=[],
        )

    monkeypatch.setattr(bundle, "build", intercept)
    monkeypatch.setattr(bundle, "_initialize", lambda xy, size, facts: (None, None, xy))
    monkeypatch.setattr(bundle, "_report", end)
    foreign = camera_info(dict(width=142, height=128, params=[150.0, 150.0, 70.5, 63.5, 0.0, 0.0]))
    a = analyze(sequence, geometry="bundle", budget_mm=10.0)
    b = analyze(sequence, geometry="bundle", reference=foreign, budget_mm=10.0)
    assert a["params"] == b["params"] and a["candidates"] == b["candidates"]
    assert a["status"] == "candidate" and b["status"] == "review"
    assert b["projection"]["reference"]["max_mm"] > 10
