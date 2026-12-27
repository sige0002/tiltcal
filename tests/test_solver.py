import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tiltcal import Insufficient, camera_info, fit
from tiltcal.solver import _apply, _map


def planar(f=(700.0, 700.0), pp=(499.5, 399.5), roll=False, noise=0.0):
    rng = np.random.default_rng(1)
    pairs = []
    for i in range(11):
        p = rng.uniform([0, 0], [1000, 800], (200, 2))
        x = np.column_stack(((p - pp) / f, np.ones(len(p))))
        rvec = [0, 0, i * 0.42] if roll else rng.uniform(-0.25, 0.25, 3)
        rot = Rotation.from_rotvec(rvec).as_matrix()
        shift = rng.uniform(-0.2, 0.2, 3)
        y = x @ (rot + np.outer(shift, [0.1, 0.25, 1.0])).T
        q = f * y[:, :2] / y[:, 2:3] + pp
        keep = ((q > 0) & (q < [1000, 800])).all(axis=1)
        dst = q[keep] + np.random.default_rng(i).normal(0, noise, q[keep].shape)
        pairs.append((p[keep], dst))
    return pairs


def test_rectified_free_aspect_ratio():
    d = fit(planar((970, 840)), (1000, 800), square=False, pinhole=True)
    np.testing.assert_allclose(d["params"], [970, 840, 499.5, 399.5, 0, 0], atol=0.02)
    assert not d["flags"]
    assert len(d["sensitivity"]) == 3


def test_crop_model_mismatch():
    p = planar(pp=(599.0, 360.0))
    bad = fit(p, (1000, 800))
    assert bad["flags"]
    ok = fit(p, (1000, 800), centered=False)
    np.testing.assert_allclose(ok["params"], [700, 700, 599, 360, 0, 0], atol=0.04)


def test_roll_and_translation_leave_focal_ambiguous():
    d = fit(planar(f=(1350, 1350), roll=True, noise=0.1), (1000, 800))
    assert d["median_px"] < 0.3
    assert any("optical axis" in note for note in d["flags"])


@pytest.mark.parametrize("k1,k2", [(0.7, 0.0), (-0.31, 0.12), (0.0, 0.0), (0.1, -0.03)])
def test_radial_roundtrip(k1, k2):
    k = np.array([0.5, 0.5, 0.01, 0.02, k1, k2])
    p = np.random.default_rng(1).uniform([-0.49, -0.39], [0.49, 0.39], (200, 2))
    np.testing.assert_allclose(_apply(_map(p, k), k), p, atol=1e-8)


def test_corrupt_or_static_pairs():
    with pytest.raises(Insufficient):
        fit([], (800, 600))
    a = np.arange(24.0).reshape(-1, 2)
    with pytest.raises(Insufficient, match="little change"):
        fit([(a, a)] * 8, (800, 600))
    with pytest.raises(ValueError, match="finite"):
        fit([(a, a * np.nan)] * 5, (800, 600))
    with pytest.raises(ValueError):
        fit([(a, a[:-1])] * 5, (800, 600))


def test_ros_crop_and_resize():
    raw = dict(width=640, height=480, params=[500, 490, 319.5, 239.5, -0.08, 0.01])
    info = camera_info(raw, crop=(100, 80, 400, 320), resize=(200, 80))
    np.testing.assert_allclose(
        info["camera_matrix"]["data"], [250, 0, 109.5, 0, 122.5, 39.5, 0, 0, 1]
    )
    assert info["distortion_coefficients"]["data"] == [-0.08, 0.01, 0, 0, 0]
    assert info["projection_matrix"]["data"] == [250, 0, 109.5, 0, 0, 122.5, 39.5, 0, 0, 0, 1, 0]
    assert camera_info(raw)["image_width"] == 640
    with pytest.raises(ValueError):
        camera_info(raw, crop=(1, 0, 640, 480))
    with pytest.raises(ValueError):
        camera_info(raw, resize=(-1, 480))
