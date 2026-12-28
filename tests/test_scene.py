import cv2 as cv
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tiltcal.matches import Pair
from tiltcal.scene import Geometry, Model, _residual, depth_support
from tiltcal.selection import _track_split, choose_scene


def simulate(k, n=18, sigma=0.04):
    rng = np.random.default_rng(75)
    w, h = 640, 480
    fx, fy, cx, cy, k1, k2 = k
    K = np.array([[float(fx), 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    D = np.array([float(k1), k2, 0.0, 0.0])

    def proj(X):
        return cv.projectPoints(X, np.zeros(3), np.zeros(3), K, D)[0][:, 0]

    out = []
    for i in range(n):
        X = rng.uniform([-1.4, -0.9, 1.2], [1.4, 0.9, 4], (500, 3))
        R = Rotation.from_rotvec(rng.uniform(-0.32, 0.32, 3)).as_matrix()
        t = rng.uniform(-0.45, 0.45, 3)
        a = proj(X)
        b = proj(X @ R.T + t)
        ok = ((a > 0) & (a < [w, h]) & (b > 0) & (b < [w, h])).all(axis=1)
        x, y = a[ok][:95], b[ok][:95]
        out.append(
            Pair(
                i,
                (i + 1) % n,
                x + sigma * rng.normal(size=x.shape),
                y + sigma * rng.normal(size=y.shape),
                0.8,
                0.24,
                0.13,
            )
        )
    return out


@pytest.mark.parametrize(
    "truth,model",
    [
        ([510.0, 510.0, 268.0, 265.0, -0.14, 0.028], "radial2+center"),
        ([490.0, 556.0, 346.0, 211.0, 0.0, 0.0], "pinhole+center+aspect"),
        ([330.0, 330.0, 319.5, 239.5, -0.17, 0.05], "radial2"),
    ],
)
def test_recover_from_independent_3d_point_clouds(truth, model):
    fit = choose_scene(simulate(truth), (640, 480), 18)
    assert fit["model_name"] == model
    np.testing.assert_allclose(fit["params"][:4], truth[:4], atol=2)
    np.testing.assert_allclose(fit["params"][4:], truth[4:], atol=0.02)
    assert len(fit["sensitivity"]) == 4
    assert min(p["depth_support"] for p in fit["pairs"]) > 0.8


def test_unused_frames_never_count_as_new_evidence():
    fit = choose_scene(simulate([510.0, 510.0, 319.5, 239.5, 0.0, 0.0]), (640, 480), 32)
    assert len(fit["sensitivity"]) < 4
    assert any("Incomplete time" in flag for flag in fit["flags"])


def test_reserved_tracks_do_not_share_pixels():
    xy = np.arange(80).reshape(40, 2)
    a, b, c = _track_split([(1, 2, xy, xy + 3), (2, 4, xy + 3, xy - 2), (4, 5, xy - 2, xy)])
    assert 2 <= a.sum() <= 30
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)


def test_unit_translation_and_jacobian_at_exact_fit():
    # At zero residual the Sampson denominator's derivative contributes zero.
    k = np.array([0.8, 0.82, 0.03, -0.06, -0.10, 0.021])
    rng = np.random.default_rng(47)
    X = rng.uniform([-0.3, -0.3, 1.0], [0.3, 0.3, 1.5], (36, 3))
    R = Rotation.from_rotvec([[0.12, -0.21, 0.11]]).as_matrix()
    t = np.array([[0.6, 0, 0.8]])
    K = np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1.0]])

    def project(X):
        return cv.projectPoints(X, np.zeros(3), np.zeros(3), K, np.r_[k[4:], 0.0, 0.0])[0].reshape(
            1, -1, 2
        )

    m = Model(True, 2, True)
    geom = Geometry(
        project(X), project(X @ R[0].T + t), np.ones((1, len(X)), bool), 640, np.zeros(2)
    )
    errors, J = _residual(geom, k, R, t, m)
    np.testing.assert_allclose(errors, 0, atol=1e-7)
    assert depth_support(geom, k, R, t)[0] > 0.99
    assert depth_support(geom, k, R, -t)[0] > 0.99

    def evaluate(v):
        direction = t + v[9:]
        return _residual(
            geom,
            k + v[:6],
            Rotation.from_rotvec(v[6:9]).as_matrix() @ R,
            direction / np.linalg.norm(direction),
            m,
            False,
        )

    for i, delta in enumerate(np.eye(12) * 1e-6):
        num = (evaluate(delta) - evaluate(-delta)) / (2e-6)
        np.testing.assert_allclose(J[:, :, i], num, atol=1e-4, rtol=1e-5)
    geom.b += 0.003
    _, noisy = _residual(geom, k, R, t, m)
    np.testing.assert_allclose(noisy[:, :, -3:] @ t.T, 0, atol=1e-8)
