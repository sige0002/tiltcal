"""Shared-intrinsics self-calibration with an independent pose per image pair."""

from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from .solver import Insufficient, _map


@dataclass(frozen=True)
class Model:
    center: bool = False  # free center
    radial: int = 0
    aspect: bool = False

    @property
    def columns(self):
        return (
            [0]
            + ([1] if self.aspect else [])
            + ([2, 3] if self.center else [])
            + list(range(4, 4 + self.radial))
        )

    @property
    def name(self):
        return (
            ("pinhole", "radial1", "radial2")[self.radial]
            + ("+center" if self.center else "")
            + ("+aspect" if self.aspect else "")
        )


@dataclass
class Geometry:
    a: np.ndarray
    b: np.ndarray
    valid: np.ndarray
    scale: float
    origin: np.ndarray

    @classmethod
    def make(cls, pairs, size):
        origin = (np.array(size) - 1) * 0.5
        scale = max(size)
        a = np.zeros((len(pairs), max(len(p.a) for p in pairs), 2))
        b = np.zeros_like(a)
        valid = np.zeros(a.shape[:2], bool)
        for i, p in enumerate(pairs):
            n = len(p.a)
            a[i, :n] = (p.a - origin) / scale
            b[i, :n] = (p.b - origin) / scale
            valid[i, :n] = True
        return cls(a, b, valid, scale, origin)

    def params(self, k):
        return np.r_[k[:2] * self.scale, k[2:4] * self.scale + self.origin, k[4:6]].tolist()


def _fundamental(data, mask):
    values = []
    for x, y, sel in zip(data.a, data.b, mask):
        f, _ = cv.findFundamentalMat(x[sel], y[sel], cv.FM_8POINT)
        if f is None or f.shape != (3, 3) or not np.all(np.isfinite(f)):
            raise Insufficient("Degenerate image matches. Move across the scene as you turn.")
        values.append(f)
    return np.asarray(values)


def _seed(F):
    # A calibrated fundamental matrix must have two equal nonzero singular
    # values. Aggregate per-pair solutions before fitting image residuals.
    grid = np.geomspace(0.29, 2.75, 60)
    k = np.array([grid, grid, np.ones(len(grid))]).T
    E = k[:, None, :, None] * F[None] * k[:, None, None, :]
    s = np.linalg.svd(E, compute_uv=False)
    cost = (s[:, :, 0] - s[:, :, 1]) / (s[:, :, 0] + s[:, :, 1] + 1e-12)
    best = np.argmin(cost, axis=0)
    good = (best > 0) & (best < len(grid) - 1)
    return float(np.median(grid[best[good]])) if good.sum() >= 3 else 0.82


def _poses(F, f, data=None, mask=None):
    rotations = []
    trans = []
    K = np.diag([f, f, 1.0])
    for i, e in enumerate(K @ F @ K):
        if data is not None:
            m = mask[i]
            candidate, _ = cv.findEssentialMat(
                data.a[i, m],
                data.b[i, m],
                K,
                method=cv.USAC_MAGSAC,
                prob=0.999,
                threshold=1.75 / data.scale,
                maxIters=160,
            )
            if candidate is not None:
                e = candidate[:3]
        a, b, t = cv.decomposeEssentialMat(e)
        rotations.append(a if np.trace(a) > np.trace(b) else b)
        trans.append(t[:, 0])
    return np.array(rotations), np.array(trans)


def _normals(x, k):
    ray = _map(x, k)
    r2 = (ray * ray).sum(-1)
    v = k[4] + 2 * k[5] * r2
    g = 1 + (k[4] + k[5] * r2) * r2
    diff = g + 2 * r2 * v
    # Implicit derivative of the inverse radial map.
    return np.concatenate((ray, np.ones((*r2.shape, 1))), axis=-1), r2, g, v, diff


def _pixel_gradient(grad, ray, r2, g, v, diff, k):
    raw = ray[:, :, :2]
    dot = (raw * grad[:, :, :2]).sum(-1)
    # Inverse of g I + 2 v x x^T, projected onto the constraint gradient.
    slope = grad[:, :, :2] - (2 * v * dot / np.maximum(diff, 0.01))[:, :, None] * raw
    pixel = slope / np.maximum(g, 0.01)[:, :, None] / k[:2]
    return pixel, dot / np.maximum(diff, 0.01)


def _residual(data, k, R, t, model, derivatives=True):
    a, ra, ga, va, da = _normals(data.a, k)
    b, rb, gb, vb, db = _normals(data.b, k)
    q = a @ R.swapaxes(1, 2)
    norm = np.cross(q, b)
    u = np.cross(b, t[:, None])
    v = np.cross(t[:, None], q)
    pa, adt = _pixel_gradient(u @ R, a, ra, ga, va, da, k)
    pb, bdt = _pixel_gradient(v, b, rb, gb, vb, db, k)
    scale = data.scale / np.sqrt(np.maximum((pa * pa + pb * pb).sum(-1), 1e-10))
    err = (norm * t[:, None]).sum(-1) * scale
    if not derivatives:
        return err
    # Freeze the Sampson denominator for one IRLS step.
    xy = -pa - pb
    focal = -(pa * (data.a - k[2:4]) + pb * (data.b - k[2:4])) / k[:2]
    if not model.aspect:
        focal[:, :, 0] += focal[:, :, 1]
    radial = np.stack((-(adt * ra + bdt * rb), -(adt * ra * ra + bdt * rb * rb)), axis=-1)
    shared = np.concatenate([focal, xy, radial], axis=-1)[:, :, model.columns]
    # Only tangent steps on the sphere change the unit translation direction.
    dt = norm - (norm * t[:, None]).sum(-1, keepdims=True) * t[:, None]
    J = np.concatenate([shared, np.cross(q, u), dt], axis=-1) * scale[:, :, None]
    return err, J


def depth_support(data, k, R, t):
    """Fraction with coherent depth signs for the stronger of the two baselines.

    Triangulate lambda * R a + t = mu * b. Only the signs are needed,
    so omit the common positive divisor. Almost parallel rays do not vote.
    """
    q = _normals(data.a, k)[0] @ R.swapaxes(1, 2)
    b = _normals(data.b, k)[0]

    def dot(x, y):
        return (x * y).sum(-1)

    qq, qb, bb = dot(q, q), dot(q, b), dot(b, b)
    qt, bt = dot(q, t[:, None]), dot(b, t[:, None])
    left, right = qb * bt - bb * qt, qq * bt - qb * qt
    useful = data.valid & (qq * bb - qb**2 > np.sin(np.radians(0.15)) ** 2 * qq * bb)
    pos = ((left > 0) & (right > 0) & useful).sum(1)
    neg = ((left < 0) & (right < 0) & useful).sum(1)
    return np.maximum(pos, neg) / data.valid.sum(1)


def _valid(k, data):
    if not (
        np.all((k[:2] > 0.22) & (k[:2] < 3.5))
        and np.max(abs(k[2:4])) < 0.28
        and abs(k[4]) < 1.5
        and abs(k[5]) < 3
    ):
        return False
    if not 0.6 < k[0] / k[1] < 1.65:
        return False
    corners = (data.origin / data.scale + abs(k[2:4])) / k[:2]
    radius = np.linalg.norm(corners)
    r = np.linspace(0, radius * 1.8, 80)
    y = r * (1 + k[4] * r**2 + k[5] * r**4)
    # At least 90% of the diagonal must have a single-valued central inverse.
    valid = np.logical_and.accumulate(1 + 3 * k[4] * r**2 + 5 * k[5] * r**4 > 0.02)
    return y[valid].max() > 0.90 * radius


def _refine(data, mask, model, k, R, t, iterations=22):
    damp = 0.0002
    cols = model.columns
    for it in range(iterations):
        sigma = max(0.55, 1.15 * 0.86 ** (it - 6))
        e, J = _residual(data, k, R, t, model)
        w = mask / (1 + (e / sigma) ** 2)
        # Normalize the support of each pair, retaining less weight on sparse pairs.
        n = mask.sum(1)
        med = np.nanmedian(np.where(mask, abs(e), np.nan), axis=1)
        balance = 1 / (np.maximum(n, 50) * (1 + (med / 1.15) ** 3))
        w *= balance[:, None]
        JW = J.swapaxes(1, 2) * w[:, None]
        H = JW @ J
        rhs = JW @ e[:, :, None]

        def cost(error):
            return (np.log1p((error / sigma) ** 2) * mask * balance[:, None]).sum()

        previous = cost(e)
        common = H[:, :-6, :-6].sum(0)
        mixed = H[:, :-6, -6:]
        local = H[:, -6:, -6:]
        for _ in range(8):
            inverse = np.linalg.inv(
                local + np.eye(6) * (damp * np.diagonal(local, axis1=1, axis2=2)[:, None, :] + 1e-6)
            )
            P = mixed @ inverse
            reduced = common - (P @ mixed.swapaxes(1, 2)).sum(0)
            delta = np.linalg.solve(
                reduced + np.diag(damp * np.diag(common) + 1e-7),
                (P @ rhs[:, -6:]).sum(0) - rhs[:, :-6].sum(0),
            )
            if it < 6:
                delta[:] = 0
            dx = -inverse @ (rhs[:, -6:] + mixed.swapaxes(1, 2) @ delta)
            candidate = k.copy()
            candidate[cols] += delta[:, 0]
            if not model.aspect:
                candidate[1] = candidate[0]
            if _valid(candidate, data):
                new_R = Rotation.from_rotvec(dx[:, :3, 0]).as_matrix() @ R
                new_t = t + dx[:, 3:, 0]
                new_t /= np.linalg.norm(new_t, axis=1, keepdims=True)
                ee = _residual(data, candidate, new_R, new_t, model, False)
                if cost(ee) < previous:
                    k, R, t = candidate, new_R, new_t
                    damp = max(1e-7, damp * 0.3)
                    break
            damp *= 6
        else:
            if it < 6:
                damp = 0.0002
                continue
            break
        if it > 6 and previous - cost(ee) < 1e-7 * (1 + previous):
            break
    return k, R, t


def estimate(data, mask, model, initial=None):
    if initial is None:
        F = _fundamental(data, mask)
        proposals = []
        for seed in [_seed(F), 0.45, 0.7, 1.1, 1.7]:
            k = np.array([seed, seed, 0.0, 0.0, 0.0, 0.0])
            R, t = _poses(F, seed, data, mask)
            result = _refine(data, mask, Model(), k, R, t)
            losses = _residual(data, *result, Model(), False)
            score = np.mean(np.log1p((losses[mask] / 0.7) ** 2))
            proposals.append((score, result))
        initial = min(proposals, key=lambda p: p[0])[1]
    if model == Model():
        return initial
    return _refine(data, mask, model, *initial)
