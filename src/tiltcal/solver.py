"""Planar self-calibration in a reference-camera gauge, using known feature matches."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class Insufficient(ValueError):
    """The recording lacks enough evidence for a fit."""


def _map(p, k):
    """Pixel units normalized by image scale. Return undistorted camera rays."""
    f = k[:2]
    distorted = (p - k[2:4]) / f
    k1, k2 = k[4:6]
    if k1 == 0 and k2 == 0:
        return distorted
    # Invert r_d = r + k1 r^3 + k2 r^5 on its first increasing branch.
    # The inverse of the first positive root of the derivative in r^2
    # is the larger root of z^2 + 3 k1 z + 5 k2 = 0.
    disc = 9 * k1 * k1 - 20 * k2
    inv = (-3 * k1 + np.sqrt(disc)) * 0.5 if disc >= 0 else 0.0
    cap = 1 / np.sqrt(max(inv, 1e-6))
    rd2 = np.sum(distorted * distorted, axis=-1, keepdims=True)
    limit = cap / np.sqrt(np.maximum(rd2, 1e-16))
    scale = np.minimum(1.0, limit)
    for _ in range(12):
        r2 = rd2 * scale * scale
        e = scale * (1 + r2 * (k1 + k2 * r2)) - 1
        step = e / np.maximum(1 + r2 * (3 * k1 + 5 * k2 * r2), 0.01)
        nxt = np.clip(scale - step, scale * 0.5, np.minimum(scale * 1.5, limit))
        if np.max(abs(nxt - scale)) < 2e-10:
            break
        scale = nxt
    return distorted * scale


def _apply(rays, k):
    r2 = np.sum(rays * rays, axis=-1, keepdims=True)
    return k[2:4] + k[:2] * rays * (1 + r2 * (k[4] + r2 * k[5]))


def _homographies(src, dst, weights):
    """Batched inhomogeneous DLT, in centered sensor coordinates."""
    x, y = src.transpose(2, 0, 1)
    u, v = dst.transpose(2, 0, 1)
    z = np.zeros_like(x)
    one = np.ones_like(x)
    mat = np.concatenate(
        [
            np.stack([x, y, one, z, z, z, -x * u, -y * u], -1),
            np.stack([z, z, z, x, y, one, -x * v, -y * v], -1),
        ],
        axis=1,
    )
    mt = (mat * np.tile(weights, (1, 2))[..., None]).swapaxes(1, 2)
    rhs = mt @ np.concatenate((u, v), axis=1)[..., None]
    h = np.linalg.solve(mt @ mat + np.eye(8) * 1e-12, rhs)[..., 0]
    return np.column_stack([h, np.ones(len(src))]).reshape(-1, 3, 3)


def _radial(src, dst, mask, s, pinhole):
    weights = mask.astype(float)

    def fit(params, raw=False):
        k = np.array([1.0, 1.0, 0, 0, *params])
        a, b = _map(src, k), _map(dst, k)
        h = _homographies(a, b, weights)
        den = (a * h[:, None, 2, :2]).sum(axis=2, keepdims=True) + 1
        pred = (a @ h[:, :2, :2].swapaxes(1, 2) + h[:, None, :2, 2]) / den
        e = (pred - b) * s
        if raw:
            return h, e
        return np.r_[(e * np.sqrt(weights[..., None])).ravel(), params * np.array([2, 5])]

    p = np.zeros(2)
    for sigma in (3.0, 1.5):
        if not pinhole:
            p = least_squares(fit, p, bounds=([-0.65, -0.8], [0.65, 0.8]), max_nfev=15, ftol=1e-5).x
        h, e = fit(p, True)
        weights = mask / (1 + np.sum(e**2, axis=2) / sigma**2)
    h, e = fit(p, True)
    return h, p


def _init(h, radial, square, centered):
    """Estimate the reference plane normal and K from metric restrictions."""

    def evaluate(v, return_pose=False):
        if centered:
            v = v * np.r_[1.0, 0.0, 0.0, np.ones(len(v) - 3)]
        f = np.exp(v[0])
        fy = f if square else f * np.exp(v[5])
        K = np.array([[f, 0, v[1]], [0, fy, v[2]], [0, 0, 1.0]])
        z = np.array([v[3], v[4], 1.0])
        n = z / np.linalg.norm(z)
        e1 = np.array([1.0, 0.0, -v[3]])
        e1 /= np.linalg.norm(e1)
        basis = np.column_stack([e1, np.cross(n, e1), n])
        P = np.linalg.inv(K) @ h @ K @ basis
        lengths = np.linalg.norm(P[:, :, :2], axis=1)
        if not return_pose:
            ortho = np.sum(P[:, :, 0] * P[:, :, 1], axis=1) / (lengths[:, 0] * lengths[:, 1])
            return np.r_[ortho, np.log(lengths[:, 0] / lengths[:, 1]), 0.001 * v]
        p = P / lengths.mean(axis=1)[:, None, None]
        v3 = p[:, :, 2].copy()
        p[:, :, 2] = np.cross(p[:, :, 0], p[:, :, 1])
        u, _, vt = np.linalg.svd(p)
        rot = u @ vt @ basis.T
        poses = np.column_stack(
            [Rotation.from_matrix(rot).as_rotvec(), (v3 - rot @ n) / np.linalg.norm(z)]
        )
        return np.array([f, fy, v[1], v[2], radial[0] * f * f, radial[1] * f**4, v[3], v[4]]), poses

    bound = [0.95, 0.24, 0.24, 3.0, 3.0] + ([] if square else [0.25])
    starts = [
        [-0.23, 0.0, 0.0, 0.0, 0.0],
        [-0.66, 0.0, 0.0, -0.4, 0.2],
        [0.28, 0.0, 0.0, 0.35, -0.25],
    ]
    trials = [
        least_squares(
            evaluate,
            p + ([] if square else [0.0]),
            bounds=(-np.array(bound), bound),
            loss="soft_l1",
            f_scale=0.008,
            max_nfev=60,
        )
        for p in starts
    ]
    return evaluate(min(trials, key=lambda q: q.cost).x, True)


def _predict(c, v, a):
    ray = _map(a, c)
    r = Rotation.from_rotvec(v[:, :3]).as_matrix()
    h = r + v[:, 3:, None] * np.array([c[6], c[7], 1.0])
    xyz = ray @ h[:, :, :2].swapaxes(1, 2) + h[:, None, :, 2]
    return _apply(xyz[:, :, :2] / np.maximum(xyz[:, :, 2:], 0.05), c)


def _refine(c, v, a, b, m, s, square, centered, pinhole, iterations=32):
    # Each view depends on only six local variables. Accumulate and
    # eliminate their normal blocks without a tall, dense Jacobian.
    active = [0, 2, 3, 4, 5, 6, 7] if square else list(range(8))
    if centered:
        active = [i for i in active if i not in (2, 3)]
    if pinhole:
        active = [i for i in active if i not in (4, 5)]

    def move(c, delta):
        z = c.copy()
        z[active] += delta
        if square:
            z[1] = z[0]
        return z

    def err(c, v):
        return (_predict(c, v, a) - b) * s

    def value(e):
        return (np.log1p(np.sum(e**2, axis=-1) / sigma**2) * m).sum()

    eps = 1e-6
    e = err(c, v)
    damping = 1e-4
    for it in range(iterations):
        sigma = max(1.0, 3.0 * 0.72**it)
        weights = np.sqrt(m / (1 + np.sum(e * e, axis=-1) / sigma**2))[..., None]
        J = np.empty((*e.shape, len(active) + 6))
        for j, col in enumerate(np.eye(len(active)) * eps):
            J[..., j] = (err(move(c, col), v) - e) / eps
        for j, col in enumerate(np.eye(6) * eps):
            J[..., len(active) + j] = (err(c, v + col) - e) / eps
        flat = (J * weights[..., None]).reshape(len(v), -1, J.shape[-1])
        H = flat.swapaxes(1, 2) @ flat
        r = flat.swapaxes(1, 2) @ (e * weights).reshape(len(v), -1, 1)
        common = H[:, :-6, :-6].sum(axis=0)
        cross = H[:, :-6, -6:]
        local = H[:, -6:, -6:]
        rhs = r[:, :-6].sum(axis=0)
        old = value(e)
        for _ in range(9):
            inv = np.linalg.inv(
                local
                + np.eye(6) * (np.diagonal(local, axis1=1, axis2=2)[:, None, :] * damping + 1e-6)
            )
            P = cross @ inv
            schur = common - (P @ cross.swapaxes(1, 2)).sum(axis=0)
            dc = np.linalg.solve(
                schur + np.diag(damping * np.diag(common) + 1e-6), (P @ r[:, -6:]).sum(axis=0) - rhs
            )
            dv = -inv @ (r[:, -6:] + cross.swapaxes(1, 2) @ dc)
            cc, vv = move(c, dc[:, 0]), v + dv[:, :, 0]
            if (
                np.all((cc[:2] > 0.22) & (cc[:2] < 3.5))
                and np.max(np.abs(cc[2:4])) < 0.35
                and np.all(np.abs(cc[4:6]) < [1.6, 3.0])
            ):
                ee = err(cc, vv)
                if value(ee) < old:
                    c, v, e = cc, vv, ee
                    damping = max(1e-9, damping * 0.3)
                    break
            damping *= 8
        else:
            break
        if it > 5 and old - value(e) < 1e-7 * (1 + old):
            break
    return c, v, e


def fit(matches, size, *, square=True, centered=True, pinhole=False, stability=True, _holdout=None):
    """Fit shared intrinsics from [(N_i×2 reference pixels, N_i×2 view pixels)]."""
    w, h = size
    if len(matches) < 4:
        raise Insufficient("Need at least four more overlapping views")
    if min(size) < 2 or not np.isfinite(size).all():
        raise ValueError("Invalid image dimensions")
    s = max(size)
    center = np.array([(w - 1) / 2, (h - 1) / 2])
    counts = [len(a) for a, b in matches]
    if min(counts) < 8:
        raise Insufficient("Need at least eight pairs per view")
    a = np.zeros((len(matches), max(counts), 2))
    b = np.zeros_like(a)
    m = np.zeros(a.shape[:2], bool)
    for i, (p, q) in enumerate(matches):
        if p.shape != q.shape or p.shape[1:] != (2,) or not np.isfinite([p, q]).all():
            raise ValueError("Expected pairs of finite N x 2 coordinates")
        n = len(p)
        a[i, :n] = (p - center) / s
        b[i, :n] = (q - center) / s
        m[i, :n] = True
    if np.median(np.linalg.norm(a[m] - b[m], axis=1)) < 0.002:
        raise Insufficient("Too little change between views")
    H, radial = _radial(a, b, m, s, pinhole)
    initial, v = _init(H, radial, square, centered)
    c, v, e = _refine(initial, v, a, b, m, s, square, centered, pinhole)
    errors = np.linalg.norm(e, axis=2)

    def params(c):
        return np.r_[c[:2] * s, center + c[2:4] * s, c[4:6]].tolist()

    # Perturb the set of views. This is a sensitivity test, not a confidence interval.
    estimates = []
    if stability and len(v) >= 6:
        for i in range(3):
            mask = np.arange(len(v)) % 3 != i
            subH, subradial = _radial(a[mask], b[mask], m[mask], s, pinhole)
            guess, poses = _init(subH, subradial, square, centered)
            trial, _, _ = _refine(
                guess, poses, a[mask], b[mask], m[mask], s, square, centered, pinhole, iterations=24
            )
            estimates.append(params(trial))
    r = Rotation.from_rotvec(v[:, :3]).as_matrix()
    normal = np.r_[c[6:8], 1.0]
    normal /= np.linalg.norm(normal)
    normals = np.vstack([normal, r @ normal])
    spread = np.linalg.svd(normals - normals.mean(axis=0), compute_uv=False) / np.sqrt(len(normals))
    out = params(c)
    rad = np.linalg.norm(
        (np.array([[x, y] for x in (0, w - 1) for y in (0, h - 1)]) - out[2:4]) / out[:2], axis=-1
    ).max()
    up = np.linspace(0, rad * 1.25, 300)
    curve = up * (1 + c[4] * up**2 + c[5] * up**4)
    ambiguous = np.where(np.diff(curve) <= 0)[0]
    edge = float(curve[ambiguous[0]] if len(ambiguous) else curve[-1])
    flags = []
    turn = np.degrees(np.arccos(np.clip(r[:, 2, 2], -1, 1)))
    if np.max(turn) < 5:
        flags.append("Too little change in optical axis. Roll alone cannot determine focal length.")
    if spread[1] < 0.06:
        flags.append("Tilt the plane in a second direction. Roll and zoom alone are insufficient.")
    if np.median(errors[m]) > max(1.5, s * 0.002):
        flags.append("Large transfer errors. Check planarity, motion blur, and focus.")
    if np.percentile(errors[m], 90) > max(3.0, s * 0.004):
        flags.append(
            "Long tail of transfer errors. Check crop, stabilization and outliers. Try a free center if cropped."
        )
    if max(abs(c[2:4])) > 0.15:
        flags.append("Principal point is far from the image center.")
    corner = np.array([[x, y] for x in (0, w - 1) for y in (0, h - 1)])
    domain = np.vstack([a[m], b[m], (corner - center) / s])
    check = np.linalg.norm(_apply(_map(domain, c), c) - domain, axis=1) * s
    if edge < rad or check.max() > 0.2:
        flags.append("Fitted radial model does not reliably invert across the sensor.")
    rays = _map(a, c)
    depth = 1 + rays @ c[6:8]
    H_final = r + v[:, 3:, None] * np.r_[c[6:8], 1.0]
    dest_z = np.sum(rays * H_final[:, None, 2, :2], axis=2) + H_final[:, None, 2, 2]
    if min(depth[m].min(), dest_z[m].min()) <= 0.05:
        flags.append("Unphysical plane depth. Check overlap and tilt.")
    if c[0] < 0.31 or c[0] > 2.8:
        flags.append("Focal length near search boundary.")
    if not estimates:
        flags.append("Too few views for the split stability check.")
    else:
        if np.max(np.abs(np.array(estimates)[:, :2] / out[:2] - 1)) > 0.05:
            flags.append("Focal estimate changes by more than 5% across view splits.")
        if np.max(np.abs(np.array(estimates)[:, 2:4] - out[2:4])) > 0.04 * s:
            flags.append("Principal point changes by over 4% of image scale across splits.")
    if _holdout is not None:
        residuals = []
        for idx, (src, dst) in enumerate(_holdout):
            predicted = _predict(c, v[idx : idx + 1], ((src - center) / s)[None])[0] * s + center
            residuals.extend(np.linalg.norm(predicted - dst, axis=1))
        return np.asarray(residuals), params(c)
    return dict(
        width=w,
        height=h,
        max_axis_change_deg=float(np.max(turn)),
        model="opencv",
        square_pixels=square,
        centered=centered,
        pinhole=pinhole,
        params=out,
        initial=params(initial),
        sensitivity=estimates,
        flags=flags,
        tilt_spread=spread.tolist(),
        median_px=float(np.median(errors[m])),
        p90_px=float(np.percentile(errors[m], 90)),
        views=[
            dict(
                count=int(n),
                median_px=float(np.median(er[:n])),
                p90_px=float(np.percentile(er[:n], 90)),
                normal=nx.tolist(),
                turn_deg=float(angle),
            )
            for n, er, nx, angle in zip(counts, errors, normals[1:], turn)
        ],
        reference_normal=normal.tolist(),
    )
