"""Joint refinement of poses, 3D points and one camera. No calibration metadata."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import bsr_matrix
from scipy.spatial.transform import Rotation


@dataclass
class Lens:
    """Working pixels. Radial terms multiply powers of the ideal radius / long edge."""

    size: tuple[int, int]
    f: float
    # Distortion in units of long-edge-normalized ideal image radius.
    radial: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    quartic: float = 0.0

    @property
    def center(self):
        return (np.array(self.size) - 1) * 0.5 + [self.dx, self.dy]

    @property
    def scale(self):
        return max(self.size)

    @property
    def K(self):
        cx, cy = self.center
        return np.array([[self.f, 0.0, cx], [0.0, self.f, cy], [0.0, 0.0, 1.0]])

    @property
    def k1(self):
        return self.radial * (self.f / self.scale) ** 2

    @property
    def k2(self):
        return self.quartic * (self.f / self.scale) ** 4

    @property
    def params(self):
        return [float(self.f), float(self.f), *self.center.tolist(), float(self.k1), float(self.k2)]

    def step(self, delta):
        return Lens(
            self.size,
            self.f * np.exp(np.clip(delta[0], -1, 1)) if len(delta) else self.f,
            self.radial + delta[1] if len(delta) > 1 else self.radial,
            self.dx + delta[2] if len(delta) > 2 else self.dx,
            self.dy + delta[3] if len(delta) > 2 else self.dy,
            self.quartic + delta[4] if len(delta) > 4 else self.quartic,
        )

    def covers_sensor(self):
        """Check if the forward radial map stays injective out to the corners."""
        x = np.roots([5 * self.quartic, 3 * self.radial, 1.0])
        turns = [float(r.real) for r in x if abs(r.imag) < 1e-9 and r.real > 0]
        if not turns:
            return True
        u = min(turns)
        radius = np.sqrt(u) * (1 + u * (self.radial + u * self.quartic))
        corner = np.maximum(self.center, np.asarray(self.size) - 1 - self.center)
        return bool(radius > np.linalg.norm(corner) / self.scale)

    def valid(self):
        return (
            0.23 * self.scale < self.f < 3.5 * self.scale
            and -1.6 < self.radial < 1.25
            and abs(self.quartic) < 2.5
            and max(abs(self.dx), abs(self.dy)) < 0.15 * self.scale
        )


@dataclass
class State:
    """World-to-camera rotations and translations, and landmarks in world coordinates.

    Unregistered cameras and untriangulated points have NaN rows. Translation
    and geometry share an arbitrary scale. The solver never assumes metric poses.
    """

    lens: Lens
    R: np.ndarray
    t: np.ndarray
    X: np.ndarray


def project(cam, lens):
    if hasattr(lens, "project"):
        return lens.project(cam)
    z = cam[:, 2:3]
    xy = (cam[:, :2] / np.maximum(z, 1e-8)) * lens.f
    norm2 = (xy**2).sum(1, keepdims=True) / lens.scale**2
    return xy * (1 + norm2 * (lens.radial + lens.quartic * norm2)) + lens.center


def _derivatives(cam, lens, count):
    if hasattr(lens, "derivatives"):
        return lens.derivatives(cam, count)
    z = cam[:, 2:3]
    xy = cam[:, :2] / z
    pin = xy * lens.f
    r2 = (pin**2).sum(1, keepdims=True) / lens.scale**2
    k = lens.radial
    q = lens.quartic
    slope = (1 + r2 * (k + q * r2))[:, :, None] * np.eye(2) + (
        2 * (k + 2 * q * r2) / lens.scale**2
    )[:, :, None] * pin[:, :, None] * pin[:, None, :]
    linear = (lens.f / z)[:, :, None] * np.concatenate((slope, -slope @ xy[:, :, None]), axis=2)
    # Pose updates multiply the current transform on the left.
    pose = np.concatenate((np.cross(cam[:, None, :], linear), linear), axis=2)
    shared = np.stack([pin * (1 + r2 * (3 * k + 5 * q * r2)), pin * r2], axis=2)[:, :, :count]
    if count > 2:
        shared = np.concatenate((shared, np.broadcast_to(np.eye(2), (len(cam), 2, 2))), axis=2)
    if count > 4:
        shared = np.concatenate((shared, (pin * r2**2)[:, :, None]), axis=2)
    return pose, shared


def _sum(a, ix, n):
    flat = a.reshape(len(ix), -1)
    out = np.empty((flat.shape[1], n))
    for i, row in enumerate(flat.T):
        out[i] = np.bincount(ix, row, minlength=n)
    return out.T.reshape((n,) + a.shape[1:])


def _normal_blocks(poses, lens, idx, track, n, m, points, residual, weight, prior, offset):
    # Each observation touches one camera, one landmark and the shared lens.
    jt = poses.swapaxes(1, 2) * weight[:, None, None]
    pt = points.swapaxes(1, 2) * weight[:, None, None]
    pc = jt @ points
    AA = _sum(jt @ poses, idx, n)
    AB = _sum(jt @ lens, idx, n)
    BB = (lens.swapaxes(1, 2) @ (lens * weight[:, None, None])).sum(0)
    PP = _sum(pt @ points, track, m)
    PB = _sum(pt @ lens, track, m)
    a = _sum(jt @ residual, idx, n)
    b = (lens.swapaxes(1, 2) @ (residual * weight[:, None, None])).sum(0)
    p = _sum(pt @ residual, track, m)
    cols = len(b)
    BB += np.diag(prior)
    b -= (prior * offset)[:, None]
    h = np.zeros((6 * n + cols, 6 * n + cols))
    diagonal = np.arange(n)
    h[: 6 * n, : 6 * n].reshape(n, 6, n, 6)[diagonal, :, diagonal, :] = AA
    h[: 6 * n, 6 * n :] = AB.reshape(6 * n, cols)
    h[6 * n :, : 6 * n] = h[: 6 * n, 6 * n :].T
    h[6 * n :, 6 * n :] = BB
    rhs = np.vstack((a.reshape(6 * n, 1), b))
    # Camera rows are sorted, points within each camera are unique.
    ptr = np.r_[0, np.cumsum(np.bincount(idx, minlength=n))]

    def sparse(data):
        return bsr_matrix((data, track, ptr), shape=(6 * n, 3 * m))

    cp = sparse(pc)

    def solve(mu, information=False):
        inverse = np.linalg.inv(
            PP + np.eye(3) * (mu * np.diagonal(PP, axis1=1, axis2=2)[:, None, :] + 1e-8)
        )
        left = sparse(pc @ inverse[track])
        reduced = h + np.diag(mu * np.diag(h) + 1e-8)
        reduced[: 6 * n, : 6 * n] -= (left @ cp.T).toarray()
        mix = left @ PB.reshape(3 * m, cols)
        reduced[: 6 * n, 6 * n :] -= mix
        reduced[6 * n :, : 6 * n] -= mix.T
        reduced[6 * n :, 6 * n :] -= (PB.swapaxes(1, 2) @ inverse @ PB).sum(0)
        if information:
            return reduced[6:, 6:]
        sub = rhs - np.vstack((left @ p.reshape(-1, 1), (PB.swapaxes(1, 2) @ inverse @ p).sum(0)))
        step = np.zeros_like(rhs)
        # Anchor the first pose. Damping handles unobservable global scale.
        step[6:] = np.linalg.solve(reduced[6:, 6:], sub[6:])
        dc = step[: 6 * n]
        dk = step[6 * n :]
        dp = inverse @ (p - PB @ dk - (cp.T @ dc).reshape(m, 3, 1))
        return dc.reshape(n, 6), dk[:, 0], dp[:, :, 0]

    return solve


def fit(state, xy, mask, count=1, steps=12, sigma=1.0, weights=None, regularize=1.0):
    """Damped Schur iteration on a fixed set of visible observations.

    Count is the number of shared lens variables. Zero holds the lens fixed,
    one fits log focal, four adds radial and both offsets, five adds quartic.
    An angular lens can also fit a sixth shared variable, its k3 term.
    """
    if count not in (0, 1, 2, 4, 5) and not (count == 6 and hasattr(state.lens, "k3")):
        raise ValueError("Unknown lens parameterization")
    frames = np.where(mask.sum(1) >= 6)[0]
    landmarks = np.where(mask[frames].sum(0) >= 2)[0]
    block = mask[np.ix_(frames, landmarks)]
    if len(frames) < 2 or len(landmarks) < 8:
        return state
    i, j = np.nonzero(block)
    data = xy[frames[i], landmarks[j]]
    quality = np.ones(len(i)) if weights is None else weights[frames[i], landmarks[j]]
    R, t, X = state.R[frames], state.t[frames], state.X[landmarks]
    k = state.lens
    prior = (
        np.array(
            [0.0, 6.0**2, (1 / (0.015 * k.scale)) ** 2, (1 / (0.015 * k.scale)) ** 2, 2.0**2, 1.0]
        )[:count]
        * regularize
    )

    def offset(camera):
        return np.array(
            [0.0, camera.radial, camera.dx, camera.dy, camera.quartic, getattr(camera, "k3", 0.0)]
        )[:count]

    def penalty(camera):
        return prior @ offset(camera) ** 2

    damp = 1e-3

    def evaluate(rotation, shift, points, lens):
        cam = np.einsum("nij,nj->ni", rotation[i], points[j]) + shift[i]
        if np.any(cam[:, 2] <= 1e-7):
            return None
        residual = data - project(cam, lens)
        sq = (residual**2).sum(1)
        return cam, residual, sq

    current = evaluate(R, t, X, k)
    if current is None:
        return state
    for it in range(steps):
        scale = max(sigma, min(5.0, np.sqrt(np.median(current[2])) * 0.95))
        cam, e, dist = current
        wt = quality / (1 + dist / scale**2)
        pose, shared = _derivatives(cam, k, count)
        normal = _normal_blocks(
            pose,
            shared,
            i,
            j,
            len(R),
            len(X),
            pose[:, :, 3:] @ R[i],
            e[:, :, None],
            wt,
            prior,
            offset(k),
        )
        old = quality @ np.log1p(dist / scale**2) + penalty(k) / scale**2
        for attempt in range(7):
            try:
                dx, dk, dp = normal(damp)
                lens = k.step(dk)
                if lens.valid():
                    inc = Rotation.from_rotvec(dx[:, :3]).as_matrix()
                    new_R = inc @ R
                    new_t = (inc @ t[:, :, None])[:, :, 0] + dx[:, 3:]
                    new_X = X + dp
                    trial = evaluate(new_R, new_t, new_X, lens)
                    if trial is not None:
                        value = quality @ np.log1p(trial[2] / scale**2) + penalty(lens) / scale**2
                        if value < old:
                            current = trial
                            R, t, X, k = new_R, new_t, new_X, lens
                            damp = max(1e-8, damp * 0.28)
                            break
            except np.linalg.LinAlgError:
                pass
            damp *= 6.0
        else:
            break
        if old - value < 1e-7 * (1 + old):
            break
    # Every accepted proposal installs a fresh Lens, even at fixed intrinsics.
    # Preserve the input object on failure so callers can discard no-op refits.
    if k is state.lens:
        return state
    out = State(k, state.R.copy(), state.t.copy(), state.X.copy())
    out.R[frames], out.t[frames], out.X[landmarks] = R, t, X
    return out


def focal_sensitivity(state, mask, count):
    """Local log-f sensitivity to independent unit working-pixel noise.

    Use all included measurements without weights or lens priors. Project
    away the first-order effects of points, free poses and other intrinsics.
    The scale null direction is harmless in the least squares projection.
    """
    frames = np.flatnonzero(mask.sum(1) >= 12)
    ids = np.flatnonzero(mask[frames].sum(0) >= 3)
    if len(ids) < 20 or len(frames) < 3:
        return None
    i, j = np.nonzero(mask[np.ix_(frames, ids)])
    rot = state.R[frames[i]]
    cam = (rot @ state.X[ids[j], :, None])[:, :, 0] + state.t[frames[i]]
    pose, shared = _derivatives(cam, state.lens, count)
    system = _normal_blocks(
        pose,
        shared,
        i,
        j,
        len(frames),
        len(ids),
        pose[:, :, 3:] @ rot,
        np.zeros((len(i), 2, 1)),
        np.ones(len(i)),
        np.zeros(count),
        np.zeros(count),
    )
    h = system(0.0, information=True)
    focal = len(h) - count
    other = np.arange(len(h)) != focal
    scale = np.sqrt(np.maximum(np.diag(h)[other], 1e-9))
    matrix = h[other][:, other] / scale[:, None] / scale
    b = h[other, focal] / scale
    unexplained = h[focal, focal] - b @ np.linalg.lstsq(matrix, b, rcond=1e-12)[0]
    if not np.isfinite(unexplained) or unexplained < 1e-6:
        return None
    return float(100 / np.sqrt(unexplained))
