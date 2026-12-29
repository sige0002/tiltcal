"""Explicit equidistant projection for a moving fisheye camera.

The FOV reconstruction supplies poses and a usable starting focal length.
Fit a Kannala–Brandt polynomial in incidence angle and admit more matches
near the image boundary before the last adjustment.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .adjust import Lens, fit
from .bundle import _report
from .camera import _radial_limit
from .fov import _jacobian, _profile, _ratio, reconstruct
from .guided import _contrast, _mobile
from .reconstruct import errors, triangulate
from .solver import Insufficient
from .tracks import _assemble


@dataclass
class AngularLens(Lens):
    """In order of optimization, log f, k1, dx, dy, k2 and k3. Fix k4 at zero."""

    k3: float = 0.0

    def step(self, delta):
        inc = np.zeros(6)
        inc[: len(delta)] = delta
        return AngularLens(
            self.size,
            self.f * np.exp(np.clip(inc[0], -1, 1)),
            self.radial + inc[1],
            self.dx + inc[2],
            self.dy + inc[3],
            self.quartic + inc[4],
            self.k3 + inc[5],
        )

    def valid(self):
        return (
            0.11 * self.scale < self.f < 2.5 * self.scale
            and np.hypot(self.dx, self.dy) < 0.25 * self.scale
            and abs(self.radial) < 1.0
            and abs(self.quartic) < 0.5
            and abs(self.k3) < 0.25
        )

    def _factor(self, u):
        return 1 + u * (self.radial + u * (self.quartic + u * self.k3))

    def _slope(self, u):
        return 1 + u * (3 * self.radial + u * (5 * self.quartic + 7 * u * self.k3))

    def _limit(self):
        return np.arctan(_radial_limit("equidistant", [self.radial, self.quartic, self.k3, 0.0]))

    def covers_sensor(self):
        theta = self._limit()
        far = np.maximum(self.center, np.asarray(self.size) - 1 - self.center)
        return np.linalg.norm(far) < self.f * theta * self._factor(theta**2)

    def unwarp(self, xy, *, limit=1.55):
        # Temporary ideal coordinates for bearing triangulation. Invalid
        # samples must not be reinterpreted as large negative forward rays.
        d = xy - self.center
        rho = np.linalg.norm(d, axis=-1, keepdims=True) / self.f
        theta = rho.copy()
        for _ in range(6):
            u = theta * theta
            step = (theta * self._factor(u) - rho) / np.maximum(self._slope(u), 0.1)
            theta = np.clip(theta - step, 0, np.pi / 2)
        ok = (theta < min(limit, self._limit())) & (
            abs(theta * self._factor(theta**2) - rho) < 1e-6
        )
        return np.where(ok, self.center + d * _ratio(np.tan(theta), rho), np.nan)

    def project(self, cam):
        xy = cam[:, :2] / np.maximum(1e-9, cam[:, 2:])
        r = np.linalg.norm(xy, axis=1, keepdims=True)
        theta = np.arctan(r)
        return self.center + self.f * xy * _ratio(theta * self._factor(theta**2), r)

    def derivatives(self, cam, count):
        z = cam[:, 2:]
        xy = cam[:, :2] / z
        r = np.linalg.norm(xy, axis=1, keepdims=True)
        theta = np.arctan(r)
        u = theta * theta
        slope = self._slope(u) / (1 + r * r)
        j = _jacobian(xy, _ratio(theta * self._factor(u), r), slope)
        linear = (self.f / z)[:, :, None] * np.concatenate((j, -j @ xy[:, :, None]), axis=2)
        pose = np.concatenate((np.cross(cam[:, None, :], linear), linear), axis=2)
        p = self.f * _ratio(theta, r) * xy
        shared = np.concatenate(
            (
                np.stack((p * self._factor(u), p * u), axis=2),
                np.broadcast_to(np.eye(2), (len(p), 2, 2)),
                np.stack((p * u**2, p * u**3), axis=2),
            ),
            axis=2,
        )
        return pose, shared[:, :, :count]

    def native(self, size):
        factor = np.asarray(size) / self.size
        return [
            *(self.f * factor).tolist(),
            *((self.center + 0.5) * factor - 0.5).tolist(),
            float(self.radial),
            float(self.quartic),
            float(self.k3),
            0.0,
        ]


def _start(state):
    # Approximate the existing projection, without changing its central
    # derivative. The final coefficients are determined by the observations.
    lens = state.lens
    a = lens.radial * lens.f / lens.scale
    theta = np.linspace(0.05, 1.45, 56)
    radius = np.arctan(a * np.tan(theta)) / a
    basis = np.stack([theta**3, theta**5], axis=1)
    k1, k2 = np.linalg.lstsq(basis, radius - theta, rcond=None)[0]
    return replace(state, lens=AngularLens(lens.size, lens.f, k1, lens.dx, lens.dy, k2))


def _refine(state, xy, mask, *, count, steps, sigma):
    # Coefficient priors are on powers of angle, positional priors on pixels.
    prior = np.array([0, 0.4, 0.04, 0.04, 50, 2000])[:count]
    if count == 6:
        prior[[1, 4, 5]] *= 10
        sigma = 0.38
    return fit(state, xy, mask, count=count, steps=steps, sigma=sigma, regularize=prior)


def estimate(images, size, facts):
    frames, _ = _contrast(images)
    working = frames[0].shape[::-1]
    profile = _profile(frames, working, facts)
    state, mask, xy = reconstruct(images, facts, profile)
    initial = _refine(_start(state), xy, mask, count=5, steps=21, sigma=0.38)

    # Revisit the original pixel matches, including those too close to the
    # horizon for a reliable fundamental matrix fit in ideal image pixels.
    features, pairs, _ = profile
    links = [
        (float(cost), (i, int(x)), (j, int(y)))
        for i, j, _, _, indices in pairs
        for x, y, cost in indices
    ]
    raw = _mobile(_assemble(features, links, len(frames)), working)
    state = replace(initial, X=np.full((raw.shape[1], 3), np.nan))
    state, selected = triangulate(state, raw, 2.0)
    state = _refine(state, raw, selected, count=5, steps=12, sigma=0.55)
    state, keep = triangulate(state, raw, 1.2)
    if (keep.sum(0) >= 3).sum() < 35:
        raise Insufficient("Too few consistent tracks after fisheye triangulation.")
    facts.update(
        initial_tracks=xy.shape[1],
        initial_inliers=int(mask.sum()),
        tracks=raw.shape[1],
        inliers=int(keep.sum()),
        residual=float(np.median(errors(state, raw)[keep])),
    )
    result = _report(state, keep, raw, size, facts, solver=_refine)
    result.update(geometry="fisheye", distortion_model="equidistant")
    result["guidance"].append("Use the equidistant model. Only forward-facing rays are supported.")
    return result
