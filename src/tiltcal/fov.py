"""Field of view projection with a focal-independent pixel warp.

In working pixels f is the central derivative. radial is omega * long_edge /
f_DSO. Separating them lets us estimate curvature before initializing poses.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2 as cv
import numpy as np

from .adjust import Lens, fit
from .bundle import _report, _support
from .guided import _FAILURE, _contrast, _mobile
from .reconstruct import _insert, errors, grow, starts, triangulate
from .solver import Insufficient
from .tracks import _assemble, _sift, _unique


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.ones_like(denominator), where=denominator != 0)


def _jacobian(d, scale, slope):
    radius2 = (d * d).sum(-1, keepdims=True)
    extra = (slope - scale) / np.maximum(1e-14, radius2)
    return scale[..., None] * np.eye(2) + extra[..., None] * d[..., None, :] * d[..., :, None]


@dataclass
class FovLens(Lens):
    @property
    def params(self):
        c = self.radial / self.scale
        omega = float(2 * np.arctan(self.f * c / 2))
        f = omega / c if c else self.f
        return [float(f), float(f), *self.center.tolist(), omega]

    def native(self, size):
        factor = np.array(size) / self.size
        fx, fy, _, _, omega = self.params
        return [
            *([fx, fy] * factor).tolist(),
            *((self.center + 0.5) * factor - 0.5).tolist(),
            omega,
        ]

    def covers_sensor(self):
        far = np.maximum(self.center, np.array(self.size) - 1 - self.center)
        return self.radial * np.linalg.norm(far) < self.scale * np.pi / 2

    def valid(self):
        return (
            0.14 * self.scale < self.f < 2.5 * self.scale
            and 0.01 < self.radial < 4.0
            and max(abs(self.dx), abs(self.dy)) < 0.16 * self.scale
        )

    def step(self, delta):
        inc = np.zeros(4)
        inc[: len(delta)] = delta
        return FovLens(
            self.size,
            self.f * np.exp(np.clip(inc[0], -1, 1)),
            self.radial + inc[1],
            self.dx + inc[2],
            self.dy + inc[3],
        )

    def project(self, cam):
        pin = cam[:, :2] / np.maximum(1e-9, cam[:, 2:3]) * self.f
        u = np.linalg.norm(pin, axis=1, keepdims=True) * (self.radial / self.scale)
        return pin * _ratio(np.arctan(u), u) + self.center

    def derivatives(self, cam, count):
        z = cam[:, 2:3]
        xy = cam[:, :2] / z
        pin = xy * self.f
        u = np.linalg.norm(pin, axis=1, keepdims=True) * (self.radial / self.scale)
        scale = _ratio(np.arctan(u), u)
        slope = 1 / (1 + u * u)
        j = _jacobian(pin, scale, slope)
        linear = (self.f / z)[:, :, None] * np.concatenate((j, -j @ xy[:, :, None]), axis=2)
        pose = np.concatenate((np.cross(cam[:, None, :], linear), linear), axis=2)
        shared = np.stack((pin * slope, pin * (slope - scale) / self.radial), axis=2)
        if count > 2:
            shared = np.concatenate((shared, np.broadcast_to(np.eye(2), (len(pin), 2, 2))), axis=2)
        return pose, shared[:, :, :count]

    def unwarp(self, xy, *, jacobian=False, limit=1.39):
        d = xy - self.center
        u = np.linalg.norm(d, axis=-1, keepdims=True) * (self.radial / self.scale)
        t = np.tan(u)
        scale = _ratio(t, u)
        pixels = np.where(u < limit, d * scale + self.center, np.nan)
        if not jacobian:
            return pixels
        return pixels, _jacobian(d, scale, 1 + t * t)


def _supporting_pairs(images):
    features = [_sift(im) for im in images]
    n = len(images)
    pairs = []
    still = 0
    matcher = cv.BFMatcher()
    for gap in (1, 2, 3, 4, 6, 9, 12, 16):
        for i in range(n - gap):
            j = i + gap
            match = _unique(features[i], features[j], matcher, gap > 2)
            if match is None:
                continue
            a, b, ix = match
            move = np.linalg.norm(a - b, axis=1)
            if np.mean(move < 1.9) > 0.55:
                still += 1
            else:
                pairs.append((i, j, a, b, ix))
        if gap == 2 and still >= n and len(pairs) < 3:
            break
    if still > len(pairs) and (still >= n or still > 3 * len(pairs)):
        raise Insufficient("Stationary background dominates the clip. Move around static objects.")
    if len(pairs) < 4:
        raise Insufficient("Need more overlapping views with camera motion.")
    return features, pairs


def _score(a, b, lens):
    """Sampson distance in sensor pixels including the inverse warp derivatives."""
    x, jx = lens.unwarp(a, jacobian=True)
    y, jy = lens.unwarp(b, jacobian=True)
    ok = np.isfinite(x[:, 0]) & np.isfinite(y[:, 0])
    support = np.zeros(len(a))
    if ok.sum() < 14:
        return support
    x, y = x[ok], y[ok]
    try:
        F, _ = cv.findFundamentalMat(x, y, cv.USAC_MAGSAC, 3.0, 0.999, 600)
    except cv.error:
        return support
    if F is None or F.shape != (3, 3) or not np.isfinite(F).all():
        return support
    left = y @ F[:2, :2] + F[2, :2]
    right = x @ F[:2, :2].T + F[:2, 2]
    residual = (x * left).sum(1) + y @ F[:2, 2] + F[2, 2]
    dx = np.einsum("nij,nj->ni", jx[ok], left)
    dy = np.einsum("nij,nj->ni", jy[ok], right)
    variance = (dx * dx + dy * dy).sum(1)
    support[ok] = variance / (variance + residual**2 + 1e-20)
    return support


def _grid(pairs, size):
    def quality(row):
        _, _, a, b, _ = row
        return len(a) ** 0.5 * min(
            1.0, np.median(np.linalg.norm(a - b, axis=1)) / (max(size) * 0.15)
        )

    chosen = sorted(pairs, key=quality, reverse=True)[:24]

    def value(k):
        lens = FovLens(size, max(size), k)
        return sum(float(_score(a, b, lens).sum()) for _, _, a, b, _ in chosen)

    grid = {k: value(k) for k in (0.05, 0.7, 1.1, 1.5, 1.9, 2.3, 2.7, 3.1)}
    best = max(grid, key=grid.get)
    for k in np.arange(-3, 4) * 0.1 + best:
        if k > 0.0 and round(k, 2) not in grid:
            grid[round(float(k), 2)] = value(k)
    return max(grid, key=grid.get), grid


def _profile(images, size, facts):
    features, pairs = _supporting_pairs(images)
    k, grid = _grid(pairs, size)
    gain = grid[k] / max(grid[0.05], 1e-9) - 1
    facts.update(initial_curvature=k, curve_support=grid, curvature_gain=float(gain))
    return features, pairs, k


def _tracks(images, size, facts, profile=None):
    features, pairs, k = _profile(images, size, facts) if profile is None else profile
    lens = FovLens(size, max(size), k)
    links = []
    for i, j, a, b, ix in pairs:
        good = _score(a, b, lens) > 0.17
        if good.sum() >= 14 and good.mean() > 0.22:
            links.extend((float(d), (i, int(x)), (j, int(y))) for x, y, d in ix[good])
    xy = _mobile(_assemble(features, links, len(images)), size)
    facts["tracks"] = xy.shape[1]
    return xy, k


def _polish(state, mask, xy):
    for budget in (3.0, 1.8, 1.0):
        state = fit(
            state,
            xy,
            mask,
            4,
            steps=23,
            sigma=budget * 0.38,
            regularize=np.array([0, 1e-6, 0.04, 0.04]),
        )
        lens = state.lens
        pix = lens.unwarp(xy)
        ideal = replace(state, lens=Lens(lens.size, lens.f, dx=lens.dx, dy=lens.dy))
        if budget > 1:
            _insert(ideal, pix, mask, 8)
        state, mask = triangulate(replace(ideal, lens=lens), xy, budget)
    return state, mask


def _fit(state, xy, mask, *, count, steps, sigma):
    return fit(
        state, xy, mask, count, steps=steps, sigma=sigma, regularize=np.array([0, 1e-6, 0.04, 0.04])
    )


def reconstruct(images, facts, profile=None):
    size = images[0].shape[::-1]
    images, facts["contrast_gain"] = _contrast(images)
    xy, k = _tracks(images, size, facts, profile)
    pix = FovLens(size, max(size), k).unwarp(xy)
    pairs = starts(pix, size)
    trials = []
    facts["starts"] = []
    ratios = (0.42, 0.65, 0.95)
    if "initial_focal_ratio" in facts:
        ratios += (facts["initial_focal_ratio"],)
    for fraction in ratios:
        trial = {"initial_f_over_long_edge": fraction}
        facts["starts"].append(trial)
        try:
            state, mask = grow(pix, size, pairs, fraction)
            state = replace(state, lens=FovLens(size, state.lens.f, k))
            state, mask = _polish(state, mask, xy)
            value = _support(state, mask, xy)
            if (mask.sum(0) >= 3).sum() < 35:
                continue
            trial.update(
                support=float(value),
                registered=int((mask.sum(1) >= 12).sum()),
                fitted_f_over_long_edge=float(state.lens.f / max(size)),
            )
            trials.append((value, state, mask))
        except _FAILURE:
            continue
    if not trials:
        raise Insufficient("Could not link wide-angle views. Turn and translate more slowly.")
    value, state, mask = max(trials, key=lambda r: r[0])
    facts.update(
        views=int((mask.sum(1) >= 12).sum()),
        residual=float(np.median(errors(state, xy)[mask])),
        inliers=int(mask.sum()),
        support=float(value),
    )
    facts["start_spread_pct"] = float(
        100 * max(abs(s.lens.f / state.lens.f - 1) for v, s, _ in trials if v >= 0.85 * value)
    )
    return state, mask, xy


def estimate(images, size, facts, profile=None):
    state, mask, xy = reconstruct(images, facts, profile)
    result = _report(state, mask, xy, size, facts, solver=_fit)
    result.update(geometry="fov", distortion_model="fov")
    result["guidance"].append("FOV uses omega. Use Camera.read for rays and rectification.")
    return result


def choose(images, facts):
    """Use the same matches at every curvature. Missing evidence defaults to guided."""
    views, _ = _contrast(images)
    try:
        profile = _profile(views, views[0].shape[::-1], facts)
    except _FAILURE:
        facts["curvature_unavailable"] = True
        return None
    if facts["initial_curvature"] >= 1.35 and facts["curvature_gain"] >= 0.04:
        return profile
    return None
