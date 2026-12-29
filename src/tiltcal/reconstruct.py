"""Build a sparse reconstruction without a given focal length or poses."""

from __future__ import annotations

import cv2 as cv
import numpy as np

from .adjust import Lens, State, _sum, fit, project
from .frames import _area
from .solver import Insufficient


def errors(state, xy):
    good = (
        np.isfinite(state.t[:, 0])[:, None]
        & np.isfinite(state.X[:, 0])[None, :]
        & np.isfinite(xy[:, :, 0])
    )
    f, p = np.nonzero(good)
    cam = np.einsum("nij,nj->ni", state.R[f], state.X[p]) + state.t[f]
    result = np.full(good.shape, np.inf)
    e = np.linalg.norm(project(cam, state.lens) - xy[f, p], axis=1)
    result[f, p] = np.where(cam[:, 2] > 1e-6, e, np.inf)
    return result


def _rays(xy, k):
    if hasattr(k, "unwarp"):
        pix = k.unwarp(xy, limit=np.pi / 2)
        return np.column_stack(((pix - k.center) / k.f, np.ones(len(pix))))
    xy = (xy - k.center) / k.f
    if k.radial or k.quartic:
        radius = (xy**2).sum(1)
        factor = k.k1 * radius
        quartic = k.k2 * radius**2
        s = np.ones(len(xy))
        for _ in range(6):
            s -= (s * (1 + s * s * (factor + s * s * quartic)) - 1) / np.maximum(
                1 + s * s * (3 * factor + 5 * s * s * quartic), 0.1
            )
        xy = xy * s[:, None]
    return np.column_stack((xy, np.ones(len(xy))))


def triangulate(state, xy, limit=4.0, minangle=0.35):
    # Re-test all tracks, including points left out of earlier solves.
    valid = np.isfinite(state.t[:, 0])[:, None] & np.isfinite(xy[:, :, 0])
    if hasattr(state.lens, "unwarp"):
        valid &= np.isfinite(state.lens.unwarp(xy)[:, :, 0])
    f, p = np.nonzero(valid)
    rays = np.einsum("nji,nj->ni", state.R[f], _rays(xy[f, p], state.lens))
    centers = -np.einsum("nji,nj->ni", state.R[f], state.t[f])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    M = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    rhs = (M @ centers[:, :, None])[:, :, 0]
    total = len(state.X)
    active = np.ones(len(f), bool)
    for repeat in range(5):
        H = _sum(M * active[:, None, None], p, total)
        g = _sum(rhs * active[:, None], p, total)
        count = np.bincount(p, active, minlength=total)
        pt = (np.linalg.inv(H + np.eye(3) * 1e-11) @ g[:, :, None])[:, :, 0]
        cam = np.einsum("nij,nj->ni", state.R[f], pt[p]) + state.t[f]
        err = np.linalg.norm(project(cam, state.lens) - xy[f, p], axis=1)
        err = np.where(cam[:, 2] > 0.00001, err, 1e8)
        worst = np.zeros(total)
        np.maximum.at(worst, p, err * active)
        bad = (worst > limit) & (count >= 3)
        if not bad.any() or repeat == 4:
            break
        active &= ~(bad[p] & (err >= worst[p]))
    # The smallest eigenvalue of the system measures angular diversity.
    eigen = np.linalg.eigvalsh(H)[:, 0]
    accept = (count >= 2) & (eigen > np.radians(minangle * 0.5) ** 2 * count) & (worst <= limit)
    mask = np.zeros(valid.shape, bool)
    mask[f, p] = active & accept[p]
    pt[~accept] = np.nan
    return State(state.lens, state.R, state.t, pt), mask


def starts(xy, size):
    valid = np.isfinite(xy[:, :, 0]).astype(int)
    shared = valid @ valid.T
    options = []
    for i, j in zip(*np.nonzero(np.triu(shared >= 30, 1))):
        mask = (valid[i] & valid[j]).astype(bool)
        a, b = xy[i, mask], xy[j, mask]
        length = np.median(np.linalg.norm(a - b, axis=1)) / max(size)
        if length < 0.035:
            continue
        cover = min(_area(a, size[::-1]), _area(b, size[::-1]))
        if cover < 0.075:
            continue
        quality = np.sqrt(len(a)) * cover * min(1.0, length / 0.22)
        options.append((quality, i, j, mask))
    if not options:
        raise Insufficient("No well-covered pair with motion. Add texture and baseline.")
    choices = []
    for score, i, j, mask in sorted(options, key=lambda r: -r[0])[:65]:
        try:
            _, ok = cv.findHomography(xy[i, mask], xy[j, mask], cv.USAC_MAGSAC, 2.0, maxIters=500)
        except cv.error:
            continue
        if ok is None:
            continue
        score *= 0.26 + min(0.65, 1 - ok.mean())
        choices.append((score, i, j, mask))
    return sorted(choices, key=lambda r: -r[0])


def seed(xy, choices, lens):
    n, m = xy.shape[:2]
    solutions = []
    for score, i, j, mask in choices[:18]:
        a, b = xy[i, mask], xy[j, mask]
        K = lens.K
        try:
            E, inliers = cv.findEssentialMat(
                a, b, K, method=cv.USAC_MAGSAC, threshold=1.75, prob=0.999, maxIters=1000
            )
            if E is None:
                continue
            count, R, t, ok = cv.recoverPose(E[:3], a, b, K, mask=inliers)
        except cv.error:
            continue
        if count < 24 or count < 0.42 * len(a):
            continue
        q = _rays(a, lens) @ R.T
        r = _rays(b, lens)
        cos = (q * r).sum(1) / np.sqrt((q * q).sum(1) * (r * r).sum(1))
        alpha = np.degrees(np.arccos(np.clip(cos[ok.ravel() > 0], -1, 1)))
        quality = score * min(np.median(alpha) / 7, 1.0) * count / len(a)
        solutions.append((quality, i, j, R, t[:, 0]))
    if not solutions:
        raise Insufficient("Weak parallax. Translate while turning the camera.")
    _, i, j, R, t = max(solutions, key=lambda r: r[0])
    s = State(lens, np.full((n, 3, 3), np.nan), np.full((n, 3), np.nan), np.full((m, 3), np.nan))
    s.R[i], s.t[i] = np.eye(3), 0.0
    s.R[j], s.t[j] = R, t
    return triangulate(s, xy, 3.0)


def _insert(s, xy, mask, batch):
    registered = np.isfinite(s.t[:, 0])
    good = np.isfinite(xy[:, :, 0]) & np.isfinite(s.X[:, 0])
    h, w = s.lens.size[::-1]
    candidates = []
    for i in np.where(~registered & (good.sum(1) >= 12))[0]:
        pix = xy[i, good[i]]
        candidates.append((np.sqrt(len(pix)) * _area(pix, (h, w)), i))
    added = 0
    for _, i in sorted(candidates, reverse=True):
        pix = xy[i, good[i]]
        model = s.X[good[i]]
        D = np.array([s.lens.k1, s.lens.k2, 0.0, 0.0])
        ok, wvec, t, idx = cv.solvePnPRansac(
            model,
            pix,
            s.lens.K,
            D,
            iterationsCount=400,
            reprojectionError=5.0,
            confidence=0.999,
            flags=cv.SOLVEPNP_EPNP,
        )
        if not ok or idx is None or len(idx) < 12 or len(idx) < 0.28 * len(pix):
            continue
        local = idx.ravel()
        wvec, t = cv.solvePnPRefineLM(model[local], pix[local], s.lens.K, D, wvec, t)
        R = cv.Rodrigues(wvec)[0]
        cam = model @ R.T + t.reshape(3)
        keep = (np.linalg.norm(project(cam, s.lens) - pix, axis=1) < 5.0) & (cam[:, 2] > 0)
        if keep.sum() < 12 or _area(pix[keep], (h, w)) < 0.03:
            continue
        s.R[i], s.t[i] = R, t.ravel()
        mask[i, good[i]] = keep
        added += 1
        if added >= batch:
            break
    return added


def grow(xy, size, choices, f):
    s, mask = seed(xy, choices, Lens(size, f * max(size)))
    s = fit(s, xy, mask, count=0, steps=5, sigma=1.0)
    for k in range(12):
        added = _insert(s, xy, mask, 3 if k < 2 else 6)
        if not added:
            break
        s = fit(s, xy, mask, count=1, steps=10, sigma=1.25)
        s, mask = triangulate(s, xy, 4.0)
        s = fit(s, xy, mask, count=1, steps=6, sigma=0.95)
    if (mask.sum(1) >= 12).sum() < 4:
        raise Insufficient("Too few views could be linked into a single 3D model.")
    s, mask = triangulate(s, xy, 2.75)
    s = fit(s, xy, mask, count=1, steps=12, sigma=0.85)
    return s, mask


def unwarp(xy, lens):
    p = xy.copy()
    valid = np.isfinite(xy[:, :, 0])
    p[valid] = _rays(xy[valid], lens)[:, :2] * lens.f + lens.center
    return p


def _affinity(a, b):
    try:
        F, ok = cv.findFundamentalMat(a, b, cv.USAC_MAGSAC, 2.0, 0.999, 500)
    except cv.error:
        return 0.0
    if F is None or F.shape != (3, 3) or not np.isfinite(F).all():
        return 0.0
    line1 = b @ F[:2, :2] + F[2, :2]
    line2 = a @ F[:2, :2].T + F[:2, 2]
    denom = (line1**2 + line2**2).sum(1)
    residual = (a * line1).sum(1) + b @ F[:2, 2] + F[2, 2]
    return float(np.sum(1.0 / (1 + residual**2 / (denom + 1e-15))))


def distortion_grid(xy, size, choices):
    # Rank fixed coarse inverse warps using the same pairs of tracks across
    # the sensor. The geometry score is a soft Sampson inlier count.
    evidence = []
    for coef in [0.0, -0.4, -0.8, -1.2, 0.35]:
        lens = Lens(size, max(size), radial=coef, quartic=0.75 * min(0.0, coef) ** 2)
        v = unwarp(xy, lens) if coef else xy
        support = sum(_affinity(v[i, m], v[j, m]) for _, i, j, m in choices[:16])
        evidence.append((support, coef))
    return evidence
