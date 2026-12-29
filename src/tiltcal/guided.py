"""Intrinsics from connected views, with a second tracking pass for curved lenses."""

from __future__ import annotations

from dataclasses import replace

import cv2 as cv
import numpy as np

from .adjust import Lens, fit, project
from .bundle import _report, _support
from .diagnostics import check_projection
from .flow import flow_tracks
from .matches import sample
from .reconstruct import _insert, distortion_grid, grow, starts, triangulate, unwarp
from .solver import Insufficient
from .tracks import build

_FAILURE = (Insufficient, cv.error, np.linalg.LinAlgError)


def _contrast(images):
    """Use one gain for the whole clip. Leave normal-contrast images alone."""
    lo, hi = np.percentile(np.stack([im[::8, ::8] for im in images]), [1, 99])
    if hi - lo > 145 or hi - lo < 4:
        return images, 1.0
    gain = min(5.0, 230.0 / (hi - lo))
    lut = np.clip((np.arange(256) - lo) * gain + 10, 0, 255).astype(np.uint8)
    return [cv.LUT(im, lut) for im in images], float(gain)


def _mobile(xy, size):
    span = np.linalg.norm(np.nanstd(xy, axis=0), axis=1) / max(size)
    xy = xy[:, span > 0.009]
    if xy.shape[1] < 35:
        raise Insufficient("Not enough moving tracks. Translate and turn around static objects.")
    return xy


def _shape(xy, size, facts):
    # Evaluate dewarps without a focal prior. A camera with barrel distortion
    # loses the most curved tracks in the initial fundamental-matrix filter.
    grid = distortion_grid(xy, size, starts(xy, size))
    facts["warp_support"] = [dict(radial=c, support=s) for s, c in grid]
    first = grid[0][0]
    best, coef = max(grid, key=lambda row: row[0])
    if not first or best < first * 1.012 or coef >= 0:
        return 0.0
    # Average adjacent hypotheses when their support is similar.
    close = [c for s, c in grid if s >= 0.96 * best and c < 0 and abs(c - coef) < 0.41]
    return float(np.mean(close))


def _retrack(images, shape):
    """Detect fresh image features under a flatter projection then map them back."""
    w, h = shape.size
    f = shape.f * 0.8

    def original(pixels):
        normalized = (pixels - shape.center) / f
        return project(np.c_[normalized, np.ones(len(pixels))], shape)

    pixels = np.indices((h, w))[::-1].reshape(2, -1).T
    grid = original(pixels).reshape(h, w, 2).astype(np.float32)
    # Do not reflect edges or copy texture outside the recorded field of view.
    views = [cv.remap(im, grid, None, cv.INTER_LINEAR) for im in images]
    xy, _ = build(views)
    ok = np.isfinite(xy[:, :, 0])
    xy[ok] = original(xy[ok])
    inner = ((xy > 2) & (xy < np.array([w, h]) - 3)).all(2)
    xy[~inner] = np.nan
    return _mobile(xy[:, inner.sum(0) >= 3], shape.size)


def _polish(state, mask, xy):
    """Reconsider observations and missing views after each joint lens update."""
    value = _support(state, mask, xy)
    best = value, state, mask
    for step in range(3):
        improved = fit(state, xy, mask, count=5, steps=23, sigma=0.55, regularize=0.2)
        # _insert can change cameras in-place. Do not mutate a previous best.
        improved = replace(improved, R=improved.R.copy(), t=improved.t.copy())
        state, mask = triangulate(improved, xy, 2.5 if not step else 1.9)
        _insert(state, xy, mask, 12)
        if (mask.sum(1) >= 12).sum() < 5 or (mask.sum(0) >= 3).sum() < 35:
            break
        support = _support(state, mask, xy)
        if support > best[0] and state.lens.covers_sensor():
            best = support, state, mask
        if step and abs(support - value) < 0.002 * max(1.0, value):
            break
        value = support
    return best


def _reconstruct(xy, size, coef, facts):
    shape = Lens(size, max(size), coef, quartic=coef**2)
    pixels = unwarp(xy, shape) if coef else xy
    pairs = starts(pixels, size)
    trials = []
    facts["starts"] = []
    ratios = (0.45, 0.8, 1.4)
    if "initial_focal_ratio" in facts:
        ratios += (facts["initial_focal_ratio"],)
    for fraction in ratios:
        item = dict(initial_f_over_long_edge=fraction)
        facts["starts"].append(item)
        try:
            state, mask = grow(pixels, size, pairs, fraction)
            state.lens = replace(shape, f=state.lens.f)
            value = _support(state, mask, xy)
            item.update(initial_support=value)
            trials.append((value, state, mask, item))
        except _FAILURE as exc:
            item["reason"] = (
                str(exc) if isinstance(exc, Insufficient) else "Unstable initialization"
            )
    if not trials:
        raise Insufficient("Could not join these views. Move sideways while turning slowly.")
    trials.sort(reverse=True, key=lambda row: row[0])
    refined = []
    for rank, (value, state, mask, item) in enumerate(trials):
        # Keep alternatives for the spread diagnostic even if they trail by a lot.
        if rank == 0 or value > 0.80 * trials[0][0] or coef:
            try:
                value, state, mask = _polish(state, mask, xy)
            except _FAILURE:
                item["refinement_skipped"] = True
        item.update(
            support=value,
            fitted_f_over_long_edge=float(state.lens.f / max(size)),
            registered=int((mask.sum(1) >= 12).sum()),
        )
        refined.append((value, state, mask))
    best, state, mask = max(refined, key=lambda row: row[0])
    facts["start_spread_pct"] = float(
        100 * max(abs(s.lens.f / state.lens.f - 1) for v, s, _ in refined if v >= best * 0.85)
    )
    return state, mask


def _offset_fit(state, xy, mask, *, count, steps, sigma):
    """Relax only the optical-center penalty. Use the same objective for refits."""
    weights = np.ones(count)
    # A 7.5%-of-edge scale instead of the bundle default of 1.5%.
    weights[2:4] = (0.015 / 0.075) ** 2
    return fit(state, xy, mask, count=count, steps=steps, sigma=sigma, regularize=weights)


def _additional(xy, extra):
    """Skip second-pass tracks that repeat a feature in at least three frames."""
    from scipy.spatial import cKDTree

    if not extra.shape[1]:
        return extra
    hits = []
    for a, b in zip(xy, extra, strict=True):
        ia, ib = np.flatnonzero(np.isfinite(a[:, 0])), np.flatnonzero(np.isfinite(b[:, 0]))
        if not len(ia) or not len(ib):
            continue
        near = cKDTree(a[ia]).sparse_distance_matrix(cKDTree(b[ib]), 0.6, output_type="coo_matrix")
        hits.append(ia[near.row] * len(b) + ib[near.col])
    if not hits:
        return extra
    codes, counts = np.unique(np.concatenate(hits), return_counts=True)
    keep = np.ones(extra.shape[1], bool)
    keep[codes[counts >= 3] % len(keep)] = False
    return extra[:, keep]


def _estimate(images, size, facts):
    images, facts["contrast_gain"] = _contrast(images)
    working = images[0].shape[::-1]
    facts["flow_tracks"] = 0
    try:
        xy, _ = build(images, facts)
        xy = _mobile(xy, working)
    except Insufficient:
        # Never override a stationary-background veto.
        if facts.get("stationary_pairs", 0) > facts.get("moving_pairs", 0):
            raise
        xy = _mobile(flow_tracks(images), working)
        facts.update(flow_tracks=xy.shape[1], flow_only=True, tracks=0)
    coef = _shape(xy, working, facts)
    facts.update(initial_radial=coef, retracked=0, mobile_tracks=xy.shape[1])
    if coef:
        shape = Lens(working, max(working), coef, quartic=coef**2)
        try:
            extra = _retrack(images, shape)
            raw = extra.shape[1]
            extra = _additional(xy, extra)
            facts["duplicate_tracks_skipped"] = raw - extra.shape[1]
            facts["retracked"] = extra.shape[1]
            xy = np.concatenate([xy, extra], axis=1)
        except _FAILURE:
            facts["retrack_failed"] = True
    try:
        state, mask = _reconstruct(xy, working, coef, facts)
        result = _report(state, mask, xy, size, facts, solver=_offset_fit)
    except Insufficient:
        if facts.get("flow_only"):
            raise
        extra = _additional(xy, _mobile(flow_tracks(images), working))
        facts["flow_tracks"] = extra.shape[1]
        xy = np.concatenate([xy, extra], axis=1)
        state, mask = _reconstruct(xy, working, coef, facts)
        result = _report(state, mask, xy, size, facts, solver=_offset_fit)
    if facts["flow_tracks"]:
        result["flags"].append(
            "Only recovered with short optical flow tracks. Verify on another clip."
        )
    return result


def estimate(
    source,
    *,
    geometry="guided",
    native_size=None,
    depth_mm=500.0,
    budget_mm=None,
    reference=None,
    initial_focal_ratio=None,
):
    """Fit first. The optional calibration is used only to compare rays afterwards."""
    if depth_mm is None or any(
        not np.isfinite(v) or v <= 0 for v in (depth_mm, budget_mm) if v is not None
    ):
        raise ValueError("Depth and optional budget must be positive and finite")
    names = []
    if geometry not in ("adaptive", "guided", "fov", "fisheye"):
        raise ValueError("solve geometry must be adaptive, guided, fov or fisheye")
    facts = {"pipeline": geometry, "center_prior_fraction": 0.075}
    if initial_focal_ratio is not None:
        if (
            isinstance(initial_focal_ratio, (bool, np.bool_))
            or not isinstance(initial_focal_ratio, (float, int, np.number))
            or not np.isrealobj(initial_focal_ratio)
            or not np.isfinite(initial_focal_ratio)
            or not 0.1 <= initial_focal_ratio <= 5
        ):
            raise ValueError("Use a finite initial focal ratio from 0.1 to 5")
        facts["initial_focal_ratio"] = float(initial_focal_ratio)
    try:
        images, names, size = sample(source, native_size=native_size)
        facts["pixel_assumption"] = "square before any full-frame resize"
        if native_size is not None:
            facts["native_size"] = list(map(int, native_size))
        profile = None
        if geometry == "adaptive":
            from .fov import choose

            profile = choose(images, facts)
            facts["pipeline"] = "fov" if profile is not None else "guided"
            facts["automatic_selection"] = True
        if facts["pipeline"] == "fisheye":
            from .fisheye import estimate as angular

            result = angular(images, size, facts)
        elif facts["pipeline"] == "fov":
            from .fov import estimate as wide

            result = wide(images, size, facts, profile)
            if facts.get("curvature_gain", 0) < 0.08:
                result["flags"].append("Weak evidence for strong curvature. Inspect another clip.")
        else:
            result = _estimate(images, size, facts)
            if facts.get("initial_curvature", 0) >= 1.35:
                result["flags"].append("Ambiguous curvature. Compare FOV on independent points.")

    except (Insufficient, np.linalg.LinAlgError) as exc:
        return dict(
            schema="tiltcal.work.v1",
            status="insufficient",
            geometry=facts["pipeline"] if facts["pipeline"] in ("fov", "fisheye") else "bundle",
            frames=names,
            evidence=facts,
            params=None,
            flags=[str(exc)],
            guidance=[
                "Add sideways motion, pitch and yaw around textured stationary objects.",
                "For a fixed camera, tilt a textured plane and use plane mode.",
            ],
        )
    result["projection"], flags = check_projection(
        result, depth_mm=depth_mm, budget_mm=budget_mm, reference=reference
    )
    result["flags"].extend(flags)
    result.update(
        schema="tiltcal.work.v1",
        status="review" if result["flags"] else "candidate",
        evidence=facts,
        frames=names,
    )
    return result
