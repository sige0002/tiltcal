"""Estimate shared intrinsics from a connected set of RGB feature tracks."""

from __future__ import annotations

from dataclasses import replace

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from .adjust import Lens, _derivatives, _sum, fit, focal_sensitivity, project
from .diagnostics import _CORNER_WARNINGS, capture_guidance, check_projection
from .matches import sample
from .reconstruct import distortion_grid, errors, grow, starts, unwarp
from .solver import Insufficient
from .tracks import build

_MODELS = {1: "Pinhole", 4: "Radial + center", 5: "Radial 2 + center"}


def _native(lens, size):
    if hasattr(lens, "native"):
        return lens.native(size)
    factor = np.array(size) / lens.size
    return [
        *(lens.f * factor).tolist(),
        *((lens.center + 0.5) * factor - 0.5).tolist(),
        float(lens.k1),
        float(lens.k2),
    ]


def _support(state, mask, xy):
    # Downweight long, nearly stationary gripper tracks. Reward reprojection
    # support rather than choosing a tiny component with very low residual.
    ix = mask.sum(0) >= 3
    m = mask[:, ix]
    v = xy[:, ix].copy()
    v[~m] = np.nan
    span = np.linalg.norm(np.nanstd(v, axis=0), axis=1) / state.lens.scale
    shift = np.clip(span / 0.05, 0.0, 1.0)
    e = errors(state, xy)[:, ix]
    weights = shift / np.sqrt(m.sum(0))
    return float((m * weights / (1 + (e / 0.85) ** 2)).sum())


def _initialize(xy, size, facts):
    span = np.linalg.norm(np.nanstd(xy, axis=0), axis=1) / max(size)
    xy = xy[:, span > 0.009]
    facts["mobile_tracks"] = xy.shape[1]
    choices = starts(xy, size)
    evidence = distortion_grid(xy, size, choices)
    support, radial = max(evidence, key=lambda a: a[0])
    if support <= 1.04 * evidence[0][0]:
        radial = 0.0
    facts["initial_radial"] = radial
    quartic = 0.75 * min(0.0, radial) ** 2
    pixels = unwarp(xy, Lens(size, max(size), radial=radial, quartic=quartic)) if radial else xy
    trials = []
    facts["starts"] = []
    for fraction in (0.45, 0.8, 1.4):
        entry = dict(initial_f_over_long_edge=fraction)
        facts["starts"].append(entry)
        try:
            state, mask = grow(pixels, size, choices, fraction)
            if radial:
                state.lens = replace(state.lens, radial=radial, quartic=quartic)
            value = _support(state, mask, xy)
            entry.update(
                support=value,
                fitted_f_over_long_edge=float(state.lens.f / max(size)),
                registered=int((mask.sum(1) >= 12).sum()),
            )
            trials.append((value, state, mask))
        except (Insufficient, np.linalg.LinAlgError, cv.error) as exc:
            entry["reason"] = (
                str(exc) if isinstance(exc, Insufficient) else "Unstable initialization"
            )
    if not trials:
        raise Insufficient("Could not reconstruct the clip. Add parallax, texture and overlap.")
    best, state, mask = max(trials, key=lambda v: v[0])
    facts["start_spread_pct"] = float(
        100 * max(abs(s.lens.f / state.lens.f - 1) for v, s, _ in trials if v >= best * 0.85)
    )
    return state, mask, xy


def _reserved(state, xy, mask, size):
    """Fit only reserved landmarks with the training cameras held fixed."""
    i, j0 = np.nonzero(mask)
    tracks, j = np.unique(j0, return_inverse=True)
    pts = state.X[tracks]
    target = xy[i, j0]
    R = state.R[i]
    for it in range(7):
        cam = (R @ pts[j, :, None])[:, :, 0] + state.t[i]
        residual = target - project(cam, state.lens)
        d2 = (residual**2).sum(1)
        if it == 6:
            # Model scores and the invalid-depth penalty stay in working
            # pixels. Only the displayed residual uses stored-image units.
            front = cam[:, 2] > 1e-6
            working = np.where(front, np.sqrt(d2), 1e3)
            scale = np.asarray(size) / state.lens.size
            if scale[0] == scale[1]:
                return working, np.median(working) * scale[0]
            native = np.linalg.norm(residual * scale, axis=1)
            penalty = 1e3 * max(size) / state.lens.scale
            return working, np.median(np.where(front, native, penalty))
        cam[:, 2] = np.maximum(cam[:, 2], 1e-6)
        jac = _derivatives(cam, state.lens, 0)[0][:, :, 3:] @ R
        jt = jac.transpose(0, 2, 1) / (1 + d2[:, None, None])
        h = _sum(jt @ jac, j, len(pts))
        b = _sum(jt @ residual[:, :, None], j, len(pts))
        pts += np.linalg.solve(h + 1e-6 * np.eye(3), b)[:, :, 0]


def _models(seed, xy, mask, size, *, solver=fit):
    # Split whole tracks, not individual observations. Matching, initialization
    # and the camera graph are shared, so this is an internal comparison only.
    ids = np.flatnonzero(mask.sum(0) >= 3)
    if len(ids) < 35:
        raise Insufficient("Fewer than 35 reconstructed tracks span three or more views.")
    held = np.zeros(len(seed.X), bool)
    held[ids[::5]] = True
    training = mask & ~held
    eligible = training.sum(1) >= 6
    reserved = mask & held & eligible[:, None]
    reserved &= reserved.sum(0) >= 3
    if reserved.sum() < 18:
        raise Insufficient("Too few tracks to compare camera models.")
    ranking = []

    fov = hasattr(seed.lens, "native")

    def initialize(count):
        if fov or count == 5:
            return seed
        return replace(seed, lens=Lens(seed.lens.size, seed.lens.f))

    models = {4: "FOV · square pixels"} if fov else _MODELS
    if hasattr(seed.lens, "k3"):
        models = {6: "Equidistant · k1 k2 k3"}
    for count, name in models.items():
        trial = solver(initialize(count), xy, training, count=count, steps=24, sigma=0.55)
        d, median_px = _reserved(trial, xy, reserved, size)
        if not np.isfinite(d).all():
            raise Insufficient("Unstable reserved depths.")
        # Soft clipping makes the comparison less sensitive to moving objects.
        loss = float(np.log1p(d**2).mean())
        value = loss + 0.35 * (count - 1) * np.log(len(d)) / training.sum()
        ranking.append(
            dict(
                name=name,
                params=_native(trial.lens, size),
                score=float(value),
                lens_dof=count,
                heldout_count=len(d),
                heldout_tracks=int(reserved.any(0).sum()),
                heldout_median_px=float(median_px),
            )
        )
    ranking.sort(key=lambda r: r["score"])
    dof = ranking[0]["lens_dof"]
    final = solver(initialize(dof), xy, mask, count=dof, steps=25, sigma=0.55)
    return final, ranking


def _refits(state, xy, mask, size, dof, *, solver=fit):
    params = []
    for drop in np.array_split(np.flatnonzero(mask.sum(1) >= 12), 4):
        m = mask.copy()
        m[drop] = False
        m &= m.sum(0) >= 2
        m &= (m.sum(1) >= 8)[:, None]
        if (m.sum(1) >= 8).sum() < 4 or (m.sum(0) >= 3).sum() < 25:
            continue
        try:
            alt = solver(state, xy, m, count=dof, steps=18, sigma=0.55)
        except np.linalg.LinAlgError:
            continue
        if alt is not state and (hasattr(alt.lens, "native") or alt.lens.covers_sensor()):
            params.append(_native(alt.lens, size))
    return params


def _report(seed, mask, xy, size, facts, *, solver=fit):
    state, ranking = _models(seed, xy, mask, size, solver=solver)
    lens = state.lens
    active = mask.sum(1) >= 12
    idx = np.flatnonzero(active)
    if len(idx) < 5:
        raise Insufficient("Fewer than five usable views. Increase the overlap.")
    R = state.R[idx]
    rv = Rotation.from_matrix(R @ R[0].T).as_rotvec()
    turn = np.degrees(rv[:, :2] - rv[:, :2].mean(0))
    tilt = np.linalg.svd(turn, compute_uv=False) / np.sqrt(len(turn))
    m = mask & (mask.sum(0) >= 3)
    v = errors(state, xy)[m] * max(size) / lens.scale
    if not np.isfinite(v).all():
        raise Insufficient("Unstable reconstructed depths.")
    facts.update(
        working_size=list(lens.size),
        observations_by_frame=m.sum(1).tolist(),
        participating_frames=len(idx),
        landmarks=int(m.any(0).sum()),
        observations=int(m.sum()),
        tilt_std_deg=tilt.tolist(),
    )
    scale = np.asarray(size) / lens.size
    points = [(xy[f, m[f]] + 0.5) * scale - 0.5 for f in idx]
    coverage, guidance = capture_guidance(points, size, turn)
    guidance.append("Translate while turning and keep static objects at different depths in view.")
    flags = []
    try:
        sensitivity = focal_sensitivity(state, mask, ranking[0]["lens_dof"])
    except np.linalg.LinAlgError:
        sensitivity = None
    facts["focal_noise_gain_pct"] = sensitivity
    if sensitivity is None or sensitivity > 5.0:
        flags.append("Weak focal constraint. Increase baseline and variation in viewpoint.")
    refits = _refits(state, xy, mask, size, ranking[0]["lens_dof"], solver=solver)
    if len(refits) < 4:
        flags.append("Too few stable view-group refits.")
    if len(idx) < max(8, 0.5 * len(mask)):
        flags.append("Too few sampled views joined the reconstruction.")
    if facts["landmarks"] < 100:
        flags.append("Fewer than 100 multi-view landmarks.")
    if np.sum(np.array(coverage) >= 2) < 8:
        flags.append("Limited coverage across multiple images.")
    if tilt[0] < 4 or tilt[1] < 1.5:
        flags.append("Weak rotation on one or both axes. Add pitch and yaw.")
    if facts.get("start_spread_pct", 0) > 8:
        flags.append("Similar support at conflicting focal lengths.")
    if sum("support" in a for a in facts["starts"]) < 2:
        flags.append("Only one initialization succeeded.")
    if not 0.30 < lens.f / lens.scale < 2.6 or max(abs(lens.dx), abs(lens.dy)) > 0.07 * lens.scale:
        flags.append("Extreme intrinsics. Check the crop, field of view and lens model.")
    params = _native(lens, size)
    if not lens.covers_sensor():
        flags.append(_CORNER_WARNINGS[len(params)])
    if np.median(v) * lens.scale / max(size) > 0.9:
        flags.append("Large residuals. Check scene motion, rolling shutter or distortion.")
    # Warnings use the original working-pixel threshold. Under a nonuniform
    # resize the displayed norm needs both components in stored pixels.
    if scale[0] != scale[1]:
        i, j = np.nonzero(m)
        cam = np.einsum("nij,nj->ni", state.R[i], state.X[j]) + state.t[i]
        v = np.linalg.norm((project(cam, lens) - xy[i, j]) * scale, axis=1)
    return dict(
        geometry="bundle",
        width=size[0],
        height=size[1],
        model_name=ranking[0]["name"],
        params=params,
        median_px=float(np.median(v)),
        p90_px=float(np.percentile(v, 90)),
        candidates=ranking,
        sensitivity=refits,
        used_indices=idx.tolist(),
        rotation_xy_deg=turn.tolist(),
        flags=flags,
        guidance=guidance,
        coverage=coverage,
    )


def analyze(source, *, depth_mm=500.0, budget_mm=None, reference=None):
    """Use image content for fitting. Compare to an optional calibration afterwards."""
    if depth_mm is None or any(
        not np.isfinite(v) or v <= 0 for v in (depth_mm, budget_mm) if v is not None
    ):
        raise ValueError("Depth and optional budget must be positive and finite")
    names = []
    facts = {}
    try:
        images, names, size = sample(source)
        xy, facts = build(images, facts)
        state, mask, xy = _initialize(xy, images[0].shape[::-1], facts)
        result = _report(state, mask, xy, size, facts)
    except (Insufficient, np.linalg.LinAlgError) as exc:
        return dict(
            schema="tiltcal.work.v1",
            status="insufficient",
            geometry="bundle",
            frames=names,
            evidence=facts,
            params=None,
            flags=[str(exc)],
            guidance=[
                "Move sideways and turn slowly around textured, stationary objects.",
                "For a fixed camera, use a tilted textured target and plane mode.",
            ],
        )
    diagnostic, flags = check_projection(
        result, depth_mm=depth_mm, budget_mm=budget_mm, reference=reference
    )
    result["flags"].extend(flags)
    result.update(
        schema="tiltcal.work.v1",
        status="review" if result["flags"] else "candidate",
        evidence=facts,
        frames=names,
        projection=diagnostic,
    )
    return result
