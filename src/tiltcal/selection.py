"""Camera-model selection and frame deletion diagnostics."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

from .scene import Geometry, Model, _residual, depth_support, estimate
from .solver import Insufficient, fit


def _choices(plane):
    for free in (False, True):
        for radial in (0, 2) if plane else (0, 1, 2):
            yield Model(free, radial)
    for radial in (0, 2):
        yield Model(True, radial, True)


def _score(model, error, parameters):
    loss = float(np.mean(np.log1p((error / 0.7) ** 2)))
    extra = len(model.columns) - 1
    return dict(
        name=model.name,
        heldout_loss=loss,
        score=loss + 0.012 * extra,
        params=parameters,
        heldout_median_px=float(np.median(abs(error))),
        heldout_count=int(error.size),
    )


def _track_split(views):
    """Keep all matches linked via the same image location in a single fold.

    This ranks models on already filtered matches. Pair discovery, RANSAC
    and coverage selection still use the complete set.
    """
    nodes = {}

    def indices(frame, xy):
        for x, y in np.rint(xy).astype(int):
            yield nodes.setdefault((frame, x, y), len(nodes))

    src, dst, sizes = [], [], []
    for i, j, a, b in views:
        src.extend(indices(i, a))
        dst.extend(indices(j, b))
        sizes.append(len(a))
    edges = coo_matrix((np.ones(len(src)), (src, dst)), shape=(len(nodes), len(nodes)))
    n, component = connected_components(edges, directed=False)
    groups = component[src]
    offsets = np.cumsum([0, *sizes[:-1]])
    rng = np.random.default_rng(122)
    for _ in range(256):
        hold = (rng.random(n) < 0.25)[groups]
        counts = np.add.reduceat(hold.astype(int), offsets)
        if (counts >= 2).all() and (np.array(sizes) - counts >= 10).all():
            return np.split(hold, offsets[1:])
    raise Insufficient("Too few distinct tracks to compare camera models. Add texture and overlap.")


def choose_plane(matches, size):
    masks = _track_split((0, j + 1, a, b) for j, (a, b) in enumerate(matches))
    train = []
    hold = []
    for (x, y), h in zip(matches, masks):
        train.append((x[~h], y[~h]))
        hold.append((x[h], y[h]))
    rows = []
    for model in _choices(True):
        try:
            error, k = fit(
                train,
                size,
                square=not model.aspect,
                centered=not model.center,
                pinhole=not model.radial,
                stability=False,
                _holdout=hold,
            )
            rows.append((_score(model, error, k), model))
        except (ValueError, np.linalg.LinAlgError):
            continue
    if not rows:
        raise Insufficient("No planar camera model could fit these views")
    rows.sort(key=lambda item: item[0]["score"])
    model = rows[0][1]
    out = fit(
        matches, size, square=not model.aspect, centered=not model.center, pinhole=not model.radial
    )
    out.update(geometry="plane", model_name=model.name, candidates=[r for r, _ in rows])
    return out


def _fit_scene(pairs, size, model):
    data = Geometry.make(pairs, size)
    initial = estimate(data, data.valid, Model())
    k, R, t = estimate(data, data.valid, model, initial)
    return data, k, R, t


def choose_scene(pairs, size, frame_count):
    data = Geometry.make(pairs, size)
    masks = _track_split((p.i, p.j, p.a, p.b) for p in pairs)
    hold = np.zeros_like(data.valid)
    for i, mask in enumerate(masks):
        hold[i, : len(mask)] = mask
    train = data.valid & ~hold
    initial = estimate(data, train, Model())
    rows = []
    for model in _choices(False):
        k, R, t = estimate(data, train, model, initial)
        e = _residual(data, k, R, t, model, False)
        rows.append((_score(model, e[hold], data.params(k)), model))
    rows.sort(key=lambda item: item[0]["score"])
    model = rows[0][1]
    data, k, R, t = _fit_scene(pairs, size, model)
    errors = np.abs(_residual(data, k, R, t, model, False))
    # Recompute geometry from scratch on overlapping subsets. Discard any
    # pair touching an omitted frame, including pairs spanning block edges.
    estimates = []
    excluded = []
    seen = set()
    for block in np.array_split(np.arange(frame_count), 4):
        ids = set(block.tolist())
        subset = [p for p in pairs if p.i not in ids and p.j not in ids]
        key = tuple((p.i, p.j) for p in subset)
        if len(subset) < 6 or len(subset) == len(pairs) or key in seen:
            continue
        seen.add(key)
        try:
            d, trial, _, _ = _fit_scene(subset, size, model)
            estimates.append(d.params(trial))
            excluded.append(block.tolist())
        except (ValueError, np.linalg.LinAlgError):
            continue
    rot = Rotation.from_matrix(R).as_rotvec()
    angles = np.degrees(np.linalg.norm(rot[:, :2], axis=1))
    spread = np.degrees(np.linalg.svd(rot[:, :2], compute_uv=False) / np.sqrt(len(rot)))
    per = np.array([np.median(e[m]) for e, m in zip(errors, data.valid)])
    support = depth_support(data, k, R, t)
    summary = [
        dict(
            first=int(p.i),
            second=int(p.j),
            matches=len(p.a),
            median_px=float(err),
            tilt_deg=float(angle),
            planar_fraction=p.planar,
            coverage=p.cover,
            depth_support=float(fraction),
        )
        for p, err, angle, fraction in zip(pairs, per, angles, support)
    ]
    flags = []
    if (
        min(k[:2]) < 0.24
        or max(k[:2]) > 3.3
        or max(abs(k[2:4])) > 0.26
        or abs(k[4]) > 1.4
        or abs(k[5]) > 2.8
        or not 0.63 < k[0] / k[1] < 1.60
    ):
        flags.append("Intrinsics near search limits. Check the optical model and cropping.")
    if np.mean(support < 0.65) > 0.25:
        flags.append(
            "Weak support for positive depth. Add translation and reduce moving foreground."
        )
    if len(estimates) < 4:
        flags.append("Incomplete time-block refits. Spread the motion through the clip.")
    if len(pairs) < 12:
        flags.append("Too few overlapping image pairs. Capture more overlapping motion.")
    if np.median([p.planar for p in pairs]) > 0.85:
        flags.append("Most pairs fit a single plane. Add scene depth or use planar calibration.")
    if spread[1] < 1.8 or np.percentile(angles, 75) < 5:
        flags.append("Weak rotation diversity. Turn about both pitch and yaw while translating.")
    if np.median(errors[data.valid]) > 1.0 or np.mean(per > 1.5) > 0.20:
        flags.append("Large epipolar residuals. Avoid blur, rolling shutter and moving objects.")
    return dict(
        geometry="scene",
        model_name=model.name,
        params=data.params(k),
        sensitivity=estimates,
        omitted_frames=excluded,
        pairs=summary,
        flags=flags,
        candidates=[r for r, _ in rows],
        width=int(size[0]),
        height=int(size[1]),
        rotation_rms_deg=spread.tolist(),
        rotation_xy_deg=np.degrees(rot[:, :2]).tolist(),
        median_px=float(np.median(errors[data.valid])),
        p90_px=float(np.percentile(errors[data.valid], 90)),
    )
