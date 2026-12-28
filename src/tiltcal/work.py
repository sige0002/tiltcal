"""Independent calibration of one or more camera streams."""

from __future__ import annotations

import numpy as np

from .diagnostics import capture_guidance, check_projection
from .frames import observations
from .matches import inputs, pairs, sample
from .selection import choose_plane, choose_scene
from .solver import Insufficient


def _plane(images, size):
    (w, h), _, idx, ids, matched = observations(
        ((str(i), im) for i, im in enumerate(images)), frames=len(images), long_edge=960
    )
    ratio = np.array(size) / [w, h]
    raw = [((p + 0.5) * ratio - 0.5, (q + 0.5) * ratio - 0.5) for p, q in matched]
    result = choose_plane(raw, size)
    observed = [q for p, q in raw]
    observed.append(np.concatenate([p for p, q in raw]))
    normals = np.array([v["normal"] for v in result["views"]])
    axis = np.cross(result["reference_normal"], normals)
    length = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(length, normals @ result["reference_normal"])
    turns = axis * (angle / np.maximum(length, 1e-12))[:, None]
    result["rotation_xy_deg"] = np.degrees(turns[:, :2]).tolist()
    result["anchor"] = int(idx)
    result["used_indices"] = list(map(int, ids))
    return result, observed


def analyze(
    source,
    *,
    frames=32,
    geometry="scene",
    depth_mm=500.0,
    budget_mm=None,
    reference=None,
    start=0.0,
    duration=None,
    topic=None,
):
    """Return a measured candidate, a warning or an explicit refusal.

    The optional ROS reference participates only in diagnostics after fitting.
    Each input describes a single lens. The reported metric spread is conditional
    on this data and model family. It is not an accuracy certificate.
    """
    if geometry not in ("scene", "plane", "auto"):
        raise ValueError("Unknown geometry")
    facts = {}
    names = []
    if (
        not np.isfinite(depth_mm)
        or depth_mm <= 0
        or (budget_mm is not None and (not np.isfinite(budget_mm) or budget_mm <= 0))
    ):
        raise ValueError("Depth and optional budget must be positive and finite")
    try:
        images, names, size = sample(inputs(source, frames, start, duration, topic))
        if geometry != "plane":
            views, facts = pairs(images, size, facts)
        trial = None
        if geometry == "auto":
            geometry = "scene"
            if facts["homography_support"] > 0.75:
                try:
                    trial = _plane(images, size)
                except (Insufficient, np.linalg.LinAlgError):
                    pass
                if trial:
                    candidate = trial[0]
                    factor = max(1.0, max(size) / 960.0)
                    if (
                        candidate["median_px"] < 1.25 * factor
                        and candidate["p90_px"] < 3.0 * factor
                        and 1 + len(candidate["views"]) >= 0.6 * len(images)
                    ):
                        geometry = "plane"
        if geometry == "plane":
            result, points = trial if trial else _plane(images, size)
            facts["participating_frames"] = 1 + len(result["views"])
        else:
            result = choose_scene(views, size, len(images))
            by_frame = {}
            for pair in views:
                by_frame.setdefault(pair.i, []).append(pair.a)
                by_frame.setdefault(pair.j, []).append(pair.b)
            points = [np.unique(np.round(np.concatenate(v), 1), axis=0) for v in by_frame.values()]
        if not result["sensitivity"] and geometry != "plane":
            result["flags"].append("No stable refits. Collect more overlapping views.")
    except (Insufficient, np.linalg.LinAlgError) as exc:
        return dict(
            schema="tiltcal.work.v1",
            status="insufficient",
            geometry=geometry,
            frames=names,
            evidence=facts,
            params=None,
            flags=[str(exc)],
            guidance=[
                "Collect a short clip looking at static textured objects at different depths, moving sideways and tilting in two directions.",
                "For a fixed camera, rotate a textured planar target in view and select plane mode.",
            ],
        )
    result["coverage"], result["guidance"] = capture_guidance(
        points, size, np.asarray(result["rotation_xy_deg"])
    )
    if np.sum(np.array(result["coverage"]) >= 2) < 7:
        result["flags"].append("Too little sensor coverage in multiple frames.")
    if result["geometry"] == "scene":
        result["guidance"].append(
            "Translate as you turn. Keep both near and far static features visible."
        )
    else:
        result["guidance"] = [
            s.replace("stationary detail", "texture on the planar target")
            for s in result["guidance"]
        ]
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
