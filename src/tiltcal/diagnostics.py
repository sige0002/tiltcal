"""Projection checks for an optical-depth plane, in the camera frame."""

from __future__ import annotations

from pathlib import Path

import cv2 as cv
import numpy as np
import yaml


def _grid(width, height):
    mesh = np.meshgrid(np.linspace(0.1, 0.9, 9), np.linspace(0.1, 0.9, 7))
    return np.stack(mesh, axis=-1).reshape(-1, 2) * [width - 1, height - 1]


def _rays(pixels, K, D):
    values = cv.undistortPointsIter(
        pixels.reshape(-1, 1, 2),
        K,
        D,
        None,
        None,
        (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 60, 1e-11),
    ).reshape(-1, 2)
    back = cv.projectPoints(np.c_[values, np.ones(len(values))], np.zeros(3), np.zeros(3), K, D)[0][
        :, 0
    ]
    if not np.isfinite(back).all() or np.max(np.linalg.norm(back - pixels, axis=1)) > 0.2:
        raise ValueError("Lens inversion failed on the evaluation grid")
    return values


def rays(params, size):
    if len(params) == 5:
        from .camera import Camera

        return Camera.read(
            dict(params=params, distortion_model="fov", width=size[0], height=size[1])
        ).rays(_grid(*size))[:, :2]
    fx, fy, cx, cy, k1, k2 = params
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    return _rays(_grid(*size), K, np.array([k1, k2, 0.0, 0.0]))


def _distances(base, alternatives, depth):
    if not alternatives:
        return None
    distance = depth * np.linalg.norm(np.array(alternatives) - base, axis=-1).max(axis=0)
    return dict(
        max_mm=float(distance.max()),
        median_mm=float(np.median(distance)),
        p90_mm=float(np.percentile(distance, 90)),
        grid_mm=distance.reshape(7, 9).tolist(),
    )


def _reference(source, size):
    values = (
        yaml.safe_load(Path(source).read_text(encoding="utf-8"))
        if isinstance(source, (str, Path))
        else source
    )
    if isinstance(values, dict) and (
        "params" in values or values.get("distortion_model") == "equidistant"
    ):
        from .camera import Camera

        ref = Camera.read(values)
        if ref.size != tuple(size):
            raise ValueError("Reference calibration resolution differs from input")
        return ref.rays(_grid(*size))[:, :2]
    if not isinstance(values, dict):
        raise ValueError("Expected ROS camera_info calibration")
    try:
        dims = values["image_width"], values["image_height"]
        K = np.asarray(values["camera_matrix"]["data"], float).reshape(3, 3)
        D = np.asarray(values["distortion_coefficients"]["data"], float)
        model = values["distortion_model"]
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError("Expected ROS camera_info calibration") from exc
    if dims != tuple(size):
        raise ValueError("Reference calibration resolution differs from input")
    if (
        model not in ("plumb_bob", "rational_polynomial")
        or D.ndim != 1
        or len(D) not in (4, 5, 8, 12, 14)
        or not np.isfinite(K).all()
        or np.min(np.diag(K)) <= 0
        or not np.isfinite(D).all()
        or not np.allclose(K[2], [0, 0, 1])
        or K[0, 1]
        or K[1, 0]
    ):
        raise ValueError("Unsupported camera_info intrinsics")
    return _rays(_grid(*size), K, D)


def check_projection(result, *, depth_mm=500.0, budget_mm=None, reference=None):
    """Describe resampling sensitivity separately from disagreement with a supplied reference."""
    if not np.isfinite(depth_mm) or depth_mm <= 0:
        raise ValueError("Use a positive depth in mm")
    if budget_mm is not None and (not np.isfinite(budget_mm) or budget_mm <= 0):
        raise ValueError("Use a positive diagnostic budget in mm")
    params = result["params"]
    size = (result["width"], result["height"])
    errors = []
    out = dict(
        depth_mm=depth_mm, budget_mm=budget_mm, refits=None, models=None, split=None, reference=None
    )
    ref = None if reference is None else _reference(reference, size)
    try:
        base = rays(params, size)
    except ValueError as exc:
        return out, [str(exc)]
    corners = np.array(
        [[0.0, 0.0], [0.0, size[1] - 1.0], [size[0] - 1.0, 0.0], [size[0] - 1.0, size[1] - 1.0]]
    )
    try:
        if len(params) == 6:
            fx, fy, cx, cy, k1, k2 = params
            _rays(
                corners,
                np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]),
                np.array([k1, k2, 0.0, 0.0]),
            )
    except ValueError:
        errors.append("Lens inversion failed at a corner. Avoid exporting edge rays.")
    if ref is not None:
        out["reference"] = _distances(base, [ref], depth_mm)
    trials = result["sensitivity"]
    if trials:
        all_k = np.array([params, *trials])
        out["parameter_ranges"] = np.stack([all_k.min(axis=0), all_k.max(axis=0)]).tolist()
        df = float(np.max(abs(all_k[:, :2] / np.array(params[:2]) - 1)))
        out["max_focal_change_pct"] = 100 * df
        if df > 0.05 and result.get("geometry") != "plane":
            errors.append("Focal length changes by over 5% on refits.")
        if (
            np.max(abs(all_k[:, 2:4] - params[2:4])) > 0.04 * max(size)
            and result.get("geometry") != "plane"
        ):
            errors.append("Principal point changes by over 4% of the long edge on refits.")
    candidates = result["candidates"]
    comparable = [c for c in candidates if c["score"] <= candidates[0]["score"] + 0.03]
    out["near_models"] = [c["name"] for c in comparable]
    training = candidates[0]["params"]
    for key, options in [
        ("refits", trials),
        ("split", [training]),
        ("models", [c["params"] for c in comparable[1:]]),
    ]:
        try:
            origin = rays(training, size) if key == "models" else base
            out[key] = _distances(origin, [rays(p, size) for p in options], depth_mm)
        except ValueError:
            errors.append(f"Invalid ray grid in {key}. Inspect the image edges.")
        else:
            if key == "split" and out[key]["p90_mm"] > depth_mm * 0.06:
                errors.append("The fitted rays change substantially when all tracks are used.")
            if key == "models" and out[key] and out[key]["p90_mm"] > depth_mm * 0.06:
                errors.append("Models with similar validation scores disagree on ray geometry.")
    if budget_mm is not None:
        if out["refits"] is None:
            errors.append("No refit grid to compare against the budget.")
        for key in ("refits", "models", "split", "reference"):
            if out[key] and out[key]["max_mm"] > budget_mm:
                errors.append(f"Grid maximum exceeds the requested budget ({key}).")
    return out, errors


def capture_guidance(tracks, size, rotation):
    """Find poorly covered cells and the axis with less observed tilt."""
    cells = np.zeros((3, 4), int)
    for p in tracks:
        counts = np.histogram2d(p[:, 1], p[:, 0], bins=(3, 4), range=[[0, size[1]], [0, size[0]]])[
            0
        ]
        cells += counts >= 2
    row, col = np.unravel_index(np.argmin(cells), cells.shape)
    where = (
        ["top", "middle", "bottom"][row]
        + " "
        + ["left", "center-left", "center-right", "right"][col]
    )
    energy = np.mean(np.square(rotation), axis=0)
    axis = "pitch" if energy[0] < energy[1] else "yaw"
    direction = "up and down" if axis == "pitch" else "left and right"
    tips = [
        f"Vary {axis} by looking {direction} from two new viewpoints. Aim for about 20 degrees and retain overlap."
    ]
    if cells.min() < 3:
        tips.append(f"Keep stationary detail in the {where} of the frame across multiple views.")
    return cells.tolist(), tips
