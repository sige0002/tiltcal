"""Compare a lens against independent checks on one or more physical planes."""

from __future__ import annotations

from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

from .diagnostics import _rays
from .export import camera_info


def intrinsics(camera, distortion=None):
    """Read a solve result, a ROS CameraInfo mapping, or a 3x3 OpenCV K array."""
    if isinstance(camera, (str, Path)):
        camera = yaml.safe_load(Path(camera).read_text(encoding="utf-8"))
    size = None
    if isinstance(camera, dict):
        if distortion is not None:
            raise ValueError("For custom distortion provide a 3x3 camera matrix")
        if "params" in camera:
            if camera["params"] is None:
                raise ValueError("The input has no lens estimate")
            camera = camera_info(camera)
        if camera.get("distortion_model") not in ("plumb_bob", "rational_polynomial"):
            raise ValueError("Expected a pinhole camera with OpenCV distortion")
        try:
            K = np.array(camera["camera_matrix"]["data"], float).reshape(3, 3)
            size = (camera["image_width"], camera["image_height"])
            distortion = camera["distortion_coefficients"]["data"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Malformed camera metadata") from exc
        if not all(isinstance(n, int) and n > 0 for n in size):
            raise ValueError("Expected positive camera dimensions")
    else:
        K = np.asarray(camera, dtype=float)
    D = np.zeros(5) if distortion is None else np.asarray(distortion, dtype=float).ravel()
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or not np.allclose(K[2], [0, 0, 1])
        or K[0, 1] != 0
        or K[1, 0] != 0
    ):
        raise ValueError("Expected a finite 3x3 OpenCV camera matrix with positive focal lengths")
    if not np.isfinite(D).all() or len(D) not in (4, 5, 8, 12, 14):
        raise ValueError("Expected an OpenCV distortion vector")
    return K, D, size


def _points(pixels, plane, size):
    a, b = (np.ascontiguousarray(x, dtype=np.float64) for x in (pixels, plane))
    if (
        a.ndim != 2
        or a.shape[1] != 2
        or a.shape != b.shape
        or not len(a)
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("Provide matching, finite N×2 pixel and plane coordinates")
    if size and (np.any(a < 0) or np.any(a > np.subtract(size, 1))):
        raise ValueError("Points lie outside the calibration image")
    return a, b


def _poses(uv, xy, K, D):
    pts = np.c_[xy, np.zeros(len(xy))]
    norm = _rays(uv, K, D)
    attempts = []
    for method in (cv.SOLVEPNP_IPPE, cv.SOLVEPNP_ITERATIVE):
        try:
            _, rotations, translations, _ = cv.solvePnPGeneric(
                pts, norm, np.eye(3), None, flags=method
            )
        except cv.error:
            continue
        for rot, trans in zip(rotations, translations):
            if not np.isfinite([rot, trans]).all():
                continue
            try:
                r, t = cv.solvePnPRefineLM(pts, uv, K, D, rot.copy(), trans.copy())
                fit = cv.projectPoints(pts, r, t, K, D)[0][:, 0]
                R = cv.Rodrigues(r)[0]
            except cv.error:
                continue
            T = np.column_stack((R, t))
            if not np.isfinite(T).all() or not np.isfinite(fit).all():
                continue
            if ((pts @ R.T + t.ravel())[:, 2] <= 0).any():
                continue
            if any(np.allclose(prev, T, atol=1e-6, rtol=1e-6) for _, prev in attempts):
                continue
            rms = float(np.sqrt(np.mean(np.sum((fit - uv) ** 2, axis=1))))
            attempts.append((rms, T))
    if not attempts:
        raise ValueError("Could not fit a front-facing pose")
    return sorted(attempts, key=lambda v: v[0])


def _intersection(T, rays):
    rotation = T[:, :3]
    t = T[:, 3]
    normal = rotation[:, 2]
    den = rays @ normal
    if np.any(np.abs(den) < 1e-7):
        raise ValueError("A check ray is parallel to the plane")
    z = (t @ normal) / den
    if np.any(z <= 0):
        raise ValueError("Plane intersection behind camera")
    return (rays * z[:, None] - t) @ rotation[:, :2]


def _stats(errors):
    return dict(
        median=float(np.median(errors)),
        p95=float(np.percentile(errors, 95)),
        maximum=float(np.max(errors)),
    )


def verify_plane(
    camera, fit_pixels, fit_xy, check_pixels, check_xy, *, distortion=None, unit="mm", budget=None
):
    """Fix the lens and estimate plane-to-camera pose from the fit rows only.

    Supply two disjoint sets of matching N×2 arrays. Pixel centers are zero-based.
    XY coordinates must be in one Euclidean frame on the observed plane.
    A raw K matrix implies a rectified image unless distortion is supplied.
    """
    if unit not in ("mm", "m", "square"):
        raise ValueError("Use mm, m or square for the plane unit")
    if budget is not None and (not np.isfinite(budget) or budget <= 0):
        raise ValueError("Budget must be positive and finite")
    K, D, size = intrinsics(camera, distortion)
    uv, xy = _points(fit_pixels, fit_xy, size)
    val, truth = _points(check_pixels, check_xy, size)
    if len(uv) < 4:
        raise ValueError("Need at least four fit points")
    for train, test in [(uv, val), (xy, truth)]:
        if len(np.unique(np.concatenate([train, test]), axis=0)) != len(train) + len(test):
            raise ValueError("Fit and check points must be distinct and disjoint")
        singular = np.linalg.svd(train - train.mean(0), compute_uv=False)
        if singular[-1] < 1e-5 * singular[0]:
            raise ValueError("Fit points are collinear or nearly collinear")
    poses = _poses(uv, xy, K, D)
    rms, T = poses[0]
    xyz = np.c_[truth, np.zeros(len(truth))]
    if ((xyz @ T[:, :3].T + T[:, 3])[:, 2] <= 0).any():
        raise ValueError("Check points behind the fitted camera")
    rays = np.c_[_rays(val, K, D), np.ones(len(val))]
    observed = _intersection(T, rays)
    projected = cv.projectPoints(xyz, cv.Rodrigues(T[:, :3])[0], T[:, 3], K, D)[0][:, 0]
    if not np.isfinite(projected).all() or not np.isfinite(observed).all():
        raise ValueError("Unstable check point projection")
    error = np.linalg.norm(observed - truth, axis=1)
    px = np.linalg.norm(projected - val, axis=1)
    hull = cv.convexHull(xy.astype(np.float32))
    outside = [bool(cv.pointPolygonTest(hull, tuple(p.tolist()), False) < 0) for p in truth]
    alternatives = []
    for cost, pose in poses[1:]:
        try:
            delta = float(np.max(np.linalg.norm(_intersection(pose, rays) - observed, axis=1)))
        except ValueError:
            delta = None
        alternatives.append(dict(fit_rms_px=cost, maximum_shift=delta))
    homogeneous = np.vstack((T, [0.0, 0.0, 0.0, 1.0]))
    return dict(
        schema="tiltcal.plane-check.v1",
        unit=unit,
        image_size=size,
        K=K.tolist(),
        distortion=D.tolist(),
        fit_pixels=uv.tolist(),
        fit_xy=xy.tolist(),
        fit_count=len(uv),
        check_count=len(val),
        fit_rms_px=rms,
        plane_to_camera=homogeneous.tolist(),
        check_error=_stats(error),
        check_pixels=_stats(px),
        budget=budget,
        within_budget_on_samples=None if budget is None else bool(error.max() <= budget),
        alternatives=alternatives,
        checks=[
            dict(
                pixel=a.tolist(),
                expected=b.tolist(),
                measured=c.tolist(),
                error=float(e),
                error_px=float(f),
                outside_fit_hull=g,
            )
            for a, b, c, e, f, g in zip(val, truth, observed, error, px, outside)
        ],
    )


def plane_points(check, pixels):
    """Intersect more pixels from the same fixed view with the fitted plane.

    Return XY in the declared plane unit. Camera, distortion and plane pose are
    taken from one verify_plane result. Extrapolation requires explicit review.
    """
    if check["schema"] != "tiltcal.plane-check.v1":
        raise ValueError("Expected a plane check result")
    K, D, _ = intrinsics(check["K"], check["distortion"])
    T = np.asarray(check["plane_to_camera"], float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError("Expected a finite 4x4 pose")
    uv, _ = _points(pixels, pixels, check["image_size"])
    return _intersection(T[:3], np.c_[_rays(uv, K, D), np.ones(len(uv))])
