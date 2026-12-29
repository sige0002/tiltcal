"""Compare a lens against independent checks on one or more physical planes."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares

from .camera import Camera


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


def _poses(uv, xy, camera):
    pts = np.c_[xy, np.zeros(len(xy))]
    norm = camera.rays(uv)[:, :2].copy()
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
                if camera.model in ("plumb_bob", "rational_polynomial"):
                    r, t = cv.solvePnPRefineLM(
                        pts, uv, camera.K, camera.distortion, rot.copy(), trans.copy()
                    )
                    fit = cv.projectPoints(pts, r, t, camera.K, camera.distortion)[0][:, 0]
                else:

                    def residual(v):
                        xyz = pts @ cv.Rodrigues(v[:3])[0].T + v[3:]
                        if (xyz[:, 2] <= 1e-9).any():
                            return np.full(2 * len(pts), 1e9)
                        return (camera.project(xyz) - uv).ravel()

                    v = least_squares(residual, np.r_[rot.ravel(), trans.ravel()], method="lm").x
                    r, t = v[:3], v[3:, None]
                    fit = uv + residual(v).reshape(-1, 2)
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
    camera = Camera.read(camera, distortion)
    K, D, size = camera.K, camera.distortion, camera.size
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
    poses = _poses(uv, xy, camera)
    rms, T = poses[0]
    xyz = np.c_[truth, np.zeros(len(truth))]
    if ((xyz @ T[:, :3].T + T[:, 3])[:, 2] <= 0).any():
        raise ValueError("Check points behind the fitted camera")
    rays = camera.rays(val)
    observed = _intersection(T, rays)
    projected = camera.project(xyz @ T[:, :3].T + T[:, 3])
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
    homography = None
    try:
        H, _ = cv.findHomography(uv, xy)
        if H is not None:
            mapped = np.c_[val, np.ones(len(val))] @ H.T
            if np.isfinite(mapped).all() and np.all(abs(mapped[:, 2]) > 1e-10):
                homography = _stats(np.linalg.norm(mapped[:, :2] / mapped[:, 2:3] - truth, axis=1))
    except cv.error:
        pass
    homogeneous = np.vstack((T, [0.0, 0.0, 0.0, 1.0]))
    return dict(
        schema="tiltcal.plane-check.v1",
        unit=unit,
        image_size=size,
        distortion_model=camera.model,
        K=K.tolist(),
        distortion=D.tolist(),
        fit_pixels=uv.tolist(),
        fit_xy=xy.tolist(),
        fit_count=len(uv),
        check_count=len(val),
        fit_rms_px=rms,
        tilt_deg=float(np.degrees(np.arccos(np.clip(abs(T[2, 2]), 0.0, 1.0)))),
        plane_to_camera=homogeneous.tolist(),
        check_error=_stats(error),
        uncorrected_homography=homography,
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
    camera = Camera.read(check)
    T = np.asarray(check["plane_to_camera"], float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError("Expected a finite 4x4 pose")
    uv, _ = _points(pixels, pixels, check["image_size"])
    return _intersection(T[:3], camera.rays(uv))
