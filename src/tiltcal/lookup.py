"""Map model-output pixels into a checked view's local plane coordinates."""

from __future__ import annotations

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .camera import _points
from .export import reframe
from .verify import plane_points


def _outside(check, xy):
    hull = cv.convexHull(np.asarray(check["fit_xy"], np.float32))
    return [cv.pointPolygonTest(hull, tuple(p.tolist()), False) < 0 for p in xy]


def _sensitivity(transform, check, uv, xy):
    """Measure a one-pixel change along each image axis, with the pose fixed."""
    offsets = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    window = uv[:, None, :] + offsets
    valid = transform.contains(window.reshape(-1, 2)).reshape(-1, 4).all(axis=1)
    shifts = [None] * len(xy)
    for i in np.flatnonzero(valid):
        try:
            other = plane_points(check, transform.to_source(window[i]))
        except (ValueError, cv.error):
            continue
        shifts[i] = float(np.linalg.norm(other - xy[i], axis=1).max())
    return shifts


def board_points(report, pixels, *, view, crop=None, resize=None, pad=None, letterbox=None):
    """Map N×2 (u,v) pixels on the observed board plane into the board's own XY.

    Use a checks.json path or a verify_board result. The one-based view selects
    the original image. Optional image operations describe the mapping from
    that image to the one in which the input pixels are expressed. A comparison
    requires two poses fitted on the same correspondences in the same view.
    """
    if isinstance(report, (str, Path)):
        report = json.loads(Path(report).read_text(encoding="utf8"))
    if (
        not isinstance(report, dict)
        or report.get("schema") != "tiltcal.board.v1"
        or type(view) is not int
        or not 1 <= view <= len(report["views"])
    ):
        raise ValueError("Select an existing view in a board report")
    row = report["views"][view - 1]
    if "result" not in row:
        raise ValueError("This view had no pose estimate")
    check = row["result"]
    transform = reframe(check, crop=crop, resize=resize, pad=pad, letterbox=letterbox)
    uv = _points(pixels, 2)
    source = transform.to_source(uv)
    xy = plane_points(check, source)
    warnings = list(report.get("warnings", ()))
    data = dict(
        frame=row["frame"],
        view=view,
        unit=check["unit"],
        uv=uv.tolist(),
        source_uv=source.tolist(),
        valid_roi=transform.valid_roi,
        xy=xy.tolist(),
        one_pixel_shift=_sensitivity(transform, check, uv, xy),
        outside_fit_hull=_outside(check, xy),
        camera_status=report["camera_status"],
        board_status=report["status"],
        warnings=warnings,
    )
    if any(data["outside_fit_hull"]):
        warnings.append("A point lies outside the fitted corners. Inspect extrapolation.")
    if None in data["one_pixel_shift"]:
        warnings.append("A one-pixel shift could not be evaluated in all four directions.")
    if "comparison" in row:
        alternative = row["comparison"]
        for key in ("image_size", "fit_pixels", "fit_xy", "unit"):
            if not np.array_equal(check[key], alternative[key]):
                raise ValueError("The two poses must use the same plane, units and pixels")
        try:
            other = plane_points(alternative, source)
        except (ValueError, cv.error):
            warnings.append("Comparison lens could not intersect the plane at these pixels.")
        else:
            data["comparison"] = dict(
                xy=other.tolist(),
                delta=np.linalg.norm(other - xy, axis=1).tolist(),
                outside_fit_hull=_outside(alternative, other),
            )
            if any(data["comparison"]["outside_fit_hull"]):
                warnings.append("The comparison lens extrapolates beyond its fitted corners.")
    elif "paired" in report:
        warnings.append("No comparison pose for this view.")
    return data
