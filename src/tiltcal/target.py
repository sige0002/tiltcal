"""Calibrate a fixed lens from different poses of a flat chessboard."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import islice
from numbers import Real
from pathlib import Path

import cv2 as cv
import numpy as np

from .board import _sources, corners, save_board, split, summarize
from .camera import Camera
from .verify import verify_plane

_MODELS = {
    "pinhole": cv.CALIB_ZERO_TANGENT_DIST | cv.CALIB_FIX_K1 | cv.CALIB_FIX_K2 | cv.CALIB_FIX_K3,
    "radial1": cv.CALIB_ZERO_TANGENT_DIST | cv.CALIB_FIX_K2 | cv.CALIB_FIX_K3,
    "brown4": cv.CALIB_FIX_K3,
    "brown5": 0,
}
_FAILURES = (cv.error, ValueError, np.linalg.LinAlgError, FloatingPointError)


def _observe(source, frames, grid, color_order):
    if isinstance(source, (str, Path)):
        stream = _sources(Path(source), frames)
    else:
        from .api import _arrays

        stream = islice(_arrays(source, frames, color_order), frames)
    rows, detections = [], []
    size = None
    for name, gray in stream:
        if gray is None or min(gray.shape) < 2:
            raise ValueError("Expected readable images")
        if size is None:
            size = gray.shape[::-1]
        if gray.shape[::-1] != size:
            raise ValueError("All calibration images must have the same stored dimensions")
        rows.append(dict(frame=name, sha256_gray=hashlib.sha256(gray.tobytes()).hexdigest()))
        detections.append(corners(gray, grid))
    if not rows:
        raise ValueError("No calibration images found")
    return size, rows, detections


def _distinct(size, grid, rows, detections):
    # Reject repeat captures without depending on grid ordering or a lens model.
    # Earlier frames alone can suppress later frames, never the reverse.
    seen, hashes, kept = {}, {}, []
    cols = grid[0]
    limit = max(1.0, 0.004 * np.hypot(*size))
    for i, (row, uv) in enumerate(zip(rows, detections, strict=True)):
        if uv is None:
            row["reason"] = "Grid not detected"
            continue
        digest = row.get("sha256_gray")
        if digest is not None:
            if digest in hashes:
                row.update(reason="Repeated image", duplicate_of=hashes[digest])
                continue
            hashes[digest] = i
        quad = uv[[0, cols - 1, -1, -cols]]
        for j, other in seen.items():
            distance = np.linalg.norm(quad[:, None] - other[None, :], axis=2)
            if max(distance.min(0).max(), distance.min(1).max()) <= limit:
                row.update(reason="Near-duplicate board placement", duplicate_of=j)
                break
        else:
            kept.append(i)
            seen[i] = quad
    return kept


def _fit(xy, views, size, model):
    """Fit a single model, rejecting high residuals only on its training views."""
    obj = np.ascontiguousarray(np.c_[xy, np.zeros(len(xy))], np.float32)
    ids = list(views)
    for iteration in range(4):
        if len(ids) < 6:
            raise ValueError("Fewer than six training views remain")
        rms, K, D, rotations, offsets = cv.calibrateCamera(
            [obj] * len(ids),
            [np.ascontiguousarray(views[i], np.float32) for i in ids],
            size,
            None,
            None,
            flags=_MODELS[model] | cv.CALIB_USE_QR,
        )
        lens = Camera(K, D, size)
        errors, normals = [], []
        for i, r, t in zip(ids, rotations, offsets, strict=True):
            R = cv.Rodrigues(r)[0]
            normals.append(R[:, 2])
            image = lens.project(obj @ R.T + t.ravel())
            errors.append(float(np.mean(np.linalg.norm(image - views[i], axis=1))))
        if not np.isfinite([rms, *errors]).all():
            raise ValueError("Nonfinite calibration")
        if iteration == 3:
            break
        threshold = max(1e-4, 2 * np.median(errors))
        keep = [i for i, error in zip(ids, errors, strict=True) if error <= threshold]
        if len(keep) == len(ids):
            break
        ids = keep
    normals = np.array(normals)
    tilt = np.degrees(np.arccos(np.clip(abs(normals[:, 2]), 0, 1)))
    span = np.degrees(np.arccos(np.clip(abs(normals @ normals.T), 0, 1)))
    hull = cv.convexHull(np.vstack([views[i] for i in ids]).astype(np.float32))
    return lens, dict(
        rows=ids,
        rejected=[i for i in views if i not in ids],
        rms_px=float(rms),
        mean_error_px=errors,
        max_tilt_deg=float(tilt.max()),
        normal_span_deg=float(span.max()),
        tilted_views=int(np.sum(tilt >= 10)),
        hull_fraction=float(cv.contourArea(hull) / np.prod(size)),
    )


def _guard(lens, fit):
    w, h = lens.size
    if fit["normal_span_deg"] < 15 or fit["tilted_views"] < 3:
        raise ValueError("Little change of board normal. Tilt the board in different directions")
    if not (
        0 <= lens.K[0, 2] < w
        and 0 <= lens.K[1, 2] < h
        and 0.15 * max(w, h) < min(lens.focal) <= max(lens.focal) < 8 * max(w, h)
    ):
        raise ValueError("Implausible focal length or principal point. Check pose diversity")
    # Probe both center and periphery. This finite grid cannot certify the lens.
    pixels = np.array(np.meshgrid(np.linspace(0, w - 1, 7), np.linspace(0, h - 1, 5)))
    lens.rays(pixels.reshape(2, -1).T)


def _check(lens, uv, xy, mask, unit="square", budget=None):
    return verify_plane(lens, uv[mask], xy[mask], uv[~mask], xy[~mask], unit=unit, budget=budget)


def _candidate(xy, mask, views, folds, size, model, record):
    errors, focals = [], []
    for block in folds:
        ids = set(block)
        train = {i: view for i, view in views.items() if i not in ids}
        fold = dict(test_rows=block, fit_rows=[])
        record["folds"].append(fold)
        lens, fit = _fit(xy, train, size, model)
        fold.update(fit_rows=fit["rows"], rejected=fit["rejected"])
        _guard(lens, fit)
        focals.append(lens.focal)
        for i in block:
            result = _check(lens, views[i], xy, mask)
            point_errors = np.array([c["error"] for c in result["checks"]])
            errors.append(float(np.sqrt(np.mean(point_errors**2))))
    score = float(np.median(errors) + 0.25 * np.percentile(errors, 90))
    if not np.isfinite(score):
        raise ValueError("Invalid selection score")
    lens, fit = _fit(xy, views, size, model)
    _guard(lens, fit)
    record.update(
        score_squares=score,
        view_rms_squares=errors,
        fold_focal_px=np.asarray(focals).tolist(),
        relative_focal_span=float(np.max(np.ptp(focals, axis=0) / lens.focal)),
    )
    return lens, fit


def _evaluate(camera, rows, detections, grid, square_mm, budget_mm=None):
    xy, mask = split(grid)
    xy *= square_mm or 1.0
    unit = "mm" if square_mm is not None else "square"
    holdout = []
    for original in rows:
        row = original.copy()
        holdout.append(row)
        if "reason" in row:
            continue
        try:
            row["result"] = _check(camera, detections[row["index"]], xy, mask, unit, budget_mm)
        except _FAILURES as exc:
            row["reason"] = str(exc)
    return summarize(camera, holdout, grid, square_mm, budget_mm)


def _ordinary(xy, views, size):
    """A single five-coefficient fit on the same development detections."""
    obj = np.ascontiguousarray(np.c_[xy, np.zeros(len(xy))], np.float32)
    rms, K, D, _, _ = cv.calibrateCamera(
        [obj] * len(views),
        [np.ascontiguousarray(view, np.float32) for view in views.values()],
        size,
        None,
        None,
    )
    if not np.isfinite(rms):
        raise ValueError("Nonfinite OpenCV calibration")
    return Camera(K, D, size), float(rms)


def _solve(size, observations, detections, grid, square_mm, budget_mm=None, *, cut=None):
    xy, mask = split(grid)
    rows = [dict(r) for r in observations]
    # Split by sampled index before looking for usable views. No tuning or
    # fitting uses the final group, even when those images are unusable.
    if cut is None:
        cut = len(rows) * 4 // 5
    for i, row in enumerate(rows):
        row.update(index=i, role="development" if i < cut else "holdout")
    unique = _distinct(size, grid, rows, detections)
    views = {i: detections[i] for i in unique if i < cut}
    result = dict(
        schema="tiltcal.target.v1",
        status="insufficient",
        image_size=size,
        grid=grid,
        square_mm=square_mm,
        budget_mm=budget_mm,
        sampled=len(rows),
        detected=sum(uv is not None for uv in detections),
        development=len(views),
        holdout_start=cut,
        views=rows,
        selection=[],
        warnings=[],
    )
    warnings = result["warnings"]
    if len(views) < 9:
        warnings.append(
            "Need nine distinct detected board placements before the final fifth. "
            "Move, tilt and turn the whole board while keeping all inner corners visible."
        )
        return result
    folds = [block.tolist() for block in np.array_split(list(views), 3)]
    options = []
    for model in _MODELS:
        record = dict(model=model, folds=[])
        result["selection"].append(record)
        try:
            lens, fit = _candidate(xy, mask, views, folds, size, model, record)
        except _FAILURES as exc:
            record["reason"] = str(exc)
            continue
        options.append((record, lens, fit))
    if not options:
        warnings.append(
            "No model passed the training and selection checks. "
            "Use different tilts and distances, including oblique views near the image edges."
        )
        return result
    best = min(r["score_squares"] for r, _, _ in options)
    selected, lens, fit = next(x for x in options if x[0]["score_squares"] <= 1.01 * best)
    result.update(
        status="candidate",
        selected_model=selected["model"],
        fit=fit,
        K=lens.K.tolist(),
        distortion=lens.distortion.tolist(),
        distortion_model=lens.model,
    )
    if selected["relative_focal_span"] > 0.05:
        warnings.append("Focal estimates vary by over 5% across development folds.")
    if fit["hull_fraction"] < 0.3:
        warnings.append("Board corners cover less than 30% of the image. Include peripheral views.")

    for i in views:
        rows[i]["used_for_fit"] = i in fit["rows"]
    check = _evaluate(result, rows[cut:], detections, grid, square_mm, budget_mm)
    if check["status"] == "exceeded":
        warnings.append("At least one unused corner exceeds the requested millimetre budget.")
    if check["usable"] < 2:
        warnings.append(
            "Need at least two different usable holdout poses. Verify on a new recording."
        )
    warnings.extend(check["warnings"])
    if warnings:
        result["status"] = check["camera_status"] = "review"
    check["warnings"] = warnings.copy()
    result["holdout"] = check

    # This reference is for comparison only. Never choose a lens on these views.
    try:
        base, rms = _ordinary(xy, views, size)
        control = _evaluate(base, rows[cut:], detections, grid, square_mm, budget_mm)

        def usable(report):
            return [v["index"] for v in report["views"] if "result" in v]

        result["opencv"] = dict(
            fit_rows=list(views),
            fit_rms_px=rms,
            holdout_rows=usable(control),
            same_views=usable(control) == usable(check),
            error=control["error"],
            checks=control["checks"],
            unit=control["unit"],
            status=control["status"],
        )
    except _FAILURES as exc:
        result["opencv"] = dict(status="insufficient", reason=str(exc))
    check["target"] = dict(
        model=selected["model"],
        development=len(views),
        retained=len(fit["rows"]),
        fit_rms_px=fit["rms_px"],
        normal_span_deg=fit["normal_span_deg"],
        fold_focal_span=selected["relative_focal_span"],
        opencv=result["opencv"],
    )
    return result


def calibrate_board(
    source, *, grid=(9, 6), frames=40, square_mm=None, budget_mm=None, color_order="rgb"
):
    """Estimate a fixed pinhole/Brown lens from a video, photo folder or uint8 frames.

    Pass (columns, rows) of inner corners and optionally the physical square
    pitch in millimetres. Pause at multiple tilts. The final fifth of sampled
    images is set aside before fitting and model selection. A budget in mm
    requires the measured pitch and only affects the evaluation. Indices
    are zero-based sampled rows. A status of 'insufficient' carries no lens.
    """
    if color_order not in ("rgb", "bgr"):
        raise ValueError("color_order must be rgb or bgr")
    if not isinstance(frames, int) or isinstance(frames, bool) or not 1 <= frames <= 80:
        raise ValueError("Choose 1 to 80 frames")
    for length in (square_mm, budget_mm):
        if length is not None and (
            isinstance(length, (bool, np.timedelta64))
            or not isinstance(length, Real)
            or not np.isfinite(float(length))
            or length <= 0
        ):
            raise ValueError("Use positive finite millimetre lengths")
    if budget_mm is not None and square_mm is None:
        raise ValueError("A positive mm budget requires --square-mm")
    if square_mm is not None:
        square_mm = float(square_mm)
    if budget_mm is not None:
        budget_mm = float(budget_mm)
    try:
        grid = tuple(grid)
    except TypeError as exc:
        raise ValueError("Use two integers for inner corners") from exc
    if len(grid) != 2 or any(type(value) is not int for value in grid):
        raise ValueError("Use two integers for inner corners")
    split(grid)
    size, rows, detections = _observe(source, frames, grid, color_order)
    return _solve(size, rows, detections, grid, square_mm, budget_mm)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="tiltcal target",
        description=__doc__,
        epilog="Keep focus and zoom fixed. Tilt the board throughout the sequence. "
        "The last fifth is reserved for checks. Need nine distinct earlier views.",
    )
    p.add_argument("source", type=Path, help="Video or photo folder with tilted board views")
    p.add_argument(
        "--grid",
        nargs=2,
        type=int,
        default=(9, 6),
        metavar=("COLUMNS", "ROWS"),
        help="Number of inner corners, default 9 6",
    )
    p.add_argument("--frames", type=int, default=40, help="Sample up to 80 views (default 40)")
    p.add_argument("--square-mm", type=float, help="Optional physical square pitch")
    p.add_argument("--budget-mm", type=float, help="Flag any holdout point above this error")
    p.add_argument("--out", type=Path, default=Path("lens"))
    args = p.parse_args(argv)
    try:
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            raise ValueError("Choose an empty output directory")
        result = calibrate_board(
            args.source,
            grid=args.grid,
            frames=args.frames,
            square_mm=args.square_mm,
            budget_mm=args.budget_mm,
        )
        data = json.dumps(result, indent=2, allow_nan=False)
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "result.json").open("x", encoding="utf8") as stream:
            stream.write(data + "\n")
        print(
            f"Detected {result['detected']}/{result['sampled']} views, "
            f"{result['development']} distinct development poses. {result['status']}"
        )
        if result["status"] != "insufficient":
            check = result["holdout"]
            save_board(check, args.out)
            print(
                f"Selected {result['selected_model']}, used {len(result['fit']['rows'])} views. "
                f"Holdout {check['usable']}/{check['sampled']} views, {check['checks']} corners."
            )
            if check["error"]:
                err = check["error"]
                print(
                    f"Holdout median {err['median']:.5g}, p95 {err['p95']:.5g}, "
                    f"maximum {err['maximum']:.5g} {check['unit']}."
                )
            ref = result["opencv"]
            if ref.get("same_views") and ref["error"]:
                print(
                    f"OpenCV single fit on the same input, holdout median "
                    f"{ref['error']['median']:.5g}, p95 {ref['error']['p95']:.5g}, "
                    f"maximum {ref['error']['maximum']:.5g} {ref['unit']}."
                )
            else:
                print("No matching OpenCV comparison. See result.json.")
            print(args.out / "report.html")
        if result["status"] == "insufficient":
            for record in result["selection"]:
                print(f"{record['model']}: {record['reason']}")
        for warning in result["warnings"]:
            print(warning)
        print(args.out / "result.json")
        return 0 if result["status"] == "candidate" else 2
    except (OSError, ValueError, cv.error, np.linalg.LinAlgError) as exc:
        print(f"tiltcal target: {exc}", file=sys.stderr)
        return 1
