"""Measure errors on an additional recording of a chessboard."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from importlib.resources import files
from itertools import islice
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

from .camera import Camera
from .frames import _EXT, _read
from .stream import _still, _stills
from .verify import _stats, verify_plane


def split(grid):
    """Use alternating corners to fit the board pose. Hold the other parity out."""
    cols, rows = grid
    if min(cols, rows) < 3 or max(cols, rows) > 100:
        raise ValueError("Use 3–100 inner corners on each axis")
    points = np.indices((rows, cols))[::-1].reshape(2, -1).T
    return points.astype(float), points.sum(1) % 2 == 0


def corners(gray, grid):
    # The SB detector can block in OpenCL on some drivers. Keep this operation
    # on the CPU, restoring the caller's thread-local OpenCV preference.
    was_enabled = cv.ocl.useOpenCL()
    try:
        cv.ocl.setUseOpenCL(False)
        ok, uv = cv.findChessboardCornersSB(gray, grid, flags=cv.CALIB_CB_NORMALIZE_IMAGE)
    finally:
        cv.ocl.setUseOpenCL(was_enabled)
    return uv[:, 0] if ok else None


def _sources(path, n):
    if path.is_dir():
        yield from _stills(path, n)
    elif path.is_file() and path.suffix.lower() in _EXT:
        yield path.name, _still(path)
    else:
        yield from _read(path, n)


def _prior_images(camera):
    """Return exact sampled image hashes when the input includes fit history."""
    if not isinstance(camera, dict):
        return {}
    prior = dict.fromkeys(camera.get("frame_sha256_gray", ()), "Lens estimation image")
    if camera.get("schema") == "tiltcal.target.v1":
        for view in camera["views"]:
            if digest := view.get("sha256_gray"):
                if view.get("role") == "holdout":
                    prior.setdefault(digest, "Previous holdout image")
                else:
                    prior[digest] = "Board calibration image"
    return prior


def verify_board(
    camera,
    source,
    *,
    grid=(9, 6),
    frames=16,
    square_mm=None,
    budget_mm=None,
    color_order="rgb",
    preview=False,
    topic=None,
    against=None,
):
    """Use a different recording from the lens fit. Never refit intrinsics here.

    Pass against=another_camera to check the same corners and compare errors
    only where both poses succeeded. The budget applies to the primary lens.

    Exclude repeated grayscale images, including prior samples when supplied
    with a calibration result. Re-encoding, unsampled frames and cameras
    without history can escape this check. Capture new board poses.
    """
    if not 1 <= frames <= 80:
        raise ValueError("Choose 1 to 80 frames")
    if square_mm is not None and (not np.isfinite(square_mm) or square_mm <= 0):
        raise ValueError("Use a positive physical square pitch")
    if budget_mm is not None and (
        not np.isfinite(budget_mm) or budget_mm <= 0 or square_mm is None
    ):
        raise ValueError("A positive mm budget requires --square-mm")
    grid = tuple(grid)
    xy, fit = split(grid)
    unit = "square" if square_mm is None else "mm"
    xy *= square_mm or 1.0
    camera = Camera._source(camera)
    lens = Camera.read(camera)
    size = lens.size
    if size is None:
        raise ValueError("Supply a calibration with the stored image resolution")
    rows = []
    prior = _prior_images(camera)
    lenses = {"result": lens}
    if against is not None:
        against = Camera._source(against)
        alternate = Camera.read(against)
        if alternate.size != size:
            raise ValueError("The two calibrations must use the same resolution")
        prior.update(_prior_images(against))
        lenses["comparison"] = alternate
    seen = {}
    reused = 0
    if color_order not in ("rgb", "bgr"):
        raise ValueError("color_order must be rgb or bgr")
    if topic:
        from .bag import frames as samples

        if not isinstance(source, (str, Path)):
            raise ValueError("Use a bag path with an image topic")
        views = samples(source, topic, frames)
    elif isinstance(source, (str, Path)):
        views = _sources(Path(source), frames)
    else:
        from .api import _arrays

        views = islice(_arrays(source, frames, color_order), frames)
    for name, im in views:
        if im.shape[::-1] != size:
            raise ValueError("Check images must match the calibration resolution")
        digest = hashlib.sha256(np.ascontiguousarray(im)).hexdigest()
        row = dict(frame=name, sha256_gray=digest)
        if preview:
            ok, data = cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, 84])
            if not ok:
                raise ValueError("Could not encode the requested preview")
            row["preview_jpeg"] = base64.b64encode(data).decode("ascii")
        rows.append(row)
        if digest in prior:
            row["reason"] = prior[digest]
            reused += 1
            continue
        if digest in seen:
            row.update(reason="Repeated verification image", duplicate_of=seen[digest])
            reused += 1
            continue
        seen[digest] = len(rows) - 1
        try:
            uv = corners(im, grid)
            if uv is None:
                row["reason"] = "Grid not detected"
                continue
        except (ValueError, cv.error, np.linalg.LinAlgError) as exc:
            row["reason"] = str(exc)
            continue
        for key, model in lenses.items():
            try:
                row[key] = verify_plane(
                    model, uv[fit], xy[fit], uv[~fit], xy[~fit], unit=unit, budget=budget_mm
                )
                row[key]["image_size"] = size
            except (ValueError, cv.error, np.linalg.LinAlgError) as exc:
                field = "reason" if key == "result" else "comparison_reason"
                row[field] = str(exc)
    result = summarize(camera, rows, grid, square_mm, budget_mm)
    if against is not None:
        result["paired"] = _paired(against, rows, grid, square_mm, budget_mm)
        paired = result["paired"]
        if not paired["views"]:
            result["warnings"].append("No shared usable views for the comparison.")
        elif paired["views"] < max(paired["other_usable"], result["usable"]):
            result["warnings"].append(
                "The two lenses differ in coverage. Compare paired views only."
            )
        if paired["camera_status"] == "review":
            result["warnings"].append("The comparison lens was flagged for review.")
    if reused:
        unit = "image" if reused == 1 else "images"
        result["warnings"].append(
            f"Excluded {reused} repeated or previously sampled {unit}. Use a new recording."
        )
    return result


def _paired(against, rows, grid, pitch, budget):
    """Keep the denominator, missing views and both error vectors visible."""
    views = [i for i, row in enumerate(rows) if "result" in row and "comparison" in row]
    other = summarize(
        against,
        [{"result": r["comparison"]} if "comparison" in r else {} for r in rows],
        grid,
        pitch,
        budget,
    )

    def measure(key):
        errors = [p["error"] for i in views for p in rows[i][key]["checks"]]
        return _stats(errors) if errors else None

    return dict(
        views=len(views),
        indices=views,
        checks=sum(len(rows[i]["result"]["checks"]) for i in views),
        primary_error=measure("result"),
        other_error=measure("comparison"),
        other_usable=other["usable"],
        other_status=other["status"],
        **{
            k: other[k]
            for k in ("camera_status", "distortion_model", "K", "distortion", "warnings")
        },
    )


def summarize(camera, rows, grid, square_mm, budget_mm=None):
    """Summarize independent plane observations without fitting a new lens."""
    lens = Camera.read(camera)
    K, D, size = lens.K, lens.distortion, lens.size
    unit = "square" if square_mm is None else "mm"
    reports = [r["result"] for r in rows if "result" in r]
    warnings = []
    if reports:
        normals = np.array([np.array(r["plane_to_camera"])[:3, 2] for r in reports])
        tilt = np.degrees(np.arccos(np.clip(abs(normals[:, 2]), 0.0, 1.0)))
        span = np.degrees(np.arccos(np.clip(abs(normals @ normals.T), 0.0, 1.0))).max()
        if len(reports) == 1:
            warnings.append("Only one pose. A plane fit at one distance can hide focal errors.")
        elif span < 12:
            warnings.append("Little change in board orientation. Add views with different tilts.")
        if max(tilt) < 15:
            warnings.append(
                "All fitted poses are nearly front-facing. Focal length and distance can compensate for each other."
            )
        # Keep every pose in the record. Only similar fits flag ambiguity.
        if any(
            a["fit_rms_px"] <= 1.2 * r["fit_rms_px"] + 0.05
            for r in reports
            for a in r["alternatives"]
        ):
            warnings.append("Two poses fit a view similarly. Inspect their shifts in checks.json.")
    if len(reports) < len(rows):
        warnings.append("Only detected and usable views contribute to the errors.")
    errors = [c["error"] for row in rows if "result" in row for c in row["result"]["checks"]]
    count = sum("result" in row for row in rows)
    status = "measured" if errors else "insufficient"
    if errors and budget_mm is not None and max(errors) > budget_mm:
        status = "exceeded"
    return dict(
        schema="tiltcal.board.v1",
        warnings=warnings,
        status=status,
        camera_status=camera.get("status", "external") if isinstance(camera, dict) else "external",
        distortion_model=lens.model,
        image_size=size,
        K=K.tolist(),
        distortion=D.tolist(),
        unit=unit,
        square_mm=square_mm,
        grid=grid,
        budget_mm=budget_mm,
        usable=count,
        sampled=len(rows),
        checks=len(errors),
        error=_stats(errors) if errors else None,
        views=rows,
    )


def save_board(result, directory):
    """Create a JSON record and a standalone HTML view. Existing files are preserved."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    if any((folder / name).exists() for name in ("checks.json", "report.html")):
        raise ValueError("The output already has a board report")
    data = json.dumps(result, indent=2, allow_nan=False)
    page = (
        files("tiltcal")
        .joinpath("verify.html")
        .read_text(encoding="utf8")
        .replace("__DATA__", data.replace("<", "\\u003c"))
    )
    for name, contents in (("checks.json", data + "\n"), ("report.html", page)):
        with (folder / name).open("x", encoding="utf8") as stream:
            stream.write(contents)


def main(argv=None):
    p = argparse.ArgumentParser(prog="tiltcal verify", description=__doc__)
    p.add_argument(
        "camera",
        type=Path,
        help="TiltCal result.json, ROS CameraInfo YAML or COLMAP cameras.txt/.bin",
    )
    p.add_argument(
        "source", type=Path, help="independent video, image or folder of chessboard views"
    )
    p.add_argument(
        "--grid",
        nargs=2,
        type=int,
        metavar=("COLUMNS", "ROWS"),
        default=(9, 6),
        help="inner corners (default 9 6)",
    )
    p.add_argument(
        "--square-mm", type=float, help="measured square side, otherwise report in squares"
    )
    p.add_argument("--budget-mm", type=float, help="exit 2 for an observed exceedance")
    p.add_argument(
        "--against",
        type=Path,
        help="also check this lens on the same corners (primary budget only)",
    )
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--out", type=Path, default=Path("verification"))
    p.add_argument(
        "--preview", action="store_true", help="embed grayscale JPEGs in the local report and JSON"
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="also exit 2 on capture warnings or a reviewed input lens",
    )
    p.add_argument("--image-topic", help="image topic in a ROS bag")
    args = p.parse_args(argv)
    try:
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            raise ValueError("Choose an empty output directory")
        result = verify_board(
            args.camera,
            args.source,
            grid=args.grid,
            frames=args.frames,
            square_mm=args.square_mm,
            budget_mm=args.budget_mm,
            preview=args.preview,
            topic=args.image_topic,
            against=args.against,
        )
        save_board(result, args.out)
        print(
            f"{result['usable']}/{result['sampled']} views, {result['checks']} checks, {result['status']}"
        )
        if result["error"]:
            print(
                f"Median {result['error']['median']:.4f}, maximum {result['error']['maximum']:.4f} {result['unit']}"
            )
        if (paired := result.get("paired")) and paired["views"]:
            print(
                f"Paired p95 on {paired['checks']} corners, primary "
                f"{paired['primary_error']['p95']:.5g}, comparison "
                f"{paired['other_error']['p95']:.5g} {result['unit']}"
            )
        for warning in result["warnings"]:
            print("Review · " + warning)
        print(args.out / "report.html")
        if args.strict and (result["warnings"] or result["camera_status"] == "review"):
            return 2
        return 0 if result["status"] == "measured" else 2
    except (OSError, ValueError, KeyError, TypeError, cv.error, yaml.YAMLError) as exc:
        print(f"tiltcal verify: {exc}", file=sys.stderr)
        return 1


def points_main(argv=None):
    """Map image centers on a verified plane into its local XY coordinates."""
    from .lookup import board_points

    p = argparse.ArgumentParser(prog="tiltcal points", description=points_main.__doc__)
    p.add_argument("report", type=Path, help="checks.json from tiltcal verify or tiltcal target")
    p.add_argument("--view", type=int, required=True, help="one-based view number in report.html")
    p.add_argument(
        "--uv",
        type=float,
        nargs=2,
        metavar=("U", "V"),
        action="append",
        required=True,
        help="repeat for multiple pixels on the same plane",
    )
    p.add_argument(
        "--crop",
        type=int,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
        help="first crop the source image",
    )
    p.add_argument(
        "--resize",
        type=int,
        nargs=2,
        metavar=("W", "H"),
        help="resize the image or crop to this size",
    )
    p.add_argument(
        "--pad",
        type=int,
        nargs=4,
        metavar=("L", "T", "R", "B"),
        help="add left, top, right, bottom borders after resizing",
    )
    p.add_argument(
        "--letterbox",
        type=int,
        nargs=2,
        metavar=("W", "H"),
        help="OpenPI PIL resize with padding after optional crop",
    )
    p.add_argument(
        "--max-delta",
        type=float,
        help="require both lenses and at most this XY disagreement in the report unit",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="also exit 2 on warnings, a reviewed lens or an exceeded board budget",
    )
    args = p.parse_args(argv)
    try:
        if args.max_delta is not None and not (np.isfinite(args.max_delta) and args.max_delta >= 0):
            raise ValueError("Use a finite nonnegative disagreement limit")
        data = board_points(
            args.report,
            args.uv,
            view=args.view,
            crop=args.crop,
            resize=args.resize,
            pad=args.pad,
            letterbox=args.letterbox,
        )
        failed = False
        if args.max_delta is not None:
            failed = "comparison" not in data or max(data["comparison"]["delta"]) > args.max_delta
            data["within_delta_on_samples"] = not failed
            data["max_delta"] = args.max_delta
        print(json.dumps(data, allow_nan=False))
        if failed or (
            args.strict
            and (
                data["warnings"]
                or data["camera_status"] == "review"
                or data["board_status"] != "measured"
            )
        ):
            return 2
        return 0
    except (OSError, ValueError, TypeError, KeyError, AttributeError, cv.error) as exc:
        print(f"tiltcal points: {exc}", file=sys.stderr)
        return 1
