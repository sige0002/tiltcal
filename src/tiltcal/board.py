"""Measure errors on an additional recording of a chessboard."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from importlib.resources import files
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

from .camera import Camera
from .frames import _EXT, _read
from .stream import _stills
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
        gray = cv.imread(str(path), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
        if gray is None:
            raise ValueError("Cannot decode image")
        yield path.name, gray
    else:
        yield from _read(path, n)


def verify_board(camera, source, *, grid=(9, 6), frames=16, square_mm=None, budget_mm=None):
    """Use a different recording from the lens fit. Never refit intrinsics here."""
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
    if isinstance(camera, (str, Path)):
        camera = yaml.safe_load(Path(camera).read_text(encoding="utf8"))
    lens = Camera.read(camera)
    K, D, size = lens.K, lens.distortion, lens.size
    if size is None:
        raise ValueError("Use a TiltCal result or ROS CameraInfo with resolution")
    rows = []
    for name, im in _sources(Path(source), frames):
        if im.shape[::-1] != size:
            raise ValueError("Check images must match the calibration resolution")
        row = dict(frame=name, sha256_gray=hashlib.sha256(im.tobytes()).hexdigest())
        rows.append(row)
        try:
            uv = corners(im, grid)
            if uv is None:
                row["reason"] = "Grid not detected"
                continue
            row["result"] = verify_plane(
                lens, uv[fit], xy[fit], uv[~fit], xy[~fit], unit=unit, budget=budget_mm
            )
            row["result"]["image_size"] = size
        except (ValueError, cv.error, np.linalg.LinAlgError) as exc:
            row["reason"] = str(exc)
    errors = [c["error"] for row in rows if "result" in row for c in row["result"]["checks"]]
    count = sum("result" in row for row in rows)
    status = "measured" if errors else "insufficient"
    if errors and budget_mm is not None and max(errors) > budget_mm:
        status = "exceeded"
    return dict(
        schema="tiltcal.board.v1",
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


def main(argv=None):
    p = argparse.ArgumentParser(prog="tiltcal verify", description=__doc__)
    p.add_argument("camera", type=Path, help="cam-01/result.json or a ROS CameraInfo YAML")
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
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--out", type=Path, default=Path("verification"))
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
        )
        data = json.dumps(result, indent=2, allow_nan=False)
        page = (
            files("tiltcal")
            .joinpath("verify.html")
            .read_text(encoding="utf8")
            .replace("__DATA__", data.replace("<", "\\u003c"))
        )
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "checks.json").write_text(data + "\n", encoding="utf8")
        (args.out / "report.html").write_text(page, encoding="utf8")
        print(
            f"{result['usable']}/{result['sampled']} views, {result['checks']} checks, {result['status']}"
        )
        if result["error"]:
            print(
                f"Median {result['error']['median']:.4f}, maximum {result['error']['maximum']:.4f} {result['unit']}"
            )
        print(args.out / "report.html")
        return 0 if result["status"] == "measured" else 2
    except (OSError, ValueError, KeyError, TypeError, cv.error, yaml.YAMLError) as exc:
        print(f"tiltcal verify: {exc}", file=sys.stderr)
        return 1
