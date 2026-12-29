"""Estimate one fixed camera-to-camera transform and check it on reserved views."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

from .api import _arrays
from .board import _prior_images, corners, split
from .camera import Camera
from .frames import _EXT, _indices
from .stream import _still
from .target import _distinct, _solve
from .verify import _poses, _stats

_FAILURES = (ValueError, cv.error, np.linalg.LinAlgError)


def _table(folder):
    table = {}
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in _EXT:
            if p.stem in table:
                raise ValueError("Duplicate image stem in one camera folder")
            table[p.stem] = p
    return table


def _numbers(table):
    keys = [re.search(r"(\d+)$", stem) for stem in table]
    if not all(keys):
        raise ValueError("Pair by matching image stems or unique trailing frame numbers")
    numbered = {int(k[1]): p for k, p in zip(keys, table.values(), strict=True)}
    if len(numbered) != len(table):
        raise ValueError("Use unique trailing frame numbers in each folder")
    return numbered


def _sources(left, right, frames, color):
    if isinstance(left, (str, Path)) or isinstance(right, (str, Path)):
        if not all(isinstance(s, (str, Path)) and Path(s).is_dir() for s in (left, right)):
            raise ValueError("Supply two folders of corresponding stills or two frame sequences")
        a, b = _table(Path(left)), _table(Path(right))
        try:
            a_numbers, b_numbers = _numbers(a), _numbers(b)
        except ValueError:
            if a.keys() != b.keys():
                raise
        else:
            a, b = a_numbers, b_numbers
        if a.keys() != b.keys():
            raise ValueError("Unmatched frames. Keep the same IDs for both cameras")
        keys = sorted(a)
        for j in _indices(len(keys), frames):
            yield tuple((p.name, _still(p)) for p in (a[keys[j]], b[keys[j]]))
    else:
        if not all(isinstance(s, (list, tuple, np.ndarray)) for s in (left, right)):
            raise ValueError("Supply two aligned frame sequences with known lengths")
        if len(left) != len(right):
            raise ValueError("The two camera sequences must have equal length")
        yield from zip(_arrays(left, frames, color), _arrays(right, frames, color), strict=True)


def _apply(T, X):
    return X @ T[:3, :3].T + T[:3, 3]


def _board(grid):
    xy, _ = split(grid)
    xy -= xy.mean(axis=0)
    return np.c_[xy, np.zeros(len(xy))]


def _orientations(grid):
    indices = np.arange(np.prod(grid)).reshape(grid[::-1])
    for turn in range(0, 4, 1 if grid[0] == grid[1] else 2):
        rot = np.eye(4)
        rot[:3, :3] = cv.Rodrigues(np.array([0.0, 0.0, turn * np.pi / 2]))[0]
        yield turn, np.rot90(indices, turn).ravel(), rot


def _pose(camera, X, pixels):
    return np.vstack([_poses(pixels, X[:, :2], camera)[0][1], [0.0, 0.0, 0.0, 1.0]])


@dataclass
class _Pair:
    i: int
    a: np.ndarray
    b: np.ndarray
    A: np.ndarray
    B: np.ndarray


def _transfer(cameras, board, pair, T, orient):
    # Each direction predicts pixels using only the source-camera pose.
    left, right = cameras
    xyz = _apply(T @ pair.A, board)
    back = _apply(np.linalg.inv(T) @ pair.B, board)
    if np.any(xyz[:, 2] <= 0) or np.any(back[:, 2] <= 0):
        raise ValueError("Projected board is behind one camera")
    target = right.project(xyz)
    source = left.project(back)
    choices = []
    for turn, order, _ in orient:
        d1 = np.linalg.norm(target - pair.b[order], axis=1)
        d2 = np.linalg.norm(source[order] - pair.a, axis=1)
        err = np.stack([d1, d2])
        choices.append((float(np.median(err)), turn, order, err, target))
    return min(choices, key=lambda t: t[0])


def _consensus(cameras, board, pairs, orient):
    # A view pair has two possible transforms on a rectangular board.
    # Score each hypothesis by the median of per-pair symmetric errors.
    best = None
    for pair in pairs:
        for _, _, rot in orient:
            T = pair.B @ rot @ np.linalg.inv(pair.A)
            scores = []
            for p in pairs:
                try:
                    scores.append(_transfer(cameras, board, p, T, orient))
                except _FAILURES:
                    scores.append(None)
            errors = np.array([s[0] if s else np.inf for s in scores])
            cost = float(np.median(errors))
            if np.isfinite(cost) and (best is None or cost < best[0]):
                best = (cost, errors, scores, T)
    if best is None:
        raise ValueError("No consistent forward-facing camera pair")
    median, errors, scores, seed = best
    gate = median + max(1.25, 4.5 * float(np.median(abs(errors - median))))
    kept = [(p, s[1], s[2]) for p, s in zip(pairs, scores, strict=True) if s and s[0] <= gate]
    if len(kept) < 5 or len(kept) * 2 <= len(pairs):
        raise ValueError("Need at least five consistent development pairs and a strict majority")
    return kept, gate, errors, seed


def _shift_test(cameras, board, kept, orient, nominal, pitch):
    """Can an adjacent pairing also explain the development observations?"""
    # Probe nearby matches without ever changing the user's correspondence.
    # Test every retained adjacent pair. Seed from up to seven of them and
    # measure support on the others, including any failed forward transfers.
    poses = {p.i: p for p, _, _ in kept}
    probes = []
    for shift in (-1, 1):
        pairs = []
        for i, source in poses.items():
            target = poses.get(i + shift)
            if target is not None:
                pairs.append(_Pair(i, source.a, target.b, source.A, target.B))
        if len(pairs) < 5:
            continue
        best = None
        for j in _indices(len(pairs), min(7, len(pairs))):
            for _, _, rot in orient:
                guess = pairs[j].B @ rot @ np.linalg.inv(pairs[j].A)
                errors = []
                for k, p in enumerate(pairs):
                    if k == j:
                        continue
                    try:
                        errors.append(_transfer(cameras, board, p, guess, orient)[0])
                    except _FAILURES:
                        errors.append(np.inf)
                score = sorted(errors)[int(np.ceil(0.8 * len(errors))) - 1]
                if np.isfinite(score) and (best is None or score < best[0]):
                    best = score, guess
        record = dict(offset=shift, pairs=len(pairs), plausible=False)
        if best is not None:
            score, guess = best
            record.update(
                p80_px=score,
                plausible=bool(score <= 1.25),
                baseline=float(np.linalg.norm(guess[:3, 3]) * pitch),
                translation_delta=float(np.linalg.norm(guess[:3, 3] - nominal[:3, 3]) * pitch),
                rotation_delta_deg=float(
                    np.degrees(np.linalg.norm(cv.Rodrigues(guess[:3, :3] @ nominal[:3, :3].T)[0]))
                ),
            )
        probes.append(record)
    return probes


def _fit(cameras, board, kept, seed=None):
    # The two sensors may use different resolutions. Intrinsics stay fixed.
    args = []
    uv = []
    for camera, pixels in zip(
        cameras, ([p.a for p, _, _ in kept], [p.b[order] for p, _, order in kept]), strict=True
    ):
        D = camera.distortion
        if camera.model in ("fov", "equidistant"):
            axes = camera.focal
            K = camera.K.copy()
            K[0, 0], K[1, 1] = axes
            # Use virtual pinhole observations only to estimate the transform.
            # Report errors in the actual sensor coordinates.
            pixels = [camera.rays(p)[:, :2] for p in pixels]
            if any(np.max(np.linalg.norm(p, axis=1)) > 5 for p in pixels):
                raise ValueError(
                    "Keep the stereo target within about 78 degrees of both optical axes"
                )
            pixels = [p * axes + K[:2, 2] for p in pixels]
            D = np.zeros(5)
        else:
            K = camera.K.copy()
        uv.append([np.ascontiguousarray(p, np.float32) for p in pixels])
        args.extend([K, D.copy()])
    # OpenCV ignores extended lens terms unless their model flags are set,
    # even when the provided coefficients should be held fixed.
    flags = cv.CALIB_FIX_INTRINSIC
    count = max(args[1].size, args[3].size)
    for minimum, model in (
        (8, cv.CALIB_RATIONAL_MODEL),
        (12, cv.CALIB_THIN_PRISM_MODEL),
        (14, cv.CALIB_TILTED_MODEL),
    ):
        if count >= minimum:
            flags |= model
    # The component-wise rotation-vector median in the default initialization
    # can straddle the +/- pi discontinuity on a rolled camera. Try the best
    # single relative pose as well. Only development residuals enter selection.
    inputs = ([board.astype(np.float32)] * len(kept), *uv, *args, cameras[0].size)
    best = None
    for guess in (None, seed) if seed is not None else (None,):
        try:
            if guess is None:
                result = cv.stereoCalibrate(*inputs, flags=flags)
            else:
                result = cv.stereoCalibrateExtended(
                    *inputs,
                    guess[:3, :3].copy(),
                    guess[:3, 3:4].copy(),
                    flags=flags | cv.CALIB_USE_EXTRINSIC_GUESS,
                )
        except cv.error:
            continue
        rms, r, translation = result[0], result[5], result[6]
        if (
            np.isfinite(rms)
            and np.isfinite(r).all()
            and np.isfinite(translation).all()
            and (best is None or rms < best[0] - 1e-6)
        ):
            best = rms, r, translation
    if best is None:
        raise ValueError("Could not fit a finite stereo transform")
    _, R, t = best
    T = np.vstack([np.c_[R, t], [0.0, 0.0, 0.0, 1.0]])
    if not np.isfinite(T).all() or np.linalg.norm(t) < 1e-5:
        raise ValueError("No measurable baseline. Check for duplicate cameras")
    return T


def _evaluate(cameras, board, orient, poses, T):
    errors = []
    records = []
    for p in poses:
        try:
            _, turn, order, err, prediction = _transfer(cameras, board, p, T, orient)
            errors.append(err)
            records.append(
                dict(
                    index=p.i,
                    right_turns=turn,
                    observed=p.b[order].tolist(),
                    projected=prediction.tolist(),
                    left_to_right_px=_stats(err[0]),
                    right_to_left_px=_stats(err[1]),
                )
            )
        except _FAILURES as exc:
            records.append(dict(index=p.i, reason=str(exc)))
    return records, np.concatenate(errors, axis=1) if errors else None


def _views(rows, detections, size, grid, cut, supplied):
    if supplied is None:
        result = _solve(size, rows, detections, grid, None, cut=cut)
        if result["status"] == "insufficient":
            raise ValueError("Cannot estimate intrinsics. " + " ".join(result["warnings"]))
        obj = Camera.read(result)
        status = result["status"]
        reason = result["warnings"]
        usable = {r["index"] for r in result["views"] if "reason" not in r}
    else:
        obj = Camera.read(supplied)
        if obj.size != size:
            raise ValueError("Camera resolution differs from paired images")
        status = supplied.get("status", "external") if isinstance(supplied, dict) else "external"
        reason = []
        usable = set(_distinct(size, grid, rows, detections))
    summary = dict(
        status=status,
        warnings=reason,
        image_size=size,
        K=obj.K.tolist(),
        distortion_model=obj.model,
        distortion=obj.distortion.tolist(),
    )
    return obj, summary, usable


def calibrate_pair(
    left,
    right,
    *,
    grid=(9, 6),
    frames=40,
    square_mm=None,
    budget_px=None,
    cameras=None,
    color_order="rgb",
):
    """Fit a fixed right-from-left transform from paired folders or aligned arrays.

    The same flat board must be visible from the same side in every pair.
    The final fifth of pairs is reserved. Leave cameras unset to fit both
    lenses on the earlier images. Without square_mm, translations are in
    board-square units. Pair identity is not evidence of time alignment.
    """
    if type(frames) is not int or not 7 <= frames <= 80:
        raise ValueError("Select 7–80 paired images")
    if color_order not in ("rgb", "bgr"):
        raise ValueError("Expected rgb or bgr")
    grid = tuple(grid)
    if len(grid) != 2 or any(type(t) is not int for t in grid):
        raise ValueError("Use two grid dimensions")
    board = _board(grid)
    orient = list(_orientations(grid))
    for amount in (square_mm, budget_px):
        if amount is not None and (
            isinstance(amount, bool) or not np.isfinite(amount) or amount <= 0
        ):
            raise ValueError("Supply positive, finite square pitch and pixel tolerance")
    if cameras is not None and (len(cameras) != 2 or any(c is None for c in cameras)):
        raise ValueError("Supply both cameras or let both intrinsics be fitted")
    prior = [Camera._source(c) for c in cameras] if cameras is not None else [None, None]
    if cameras is not None and any(c is None for c in prior):
        raise ValueError("An empty calibration cannot be used as a fixed lens")
    history = [_prior_images(c) for c in prior]
    rows = [[], []]
    points = [[], []]
    sizes = [None, None]
    for pair in _sources(left, right, frames, color_order):
        for side, (name, im) in enumerate(pair):
            size = im.shape[::-1]
            if sizes[side] is not None and sizes[side] != size:
                raise ValueError("Resolution changed in one folder")
            sizes[side] = size
            digest = hashlib.sha256(im.tobytes()).hexdigest()
            rows[side].append(dict(frame=name, sha256_gray=digest))
            points[side].append(corners(im, grid))
    total = len(rows[0])
    cut = total * 4 // 5
    if cut < 5:
        raise ValueError("Supply at least seven paired views, or twelve to fit intrinsics")
    lenses = []
    optics = []
    shared = set(range(total))
    warnings = []
    for side in (0, 1):
        camera, data, valid = _views(rows[side], points[side], sizes[side], grid, cut, prior[side])
        if data["status"] == "review":
            warnings.append(f"Camera {side + 1} needs an intrinsics review.")
        data["frame_sha256_gray"] = sorted(
            set(history[side]) | {r["sha256_gray"] for r in rows[side]}
        )
        shared &= valid
        lenses.append(camera)
        optics.append(data)

    # A copy in the reserved set cannot change which development pairs we fit.
    def overlap(stop):
        return {v["sha256_gray"] for v in rows[0][:stop]} & {
            v["sha256_gray"] for v in rows[1][:stop]
        }

    shared_fit, shared_all = overlap(cut), overlap(total)
    prior_pixels = set(history[0]) | set(history[1])
    train = []
    check = []
    records = []
    for i in range(total):
        a, b = rows[0][i], rows[1][i]
        record = dict(
            index=i, left=a["frame"], right=b["frame"], role="fit" if i < cut else "check"
        )
        records.append(record)
        shared_images = shared_fit if i < cut else shared_all
        if a["sha256_gray"] in shared_images or b["sha256_gray"] in shared_images:
            record["reason"] = "Identical pixels appeared in both camera streams"
        elif i not in shared:
            record["reason"] = "Missing or repeated board in one or both views"
        elif i >= cut and (a["sha256_gray"] in prior_pixels or b["sha256_gray"] in prior_pixels):
            record["reason"] = "Check image in supplied calibration history"
        else:
            u, v = points[0][i], points[1][i]
            try:
                poses = (_pose(lenses[0], board, u), _pose(lenses[1], board, v))
                (train if i < cut else check).append(_Pair(i, u, v, *poses))
            except _FAILURES as exc:
                record["reason"] = str(exc)
    if len(train) < 5:
        raise ValueError(
            "Need at least five distinct matched board placements before the final fifth"
        )
    kept, gate, loss, seed = _consensus(lenses, board, train, orient)
    ids = {p.i: t for p, t, _ in kept}
    for pair, error in zip(train, loss, strict=True):
        row = records[pair.i]
        row["seed_error_px"] = float(error) if np.isfinite(error) else None
        if pair.i in ids:
            row["right_turns"] = ids[pair.i]
        else:
            row["reason"] = "Inconsistent pair geometry"
    T = _fit(lenses, board, kept, seed)
    probes = _shift_test(lenses, board, kept, orient, T, square_mm or 1.0)
    if any(p["plausible"] for p in probes):
        warnings.append(
            "Shifting right images by one sample also fits. Verify timing and use less repetitive poses."
        )
    checked, errors = _evaluate(lenses, board, orient, check, T)
    for row in checked:
        records[row["index"]].update(row)
    if len(kept) < cut:
        warnings.append("Some development pairs were excluded. Check pairing and coverage.")
    if errors is None or errors.shape[1] < len(board) * 2:
        warnings.append("Need at least two usable reserved pairs for validation.")
    if any("reason" in r for r in records[cut:]):
        warnings.append("Some reserved pairs could not be checked.")
    normals = np.array([p.A[:3, 2] for p, _, _ in kept])
    if np.min(abs(normals @ normals.T)) > np.cos(np.radians(12)):
        warnings.append("Limited board tilt variation. Include new orientations.")
    stats = _stats(errors) if errors is not None else None
    if stats and budget_px is not None and stats["maximum"] > budget_px:
        warnings.append("A transferred point exceeds the pixel budget.")
    # A single bad reserved pair can be invisible at the pooled 95th percentile.
    for row in checked:
        for key, size in (("left_to_right_px", sizes[1]), ("right_to_left_px", sizes[0])):
            if key in row and row[key]["p95"] > 0.01 * np.hypot(*size):
                warnings.append(
                    f"Large transfer errors on pair {row['index']}. Check timing, lenses and camera rigidity."
                )
                break
    T[:3, 3] *= square_mm or 1.0
    return dict(
        schema="tiltcal.pair.v1",
        status="review" if warnings else "candidate",
        warnings=warnings,
        right_from_left=T.tolist(),
        translation_unit="mm" if square_mm else "square",
        baseline=float(np.linalg.norm(T[:3, 3])),
        grid=grid,
        square_mm=square_mm,
        budget_px=budget_px,
        fit_limit_px=gate,
        shift_tests=probes,
        fit_indices=sorted(ids),
        reserved=total - cut,
        checks=errors.size if errors is not None else 0,
        error_px=stats,
        cameras=optics,
        views=records,
    )


def save_pair(result, directory):
    """Write camera intrinsics, transform, transfer observations and a standalone report."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError("Choose an empty --out folder")
    raw = json.dumps(result, allow_nan=False, indent=2)
    page = files("tiltcal").joinpath("pair.html").read_text(encoding="utf8")
    outputs = {
        "pair.json": raw + "\n",
        "report.html": page.replace("__DATA__", raw.replace("<", "\\u003c")),
    }
    for name, camera in zip(("left.json", "right.json"), result["cameras"], strict=True):
        outputs[name] = json.dumps(camera, allow_nan=False, indent=2) + "\n"
    for name, value in outputs.items():
        with (folder / name).open("x", encoding="utf8") as f:
            f.write(value)


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="tiltcal pair",
        description=__doc__,
        epilog="Hold both cameras fixed relative to each other. Match the board pose across each pair. Reserve the last fifth for checks.",
    )
    p.add_argument("left", type=Path, help="folder of left images")
    p.add_argument("right", type=Path, help="folder with matching stems or trailing frame IDs")
    p.add_argument(
        "--cameras",
        type=Path,
        nargs=2,
        metavar=("LEFT", "RIGHT"),
        help="optional fixed intrinsics. By default fit both lenses on the first four fifths",
    )
    p.add_argument("--frames", type=int, default=40, help="sample up to 80 pairs")
    p.add_argument(
        "--grid",
        nargs=2,
        type=int,
        default=(9, 6),
        metavar=("COLUMNS", "ROWS"),
        help="inner corners, default 9 6",
    )
    p.add_argument("--square-mm", type=float, help="measured square pitch for a metric baseline")
    p.add_argument(
        "--budget-px", type=float, help="exit 2 when any reserved point exceeds this limit"
    )
    p.add_argument("--strict", action="store_true", help="also exit 2 on warnings")
    p.add_argument("--out", type=Path, default=Path("pair"))
    args = p.parse_args(argv)
    try:
        result = calibrate_pair(
            args.left,
            args.right,
            cameras=args.cameras,
            frames=args.frames,
            grid=args.grid,
            square_mm=args.square_mm,
            budget_px=args.budget_px,
        )
        save_pair(result, args.out)
        print(
            f"Right from left, baseline {result['baseline']:.5g} {result['translation_unit']}. {result['status']}"
        )
        errors = result["error_px"]
        if errors:
            print(
                f"{result['checks']} transfers, median {errors['median']:.4g} px, p95 {errors['p95']:.4g} px, maximum {errors['maximum']:.4g} px"
            )
        for warning in result["warnings"]:
            print("Review · " + warning)
        print(args.out / "report.html")
        exceeded = args.budget_px is not None and errors and errors["maximum"] > args.budget_px
        return 2 if (not errors or exceeded or (args.strict and result["warnings"])) else 0
    except (
        ValueError,
        OSError,
        TypeError,
        cv.error,
        KeyError,
        np.linalg.LinAlgError,
        yaml.YAMLError,
    ) as exc:
        print(f"tiltcal pair: {exc}", file=sys.stderr)
        return 1
