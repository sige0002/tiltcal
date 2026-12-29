"""Compare stereo transfer on the pinned public images and controlled mismatches."""

import csv
import hashlib
import itertools
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from extra import DIGEST

from tiltcal import Camera
from tiltcal.pair import (
    _board,
    _consensus,
    _evaluate,
    _fit,
    _orientations,
    _Pair,
    _pose,
)
from tiltcal.target import _observe, _solve
from tiltcal.verify import _stats


def source(root, grid):
    cameras = []
    detections = []
    for side, sha in DIGEST.items():
        files = sorted((root / side).iterdir())
        if hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest() != sha:
            raise ValueError("Different input")
        size, rows, pts = _observe(root / side, 40, grid, "rgb")
        cameras.append(Camera.read(_solve(size, rows, pts, grid, None)))
        detections.append(pts)
    return cameras, detections


def cases(n):
    yield "clean", "", list(range(n)), None
    for i in range(n):
        yield "reverse", str(i), list(range(n)), i
    for i, j in itertools.combinations(range(n), 2):
        ids = list(range(n))
        ids[i], ids[j] = j, i
        yield "swap", f"{i}-{j}", ids, None


def stereo(cameras, board, pairs):
    a, b = cameras
    result = cv.stereoCalibrateExtended(
        [board.astype(np.float32)] * len(pairs),
        [p.a.copy() for p in pairs],
        [p.b.copy() for p in pairs],
        a.K.copy(),
        a.distortion.copy(),
        b.K.copy(),
        b.distortion.copy(),
        a.size,
        None,
        None,
        flags=cv.CALIB_FIX_INTRINSIC,
    )
    R, t = result[5:7]
    if not np.isfinite(R).all() or not np.isfinite(t).all():
        raise ValueError("No transform")
    return np.vstack([np.c_[R, t], [0.0, 0.0, 0.0, 1.0]]), np.linalg.norm(result[-1], axis=1)


def main(root):
    cv.setNumThreads(1)
    grid = (9, 6)
    cameras, (a, b) = source(root, grid)
    board = _board(grid)
    orient = list(_orientations(grid))

    def pose(i, j, rev=False):
        other = b[j][::-1].copy() if rev else b[j]
        return _Pair(
            i, a[i], other, _pose(cameras[0], board, a[i]), _pose(cameras[1], board, other)
        )

    hold = [pose(i, i) for i in range(10, 13)]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "case",
            "indices",
            "method",
            "state",
            "fit_ids",
            "turned_ids",
            "points",
            "median_px",
            "p95_px",
            "max_px",
        ]
    )
    for label, ix, order, reverse in cases(10):
        pairs = [pose(i, j, i == reverse) for i, j in enumerate(order)]
        for key in ("all", "drop_one", "drop_two", "iterative", "median_pose", "consensus"):
            keep = list(pairs)
            turns = []
            try:
                if key == "consensus":
                    chosen, _, _, seed = _consensus(cameras, board, pairs, orient)
                    keep = [p for p, _, _ in chosen]
                    turns = [p.i for p, t, _ in chosen if t]
                    T = _fit(cameras, board, chosen, seed)
                elif key == "median_pose":
                    # Simple control for parallel cameras on a rectangular grid.
                    keep = []
                    for p in pairs:
                        if np.dot(p.b[-1] - p.b[0], p.a[-1] - p.a[0]) < 0:
                            turns.append(p.i)
                            q = p.b[::-1].copy()
                            p = _Pair(p.i, p.a, q, p.A, _pose(cameras[1], board, q))
                        keep.append(p)
                    t = np.array([(p.B @ np.linalg.inv(p.A))[:3, 3] for p in keep])
                    dist = np.linalg.norm(t - np.median(t, axis=0), axis=1)
                    center = np.median(dist)
                    gate = center + 4.5 * np.median(abs(dist - center))
                    keep = [p for p, d in zip(keep, dist, strict=True) if d <= gate]
                    T, _ = stereo(cameras, board, keep)
                else:
                    T, loss = stereo(cameras, board, pairs)
                    limit = {"all": 0, "drop_one": 1, "drop_two": 2, "iterative": 5}[key]
                    for _ in range(limit):
                        if key == "iterative":
                            median = float(np.median(loss))
                            gate = median + max(1.25, 4.5 * float(np.median(abs(loss - median))))
                            if max(loss) <= gate:
                                break
                        keep.pop(int(loss.argmax()))
                        T, loss = stereo(cameras, board, keep)
                _, errors = _evaluate(cameras, board, orient, hold, T)
                if errors is None or errors.size != 324:
                    raise ValueError("Missing checks")
                values = [
                    "measured",
                    " ".join(str(p.i) for p in keep),
                    " ".join(map(str, turns)),
                    errors.size,
                    *(round(v, 6) for v in _stats(errors).values()),
                ]
            except (cv.error, ValueError, np.linalg.LinAlgError):
                values = ["failed", "", "", 0, "", "", ""]
            writer.writerow([label, ix, key, *values])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
