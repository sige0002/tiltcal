"""Projected-corner observability probe. No image detector or external data."""

import csv
import sys
from itertools import product

import cv2 as cv
import numpy as np

from tiltcal.board import split
from tiltcal.target import _solve

GRID = (8, 6)
SIZE = (640, 480)
XY, _ = split(GRID)
XYZ = np.c_[XY - XY.mean(0), np.zeros(len(XY))]
K = np.array([[550.0, 0, 310], [0, 555.0, 228], [0, 0, 1.0]])
LENSES = dict(plain=np.zeros(5), barrel=np.array([-0.17, 0.02, 0.002, -0.003, 0.0]))
CASES = ("static", "parallel", "roll", "one-tilt", "three-tilts", "varied")


def points(case, D, seed):
    rng = np.random.default_rng(seed)
    views = []
    for i in range(20):
        k = i / 20 * 2 * np.pi
        t = np.array([2.2 * np.cos(k), 1.1 * np.sin(2 * k), 16.6 + 1.5 * np.sin(k)])
        r = np.zeros(3)
        if case == "static":
            t[:] = [1, -1, 14]
        if case == "one-tilt":
            r[:] = [0.4, 0.2, 0]
        if case == "roll":
            r[2] = k
        if (case == "three-tilts" and i < 3) or case == "varied":
            r[:] = [0.5 * np.cos(k), 0.4 * np.sin(k), 0.2 * np.sin(2 * k)]
        uv = cv.projectPoints(XYZ, r, t, K, D)[0][:, 0] + rng.normal(scale=0.12, size=XY.shape)
        assert (uv >= 0).all() and (uv < SIZE).all()
        views.append(uv.astype(np.float32))
    return views


def focal_error(estimate):
    return round(float(np.max(abs(estimate / K.diagonal()[:2] - 1)) * 100), 5)


def main():
    cv.setNumThreads(1)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "case",
            "lens",
            "seed",
            "opencv_rms_px",
            "opencv_f_error_pct",
            "simple_guard",
            "status",
            "model",
            "target_f_error_pct",
        ]
    )
    for profile, lens, seed in product(CASES, LENSES, range(827, 835)):
        views = points(profile, LENSES[lens], seed)
        try:
            obj = np.c_[XY, np.zeros(len(XY))].astype(np.float32)
            rms, matrix, _, rotations, _ = cv.calibrateCamera(
                [obj] * 16, views[:16], SIZE, None, None
            )
            normal = np.array([cv.Rodrigues(r)[0][:, 2] for r in rotations])
            tilt = np.degrees(np.arccos(np.clip(abs(normal[:, 2]), 0, 1)))
            span = np.degrees(np.arccos(np.clip(abs(normal @ normal.T), 0, 1))).max()
            f = matrix.diagonal()[:2]
            # A simple control using only fitted poses and the range checks.
            guard = (
                span >= 15
                and np.sum(tilt >= 10) >= 3
                and 0.15 * max(SIZE) < min(f) <= max(f) < 8 * max(SIZE)
                and 0 <= matrix[0, 2] < SIZE[0]
                and 0 <= matrix[1, 2] < SIZE[1]
            )
            baseline = [round(rms, 5), focal_error(f), "keep" if guard else "reject"]
        except (cv.error, ValueError):
            baseline = ["", "", "error"]
        result = _solve(SIZE, [dict(frame=str(i)) for i in range(20)], views, GRID, None)
        error = focal_error(np.diag(result["K"])[:2]) if "K" in result else ""
        out.writerow(
            [
                profile,
                lens,
                seed,
                *baseline,
                result["status"],
                result.get("selected_model", ""),
                error,
            ]
        )


if __name__ == "__main__":
    main()
