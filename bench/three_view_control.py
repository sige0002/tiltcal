"""Run Ding et al.'s PoseLib Case I estimator on all triples from 12 PNGs."""

import argparse
import csv
import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import poselib

# kocurvik/hf eval_f.py, Case I, "4pH + 4pH + 3vHfc1 + p3p".
OPTIONS = {
    "problem": 1,
    "use_homography": True,
    "use_baseline": False,
    "use_degensac": False,
    "use_onefocal": False,
    "max_epipolar_error": 3.0,
    "progressive_sampling": False,
    "min_iterations": 100,
    "max_iterations": 1000,
    "lo_iterations": 25,
    "f_oracle_threshold": 0.0,
}


def features(image, size):
    small = cv.resize(image, size, interpolation=cv.INTER_AREA)
    sift = cv.SIFT_create(nfeatures=2200, contrastThreshold=0.018, enable_precise_upscale=True)
    points, descriptors = sift.detectAndCompute(small, None)
    if len(points) < 2:
        return np.empty((0, 2)), None
    # Match RootSIFT descriptors on the working image.
    desc = np.sqrt(descriptors / np.maximum(1.0, descriptors.sum(axis=1, keepdims=True)))
    return np.asarray([p.pt for p in points]), desc


def ratios(a, b):
    matches = cv.BFMatcher().knnMatch(a, b, k=2)
    return {p.queryIdx: p.trainIdx for p, q in matches if p.distance < 0.8 * q.distance}


def mutual(a, b):
    if a is None or b is None:
        return {}
    forward = ratios(a, b)
    reverse = ratios(b, a)
    return {i: j for i, j in forward.items() if reverse.get(j) == i}


def solve(keypoints, pairs, triple, principal, scale):
    i, j, k = triple
    left, right, across = pairs[i, j], pairs[i, k], pairs[j, k]
    tracks = [(a, b, right[a]) for a, b in left.items() if a in right and across.get(b) == right[a]]
    if len(tracks) < 10:
        return len(tracks), 0, "", "too_few_tracks"
    x1, x2, x3 = [keypoints[t][ids] for t, ids in zip(triple, np.asarray(tracks).T, strict=True)]
    result, info = poselib.estimate_three_view_shared_focal_relative_pose(
        x1, x2, x3, principal, OPTIONS
    )
    count = info["num_inliers"]
    f = result.camera1.focal() / scale
    if count < 4 or not np.isfinite(f) or f <= 0:
        return len(tracks), count, "", "no_model"
    return len(tracks), count, f, "ok"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="Directory of 12 preselected, consistently oriented PNGs",
    )
    parser.add_argument("--label", default=None)
    parser.add_argument("--long-edge", type=int, default=1120)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.long_edge < 32:
        parser.error("Long edge must be at least 32 pixels")
    cv.setNumThreads(args.threads)
    cv.setRNGSeed(2026)
    paths = sorted(args.source.glob("*.png"))
    if len(paths) != 12:
        raise ValueError("Pass exactly the 12 preselected PNGs")
    label = args.label or args.source.name
    if not hasattr(poselib, "estimate_three_view_shared_focal_relative_pose"):
        raise RuntimeError("Install the Poselib-hf fork specified in the benchmark guide")
    images = [cv.imread(str(p), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION) for p in paths]
    if any(im is None for im in images) or len({im.shape for im in images}) != 1:
        raise ValueError("All PNGs must be readable and share the same size")
    h, w = images[0].shape
    scale = min(1.0, args.long_edge / max(w, h))
    size = round(w * scale), round(h * scale)
    principal = np.asarray(size) / 2
    start = perf_counter()
    points, desc = zip(*(features(im, size) for im in images), strict=True)
    pairs = {(i, j): mutual(desc[i], desc[j]) for i, j in combinations(range(12), 2)}
    rows = []
    for triple in combinations(range(12), 3):
        n, m, f, state = solve(points, pairs, triple, principal, scale)
        rows.append([label, *(paths[t].name for t in triple), n, m, state, f])
    elapsed = perf_counter() - start
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "dataset",
            "first",
            "second",
            "third",
            "tracks",
            "inliers",
            "state",
            "f_px",
            "width",
            "height",
            "seconds_12",
        ]
    )
    for row in rows:
        writer.writerow([*row, w, h, round(elapsed, 5)])


if __name__ == "__main__":
    main()
