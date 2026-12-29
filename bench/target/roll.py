"""Check stereo initialization around a half turn and on rotated public images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from extra import DIGEST
from scipy.spatial.transform import Rotation

from tiltcal import Camera, calibrate_pair
from tiltcal.pair import (
    _board,
    _consensus,
    _evaluate,
    _fit,
    _orientations,
    _Pair,
    _pose,
)
from tiltcal.stream import _still
from tiltcal.target import _observe, _solve
from tiltcal.verify import _stats

GRID = (9, 6)
BOARD = _board(GRID)
ORDERS = list(_orientations(GRID))
ANGLES = (0, 90, 179, 179.9, 179.99, 180, 180.01, 180.1, 181, 270)
FIELDS = (
    "source roll_deg noise_seed method state kept turned checks median_px p95_px max_px "
    "baseline_sq true_baseline_sq translation_error_sq rotation_deg rotation_error_deg "
    "missing_ids left_status right_status right_model right_fx right_fy right_cx right_cy"
).split()


def transform(rotation, translation):
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = translation
    return T


def lens(focal):
    K = [[focal, 0, 319.5], [0, focal, 239.5], [0, 0, 1]]
    return Camera(K, np.zeros(5), (640, 480))


def synthetic(angle, seed):
    camera = lens(400)
    T = transform(cv.Rodrigues(np.array([0.0, 0.0, np.radians(angle)]))[0], [1.4, 0.1, 0.2])
    rng = np.random.default_rng(seed)
    pixels = [[], []]
    for i in range(15):
        r = np.array([0.3 * np.cos(0.8 * i), 0.55 * np.sin(i), -0.1 + 0.7 * np.cos(0.3 * i)])
        xyz = BOARD @ cv.Rodrigues(r)[0].T + [1.4 * np.sin(i), -0.5 * np.cos(i), 13 + i % 4]
        for obs, X in zip(pixels, (xyz, xyz @ T[:3, :3].T + T[:3, 3]), strict=True):
            uv = camera.project(X)
            uv += rng.normal(0, 0.2, size=uv.shape)
            if (uv < 0).any() or (uv > np.subtract(camera.size, 1)).any():
                raise ValueError("Synthetic board corner outside image")
            obs.append(uv.astype(np.float32))
    return [camera, camera], pixels, T


def photographs(folder):
    images = []
    for side, sha in DIGEST.items():
        paths = sorted((folder / side).iterdir())
        if (
            len(paths) != 13
            or hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest() != sha
        ):
            raise ValueError("Use the pinned 13 pairs of OpenCV JPEGs")
        images.append([_still(path) for path in paths])
    return images


def redetect(images, angle):
    cameras, pixels, status = [], [], []
    for side, stream in enumerate(images):
        k = -angle // 90 if side else 0
        views = [np.rot90(im, k).copy() for im in stream]
        size, rows, uv = _observe(views, 40, GRID, "rgb")
        result = _solve(size, rows, uv, GRID, None, cut=10)
        if result["status"] == "insufficient":
            raise ValueError(f"No lens on camera {side}, rotation {angle}")
        cameras.append(Camera.read(result))
        status.append(result["status"])
        pixels.append(
            [None if "reason" in row else p for row, p in zip(result["views"], uv, strict=True)]
        )
    fx, fy = cameras[1].K.diagonal()[:2]
    cx, cy = cameras[1].K[:2, 2]
    return (
        cameras,
        pixels,
        dict(
            left_status=status[0],
            right_status=status[1],
            right_model=result["selected_model"],
            right_fx=fx,
            right_fy=fy,
            right_cx=cx,
            right_cy=cy,
        ),
    )


def summary(T, truth, stats):
    out = {}
    if truth is not None:
        out["true_baseline_sq"] = np.linalg.norm(truth[:3, 3])
    if T is not None:
        out["baseline_sq"] = np.linalg.norm(T[:3, 3])
        out["rotation_deg"] = np.degrees(Rotation.from_matrix(T[:3, :3]).magnitude())
        if truth is not None:
            delta = Rotation.from_matrix(T[:3, :3] @ truth[:3, :3].T)
            out["rotation_error_deg"] = np.degrees(delta.magnitude())
            out["translation_error_sq"] = np.linalg.norm(T[:3, 3] - truth[:3, 3])
    if stats is not None:
        out.update(median_px=stats["median"], p95_px=stats["p95"], max_px=stats["maximum"])
    return out


def comparison(cameras, pixels, truth, **headers):
    # Preserve the split even if the detector misses a board.
    count = len(pixels[0])
    cut = 4 * count // 5
    missing = [
        i for i, pair in enumerate(zip(*pixels, strict=True)) if any(p is None for p in pair)
    ]
    pairs = [
        _Pair(i, a, b, _pose(cameras[0], BOARD, a), _pose(cameras[1], BOARD, b))
        for i, (a, b) in enumerate(zip(*pixels, strict=True))
        if i not in missing
    ]
    training = [p for p in pairs if p.i < cut]
    reserved = [p for p in pairs if p.i >= cut]
    kept, _, _, best = _consensus(cameras, BOARD, training, ORDERS)
    # Use exactly the same development correspondences for every initialization.
    rotations = {turn: R for turn, _, R in ORDERS}
    poses = np.stack([p.B @ rotations[turn] @ np.linalg.inv(p.A) for p, turn, _ in kept])
    average = transform(
        Rotation.from_matrix(poses[:, :3, :3]).mean().as_matrix(),
        np.median(poses[:, :3, 3], axis=0),
    )
    for method, guess in (
        ("opencv", None),
        ("first_pose", poses[0]),
        ("rotation_mean", average),
        ("tiltcal", best),
    ):
        row = dict(
            **headers,
            method=method,
            missing_ids=" ".join(map(str, missing)),
            kept=len(kept),
            turned=sum(turn != 0 for _, turn, _ in kept),
            checks=0,
            state="fit_failed",
        )
        try:
            T = _fit(cameras, BOARD, kept, guess)
        except (cv.error, ValueError, np.linalg.LinAlgError):
            yield row | summary(None, truth, None)
            continue
        _, errors = _evaluate(cameras, BOARD, ORDERS, reserved, T)
        row["checks"] = errors.size if errors is not None else 0
        complete = row["checks"] == 2 * len(BOARD) * (count - cut)
        row["state"] = (
            "complete" if complete else ("partial" if errors is not None else "no_checks")
        )
        yield row | summary(T, truth, _stats(errors) if errors is not None else None)


def motion_examples():
    """Render one valid sequence and two violations of the capture assumptions."""
    camera = lens(470)
    height, width = 490, 700
    y, x = np.indices((height, width))
    texture = (((x // 70 + y // 70) % 2) * 255).astype(np.uint8)
    src = np.float32([[0, 0], [width, 0], [width, height], [0, height]]) - 0.5
    corners = np.array([[-5, -3.5, 0], [5, -3.5, 0], [5, 3.5, 0], [-5, 3.5, 0]])
    b, z = 1.5, 15

    def render(T, offset):
        views = []
        for angle in range(-35, 36, 5):
            board = Rotation.from_euler("y", angle + offset, degrees=True).apply(corners)
            xyz = (board + [0, 0, z]) @ T[:3, :3].T + T[:3, 3]
            H = cv.getPerspectiveTransform(src, camera.project(xyz).astype(np.float32))
            img = cv.warpPerspective(texture, H, camera.size, borderValue=205)
            views.append(cv.GaussianBlur(img, (5, 5), 0.7))
        return views

    left = render(np.eye(4), 0)
    front = transform(np.eye(3), [-b, 0, 0])
    back = transform(np.diag([-1, 1, -1]), [b, 0, 2 * z])
    for name, truth, offset in (("sync", front, 0), ("late", front, 5), ("back", back, 0)):
        right = render(truth, offset)
        # Preserve all pair identities and the exact train/check split.
        shuffled = [3, 8, 6, 1, 4, 11, 9, 5, 10, 0, 7, 2, 12, 13, 14]
        for label, ids in ((name, range(15)), (name + "_reordered", shuffled)):
            run = calibrate_pair(
                [left[i] for i in ids],
                [right[i] for i in ids],
                cameras=(camera, camera),
                budget_px=1,
            )
            T = np.array(run["right_from_left"])
            yield dict(
                source=label,
                method="tiltcal",
                state=run["status"],
                kept=len(run["fit_indices"]),
                checks=run["checks"],
                **summary(T, truth, run["error_px"]),
            )


def runs(folder):
    images = photographs(folder)
    for angle in (0, 90, 180, 270):
        cameras, pixels, headers = redetect(images, angle)
        yield from comparison(cameras, pixels, None, source="photos", roll_deg=angle, **headers)
    for angle in ANGLES:
        for seed in range(25):
            yield from comparison(
                *synthetic(angle, seed), source="synthetic", roll_deg=angle, noise_seed=seed
            )
    yield from motion_examples()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "opencv", type=Path, help="Directory with the pinned OpenCV left and right folders"
    )
    args = parser.parse_args()
    cv.setNumThreads(1)
    writer = csv.DictWriter(sys.stdout, FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in runs(args.opencv):
        writer.writerow(
            {
                k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
                for k, v in row.items()
            }
        )
