"""Evaluate on 12 book views per ID and two desk sweeps."""

import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from tiltcal import Insufficient, calibrate, fit, observations


def grid_error(ref, params):
    # 21 x 17 rays spanning the central 80% of the nominal pinhole view.
    w, h = ref["width"], ref["height"]
    K = np.array(ref["K"])
    xy = np.stack(np.meshgrid(np.linspace(0.1, 0.9, 21), np.linspace(0.1, 0.9, 17)), -1).reshape(
        -1, 2
    )
    rays = ((xy * [w - 1, h - 1]) - K[:2, 2]) / np.diag(K)[:2]
    xyz = np.c_[rays, np.ones(len(rays))]

    def project(k, d):
        return cv.projectPoints(xyz, np.zeros(3), np.zeros(3), k, np.array(d))[0][:, 0]

    u = project(K, ref["distortion_coeffs"])
    fx, fy, cx, cy, k1, k2 = params
    v = project(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), [k1, k2, 0.0, 0.0])
    return float(np.sqrt(np.mean(np.sum((u - v) ** 2, axis=1))))


def evaluate(name, split, folder, ref, reports):
    f = ref["focal"]
    row = dict(
        camera=name,
        split=split,
        ref_px=f,
        prior_px=0.8 * max(ref["width"], ref["height"]),
        initial_px=None,
        pinhole_px=None,
        tiltcal_px=None,
        error_pct=None,
        grid_rms_px=None,
        median_px=None,
        views=0,
        flags="",
    )
    try:
        d = calibrate(folder, frames=12)
    except Insufficient as e:
        row["flags"] = str(e)
        return row
    assert (d["width"], d["height"]) == (ref["width"], ref["height"])
    if reports:
        reports.mkdir(exist_ok=True, parents=True)
        (reports / f"{name}.json").write_text(json.dumps(d, allow_nan=False))
    size, _, _, _, pairs = observations(folder, frames=12)
    f0 = fit(pairs, size, pinhole=True, stability=False)["params"][0]
    estimate = d["params"][0]
    row.update(
        initial_px=d["initial"][0],
        pinhole_px=f0,
        tiltcal_px=estimate,
        error_pct=100 * abs(estimate / f - 1),
        grid_rms_px=grid_error(ref, d["params"]),
        median_px=d["median_px"],
        views=1 + len(d["views"]),
        flags=" | ".join(d["flags"]),
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reports", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results.csv"))
    args = parser.parse_args()
    cv.setNumThreads(2)
    root = args.root
    items = []
    refs = json.loads((root / "HomoTT/calib_data.json").read_text())
    for name, ref in sorted(refs.items()):
        split = "dev" if name in ("DellWide", "SamsungGlossyFront") else "test"
        items.append((name, split, root / "HomoTT12" / name, ref))
    for name in ("far", "near_withloop"):
        ref = dict(
            width=640,
            height=480,
            focal=537.3,
            K=[[535.4, 0.0, 320.1], [0.0, 539.2, 247.6], [0, 0, 1.0]],
            distortion_coeffs=[0.0, 0.0, 0.0, 0.0],
        )
        items.append((name, "TUM", root / (name + "12"), ref))
    with args.output.open("w", newline="") as handle:
        writer = None
        for item in items:
            row = evaluate(*item, args.reports)
            if writer is None:
                writer = csv.DictWriter(handle, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            print(row["camera"], row["error_pct"], row["views"], row["flags"], flush=True)


if __name__ == "__main__":
    main()
