"""Compare principal-point policies with exactly one shared feature extraction."""

import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from tiltcal import fit, observations
from tiltcal.diagnostics import _distances, _grid, _rays, rays
from tiltcal.matches import sample
from tiltcal.selection import choose_plane


def shared(folder, crop):
    def frames():
        for i, path in enumerate(sorted(folder.glob("*.png"))):
            image = cv.imread(str(path), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
            cut = image.shape[1] // 5 if crop else 0
            yield str(i), image[:, cut:]

    images, _, size = sample(frames())
    small, _, _, _, matched = observations(
        ((str(i), im) for i, im in enumerate(images)), frames=12, long_edge=960
    )
    ratio = np.array(size) / small
    tracks = [((x + 0.5) * ratio - 0.5, (y + 0.5) * ratio - 0.5) for x, y in matched]
    return tracks, size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("crop_scores", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(2)
    fits = []
    for folder in sorted((args.root / "HomoTT12").iterdir()):
        if not folder.is_dir():
            continue
        for crop in (False, True):
            tracks, size = shared(folder, crop)
            for method in ("centered", "free", "select"):
                r = (
                    choose_plane(tracks, size)
                    if method == "select"
                    else fit(tracks, size, centered=method == "centered")
                )
                fits.append((folder.name, crop, method, r))
        print(folder.name, flush=True)
    assert len(fits) == 90
    with args.crop_scores.open() as f:
        saved = {
            (r["camera"], r["condition"]): r for r in csv.DictReader(f) if r["method"] == "select"
        }
    meta = json.loads((args.root / "HomoTT/calib_data.json").read_text())
    rows = []
    for name, crop, method, r in fits:
        p = r["params"]
        ref = meta[name]
        K = np.array(ref["K"])
        size = (r["width"], r["height"])
        K[0, 2] -= ref["width"] - size[0]
        condition = "crop" if crop else "full"
        f = (p[0] + p[1]) * 0.5
        if method == "select":
            other = saved[name, condition]
            assert other["model"] == r["model_name"] and abs(f - float(other["f_px"])) < 1e-5
        row = dict(
            camera=name,
            condition=condition,
            method=method,
            fx=p[0],
            fy=p[1],
            cx=p[2],
            cy=p[3],
            k1=p[4],
            k2=p[5],
            error_pct=100 * abs(f / ref["focal"] - 1),
            center_px=np.linalg.norm(np.array(p[2:4]) - K[:2, 2]),
            matches=sum(view["count"] for view in r["views"]),
            ray_status="invalid",
            reference_med_mm=None,
            reference_max_mm=None,
        )
        try:
            truth = _rays(_grid(*size), K, np.asarray(ref["distortion_coeffs"]).ravel())
            dist = _distances(rays(p, size), [truth], 500.0)
            row.update(
                ray_status="ok", reference_med_mm=dist["median_mm"], reference_max_mm=dist["max_mm"]
            )
        except ValueError:
            pass
        rows.append(row)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
