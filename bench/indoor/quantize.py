"""Measure the effect of rounding detected corners to a policy output grid.

Run without arguments for the local example, or supply the checks.json from
tiltcal verify. No images, network access or robot connection needed.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from tiltcal import board_points, reframe, verify_board

HERE = Path(__file__).resolve().parent


def example():
    html = (HERE.parents[1] / "docs/verify.html").read_text(encoding="utf8")
    return json.loads(
        html.split('<script type="application/json" id="data">', 1)[1].split("</script>", 1)[0]
    )


def tum(cache):
    from boards import ARCHIVES
    from collect import load_csv, params
    from examples import pictures

    fits = load_csv(HERE / "release/fits.csv")
    for idx in ARCHIVES:
        images = list(pictures(cache / f"fr{idx}_rgb_calibration.tgz", idx))
        sequences = {}
        for row in fits:
            name, method = row["sequence"], row["method"]
            if (
                row["cohort"] == "TUM"
                and name.startswith(f"freiburg{idx}_")
                and method in {"adaptive", "OPEN_BA"}
            ):
                fx, fy, cx, cy, *dist = params(row)
                K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
                sequences.setdefault(name, {})[method] = dict(
                    K=K,
                    distortion=dist[:5],
                    image_size=[640, 480],
                    status="external" if method == "OPEN_BA" else row["status"],
                )
        for name, lenses in sequences.items():
            yield (
                name,
                verify_board(
                    lenses["adaptive"],
                    images,
                    grid=(8, 6),
                    frames=len(images),
                    against=lenses["OPEN_BA"],
                ),
            )


def measure(report, size, inside):
    """Use matching poses and the same held-out image measurements at each size."""
    paired = "paired" in report
    views = 0
    total = 0
    values = []
    for index, row in enumerate(report["views"], 1):
        if "result" not in row or (paired and "comparison" not in row):
            continue
        plane = row["result"]
        checks = plane["checks"]
        total += len(checks)
        if inside:
            checks = [c for c in checks if not c["outside_fit_hull"]]
        if not checks:
            continue
        views += 1
        source = np.array([c["pixel"] for c in checks])
        truth = np.array([c["expected"] for c in checks])
        transform = reframe(plane, letterbox=(size, size))
        pixels = transform.to_output(source)

        def lookup(uv):
            result = board_points(report, uv, view=index, letterbox=(size, size))
            if paired and "comparison" not in result:
                raise ValueError(f"Unusable paired projection for view {index}")
            return result

        sub = lookup(pixels)
        rounded = lookup(np.rint(pixels))
        xy = np.asarray(sub["xy"])
        np.testing.assert_allclose(xy, [c["measured"] for c in checks], atol=1e-7, rtol=1e-8)

        def distance(a, b):
            return np.linalg.norm(np.subtract(a, b), axis=1)

        H, _ = cv.findHomography(np.asarray(plane["fit_pixels"]), np.asarray(plane["fit_xy"]))
        if H is None:
            raise ValueError(f"Cannot fit a homography in view {index}")

        def raw(uv):
            val = transform.to_source(uv)
            projected = np.c_[val, np.ones(len(val))] @ H.T
            if np.any(abs(projected[:, 2]) < 1e-10):
                raise ValueError("Invalid homography projection")
            return distance(projected[:, :2] / projected[:, 2:], truth)

        delta = distance(xy, rounded["xy"])
        data = {
            "subpixel": distance(xy, truth),
            "rounded": distance(rounded["xy"], truth),
            "raw_subpixel": raw(pixels),
            "raw_rounded": raw(np.rint(pixels)),
            "rounding_shift": delta,
        }
        if paired:
            data.update(
                other_subpixel=distance(sub["comparison"]["xy"], truth),
                other_rounded=distance(rounded["comparison"]["xy"], truth),
                lens_shift=np.asarray(sub["comparison"]["delta"]),
            )
        values.append(data)
    if not values:
        raise ValueError("No usable check points")
    flat = {k: np.concatenate([v[k] for v in values]) for k in values[0]}
    out = dict(
        camera_status=report["camera_status"],
        unit=report["unit"],
        side=size,
        sampled=report["sampled"],
        usable=views,
        available=total,
        points=len(flat["rounded"]),
    )
    for key, arr in flat.items():
        if not np.isfinite(arr).all():
            raise ValueError(f"Invalid {key}")
        for q in (50, 95):
            out[f"{key}_p{q}"] = f"{np.percentile(arr, q):.7f}"
    if paired:
        out["rounding_larger"] = int(np.sum(flat["rounding_shift"] > flat["lens_shift"]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("report", nargs="?", type=Path, help="Path to checks.json")
    source.add_argument("--tum-cache", type=Path, help="Reproduce the table with two TUM archives")
    parser.add_argument("--sizes", type=int, nargs="+", default=[112, 224, 448, 896])
    parser.add_argument(
        "--inside", action="store_true", help="Only known targets inside or on the fit hull"
    )
    args = parser.parse_args()
    cv.setNumThreads(1)
    if min(args.sizes) < 1:
        parser.error("Grid sizes must be positive")
    if args.tum_cache:
        inputs = tum(args.tum_cache)
    elif args.report:
        inputs = [("capture", json.loads(args.report.read_text(encoding="utf8")))]
    else:
        inputs = [("example", example())]
    results = []
    for name, report in inputs:
        if report.get("schema") != "tiltcal.board.v1":
            parser.error("Use the checks.json from tiltcal verify")
        if (
            report.get("camera_status") == "review"
            or report.get("status") != "measured"
            or report.get("warnings")
        ):
            print(
                f"{name}: inspect camera, budget and warnings in the verification report",
                file=sys.stderr,
            )
        for size in args.sizes:
            results.append(
                dict(
                    source=name, inside_only=int(args.inside), **measure(report, size, args.inside)
                )
            )
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, cv.error, KeyError) as exc:
        raise SystemExit(f"Cannot score this capture. {exc}") from exc
