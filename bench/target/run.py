"""Paired TUM tests for target calibration. See PROTOCOL.md and README.md."""

import argparse
import csv
import hashlib
import re
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from tiltcal import Camera
from tiltcal.board import split
from tiltcal.frames import _indices
from tiltcal.target import _evaluate, _fit, _observe, _ordinary, _solve

DIGESTS = {
    "fr1": "708518afb94b0e30664129dd05830502e2eb706baca0bb851e35102137c8c1ce",
    "fr2": "5fe7474cbc869fffcba749ca12a14da015f52d3abdb52534986e304cb33e1f81",
}
GRID = (8, 6)
XY, MASK = split(GRID)
XYZ = np.c_[XY, np.zeros(len(XY))]
METHODS = ("opencv", "filtered", "hu-control", "target")


def read(folder, name):
    archive = folder / f"{name}_rgb_calibration.tgz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGESTS[name]:
        raise ValueError("Archive checksum mismatch")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with tarfile.open(archive, mode="r:gz") as source:
            for item in source:
                if item.isfile() and re.fullmatch(r"left-[0-9]+\.png", item.name):
                    with (root / item.name).open("xb") as dest:
                        dest.write(source.extractfile(item).read())
        return _observe(root, 80, GRID, "rgb")


def hu_control(size, views):
    # Implementation of the order-selection rule in Hu, arXiv:2609.10082.
    # Within this development split, use every fifth detection for selection.
    valid = set(list(views)[4::5])
    train = {i: uv for i, uv in views.items() if i not in valid}
    statistics = []
    for model in ("brown4", "brown5"):
        lens, info = _fit(XY, train, size, model)
        assert len(info["rows"]) >= 8
        errors = []
        for i in sorted(valid):
            ok, r, t = cv.solvePnP(XYZ, views[i].astype(float), lens.K, lens.distortion)
            if not ok:
                raise ValueError("No board pose")
            predicted = lens.project(XYZ @ cv.Rodrigues(r)[0].T + t.ravel())
            errors.append(np.linalg.norm(predicted - views[i], axis=1).mean())
        statistics.append(np.array([np.mean(errors), np.max(errors)]))
    return "brown5" if np.all(statistics[1] <= statistics[0]) else "brown4"


def evaluate(size, records, detections, test, *, stress=False):
    order = [i for i in range(len(records)) if i not in test] + list(test)
    cut = len(order) - len(test)
    rows = [records[i] for i in order]
    uv = [None if detections[i] is None else detections[i].copy() for i in order]
    if stress:
        known = [i for i, a in enumerate(uv[:cut]) if a is not None]
        for i in known[5::6]:
            uv[i][19, 0] += 8.0
    answer = _solve(size, rows, uv, GRID, None, cut=cut)
    dev = {i: uv[i] for i, row in enumerate(answer["views"][:cut]) if "reason" not in row}
    holdout = answer["views"][cut:]
    summary = dict(
        images=len(uv),
        detected=answer["detected"],
        development=len(dev),
        reserved=len(test),
    )
    for method in METHODS:
        if method == "target":
            if "K" not in answer:
                yield method, dict(**summary, status="insufficient"), []
                continue
            lens = Camera.read(answer)
            model = answer["selected_model"]
            fit = answer["fit"]
            report = answer["holdout"]
            status = answer["status"]
        else:
            model = "brown5"
            if method == "opencv":
                lens, rms = _ordinary(XY, dev, size)
                fit = dict(rows=list(dev), rms_px=rms)
            else:
                if method == "hu-control":
                    model = hu_control(size, dev)
                lens, fit = _fit(XY, dev, size, model)
            report = _evaluate(lens, holdout, uv, GRID, None)
            status = report["status"]
            if method == "opencv" and "opencv" in answer:
                assert report["error"] == answer["opencv"]["error"]
        assert set(fit["rows"]).issubset(dev)
        points = [
            (p["error"], p["error_px"])
            for view in report["views"]
            if "result" in view
            for p in view["result"]["checks"]
        ]
        assert len(points) == MASK.sum() * report["usable"]
        yield (
            method,
            dict(
                **summary,
                status=status,
                model=model,
                retained=len(fit["rows"]),
                fit_rms_px=round(float(fit["rms_px"]), 7),
                fx=round(float(lens.focal[0]), 4),
                fy=round(float(lens.focal[1]), 4),
                evaluated=report["usable"],
            ),
            points,
        )


def metrics(points):
    if not points:
        return dict(checks=0)
    values, pixels = np.array(points).T
    return dict(
        checks=len(values),
        median_sq=round(float(np.median(values)), 7),
        p95_sq=round(float(np.percentile(values, 95)), 7),
        max_sq=round(float(np.max(values)), 7),
        mean_sq=round(float(np.mean(values)), 7),
        median_px=round(float(np.median(pixels)), 7),
        p95_px=round(float(np.percentile(pixels, 95)), 7),
    )


def cases(size, rows, uv):
    for n, label in [(40, "default"), (80, "all"), (40, "perturbed")]:
        ids = _indices(len(rows), n)
        test = range(len(ids) * 4 // 5, len(ids))
        for method, stats, points in evaluate(
            size,
            [rows[i] for i in ids],
            [uv[i] for i in ids],
            test,
            stress=label == "perturbed",
        ):
            yield dict(case=label, method=method, **stats, **metrics(points))

    pooled = {method: [] for method in METHODS}
    for j, block in enumerate(np.array_split(np.arange(len(rows)), 5)):
        for method, stats, points in evaluate(size, rows, uv, block.tolist()):
            pooled[method].extend(points)
            yield dict(case=f"block-{j}", method=method, **stats, **metrics(points))
    for method, points in pooled.items():
        yield dict(case="pooled", method=method, **metrics(points))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    writer = None
    for name in DIGESTS:
        data = read(args.archives, name)
        print(f"Checking {name}", file=sys.stderr)
        for case in cases(*data):
            row = dict(dataset=name, **case)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
