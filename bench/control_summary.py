"""Summarize all 12-view control results, without access to calibration references."""

import argparse
import csv
import math
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median

FIELDS = (
    "dataset",
    "split",
    "solver",
    "variant",
    "mode",
    "attempted",
    "estimated",
    "f_px",
    "fx",
    "fy",
    "cx",
    "cy",
    "k1",
    "k2",
    "seconds_12",
)


def split(dataset):
    if dataset in {"DellWide", "SamsungGlossyFront"}:
        return "dev"
    if dataset in {"far", "near_withloop"}:
        return "tum"
    if dataset == "Video1":
        return "video"
    return "test"


def read_groups(paths, keys):
    groups = defaultdict(list)
    for path in paths:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or not set(keys).issubset(reader.fieldnames):
                raise ValueError(f"Unexpected columns or empty input in {path}")
            for row in reader:
                groups[tuple(row[k] for k in keys)].append(row)
    return groups


def timing(rows):
    values = {float(row["seconds_12"]) for row in rows}
    if len(values) != 1 or any(t <= 0 or not math.isfinite(t) for t in values):
        raise ValueError("Timing must be identical within each run")
    return values.pop()


def summary(geo, three):
    geom = read_groups(geo, ("dataset", "variant", "mode"))
    triplets = read_groups(three, ("dataset",))
    frames = {}
    for (dataset, variant, mode), rows in sorted(geom.items()):
        names = {row["frame"] for row in rows}
        if len(rows) != 12 or len(names) != 12:
            raise ValueError(f"Expected twelve estimates for {dataset}, {variant}, {mode}")
        if names != frames.setdefault(dataset, names):
            raise ValueError(f"Different input views across models for {dataset}")
        if mode not in {"shared", "independent"}:
            raise ValueError(f"Unsupported camera mode {mode}")
        values = {}
        for col in ("fx", "fy", "cx", "cy", "k1", "k2"):
            column = [float(row[col]) for row in rows]
            if not all(map(math.isfinite, column)):
                raise ValueError("Nonfinite estimate")
            if mode == "shared" and not all(
                math.isclose(v, column[0], rel_tol=1e-5) for v in column
            ):
                raise ValueError(f"Shared intrinsics disagree in {col}")
            values[col] = median(column)
        shared = mode == "shared"
        yield dict(
            dataset=dataset,
            split=split(dataset),
            solver="GeoCalib",
            variant=variant,
            mode=mode if shared else "independent_median",
            attempted=1 if shared else 12,
            estimated=1 if shared else 12,
            f_px=(values["fx"] + values["fy"]) / 2,
            **values,
            seconds_12=timing(rows),
        )
    for (dataset,), rows in sorted(triplets.items()):
        ids = {(row["first"], row["second"], row["third"]) for row in rows}
        names = sorted({item for triple in ids for item in triple})
        if len(rows) != 220 or len(names) != 12 or ids != set(combinations(names, 3)):
            raise ValueError(f"Incomplete triples for {dataset}")
        if dataset in frames and frames[dataset] != set(names):
            raise ValueError(f"Different input views across methods for {dataset}")
        states = {"ok", "too_few_tracks", "no_model"}
        if any(row["state"] not in states for row in rows):
            raise ValueError(f"Unknown triple status for {dataset}")
        attempts = sum(row["state"] != "too_few_tracks" for row in rows)
        estimates = [float(row["f_px"]) for row in rows if row["state"] == "ok"]
        if any(not math.isfinite(v) or v <= 0 for v in estimates):
            raise ValueError(f"Invalid focal estimate for {dataset}")
        f = median(estimates) if estimates else ""
        yield dict(
            dataset=dataset,
            split=split(dataset),
            solver="PoseLib-hf",
            variant="case1",
            mode="triplet_median",
            attempted=attempts,
            estimated=len(estimates),
            f_px=f,
            fx=f,
            fy=f,
            cx=float(rows[0]["width"]) / 2,
            cy=float(rows[0]["height"]) / 2,
            k1=0.0,
            k2=0.0,
            seconds_12=timing(rows),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geo", nargs="+", type=Path, default=[])
    parser.add_argument("--three", nargs="+", type=Path, default=[])
    args = parser.parse_args()
    if not args.geo and not args.three:
        parser.error("Provide at least one CSV file")
    writer = csv.DictWriter(sys.stdout, FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in summary(args.geo, args.three):
        writer.writerow(
            {k: format(v, ".10g") if isinstance(v, float) else v for k, v in row.items()}
        )
