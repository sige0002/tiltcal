"""Summarize sampled RGB motion using separate TUM motion-capture measurements."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import tarfile
from decimal import Decimal
from itertools import pairwise
from pathlib import Path

from prepare_tum import ALL_DIGESTS, DIGESTS, EXTRA_DIGESTS, checksum

TOLERANCE = Decimal("0.020")


def nearest(samples, t):
    # Motion capture can have outages. Never infer a missing pose.
    candidate = min(samples, key=lambda p: abs(t - p[0]))
    return candidate if abs(t - candidate[0]) <= TOLERANCE else None


def relative_angle(a, b):
    p, q = a[4:8], b[4:8]
    dot = abs(sum(x * y for x, y in zip(p, q))) / (math.hypot(*p) * math.hypot(*q))
    return math.degrees(2 * math.acos(min(1.0, dot)))


def audit(cache, sequence):
    ref = json.loads((cache / "refs" / f"{sequence}.json").read_text())
    times = []
    for item in ref["frames"]:
        path = cache / "inputs" / sequence / item["file"]
        if checksum(path) != item["sha256"]:
            raise ValueError(f"Modified input {path}")
        times.append(Decimal(item["timestamp_s"]))
    prefix = f"rgbd_dataset_{sequence}"
    archive = cache / "archives" / f"{prefix}.tgz"
    if checksum(archive) != ALL_DIGESTS[sequence]:
        raise ValueError(f"Unexpected archive {archive}")
    with (
        tarfile.open(archive, "r:gz") as source,
        source.extractfile(f"{prefix}/groundtruth.txt") as stream,
    ):
        rows = [
            line.split()
            for line in stream.read().decode("ascii").splitlines()
            if line and not line.startswith("#")
        ]
    poses = [(Decimal(row[0]), *map(float, row[1:])) for row in rows]
    matched = [nearest(poses, t) for t in times]
    adjacent = [(a, b) for a, b in pairwise(matched) if a and b]
    translation = [math.dist(a[1:4], b[1:4]) for a, b in adjacent]
    rotation = [relative_angle(a, b) for a, b in adjacent]
    gaps = [float(b - a) for a, b in pairwise(times)]
    return {
        "sequence": sequence,
        "split": ref["split"],
        "profile": ref["profile"],
        "source_frames": ref["rgb_frames"],
        "selected_frames": len(times),
        "span_s": round(float(times[-1] - times[0]), 4),
        "median_spacing_s": round(statistics.median(gaps), 4),
        "max_spacing_s": round(max(gaps), 4),
        "matched_poses": sum(p is not None for p in matched),
        "adjacent_pose_pairs": len(adjacent),
        "median_step_m": round(statistics.median(translation), 4) if adjacent else None,
        "median_step_deg": round(statistics.median(rotation), 4) if adjacent else None,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--sequence", choices=ALL_DIGESTS, action="append")
    group.add_argument("--extra", action="store_true", help="All six additional recordings")
    args = cli.parse_args()
    writer = None
    for seq in args.sequence or (EXTRA_DIGESTS if args.extra else DIGESTS):
        row = audit(args.cache, seq)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()
