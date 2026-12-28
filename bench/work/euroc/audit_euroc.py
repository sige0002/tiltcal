"""Check EuRoC inputs without decoding pixels and emit reproducible clip summaries."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent


def audit(cache, row):
    clip = f"{row['sequence']}-{row['camera']}"
    ref = json.loads((cache / "refs" / f"{clip}.json").read_text())
    folder = cache / "inputs" / clip
    count = int(row["frames"])
    names = [f"{i:03d}.png" for i in range(count)]
    if sorted(p.name for p in folder.iterdir()) != names or ref["sequence"] != clip:
        raise ValueError(f"Wrong files or reference for {clip}")
    frames = ref["frames"]
    if [item["file"] for item in frames] != names:
        raise ValueError(f"Unexpected frame order in {clip}")
    digest = hashlib.sha256()
    times = []
    for i, frame in enumerate(frames):
        raw = (folder / frame["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != frame["sha256"]:
            raise ValueError(f"Modified image in {clip}")
        if frame["frame_index"] != round(i * (ref["source_frames"] - 1) / (count - 1)):
            raise ValueError(f"Unexpected sample index in {clip}")
        digest.update(raw)
        times.append(int(frame["timestamp_ns"]))
    spacing = [b - a for a, b in pairwise(times)]
    if min(spacing) <= 0:
        raise ValueError(f"Non-increasing timestamps in {clip}")
    return {
        "clip": clip,
        "profile": ref["profile"],
        "source_frames": ref["source_frames"],
        "selected_frames": count,
        "span_s": (times[-1] - times[0]) / 1e9,
        "median_spacing_s": statistics.median(spacing) / 1e9,
        "max_spacing_s": max(spacing) / 1e9,
        "png_stream_sha256": digest.hexdigest(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    args = cli.parse_args()
    with (HERE / "manifest.csv").open(newline="") as stream:
        rows = [audit(args.cache, row) for row in csv.DictReader(stream)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
