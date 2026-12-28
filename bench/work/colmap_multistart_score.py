"""Validate all three focal starts per camera, then score the post-hoc COLMAP control."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

NAMES = ("0.45", "0.8", "1.4")
SIZES = {"extra": 13, "tumnew": 6, "euroc": 6}


def ranking(row):
    if row["status"] != "ok":
        return 0, 0, -int(row["start_index"])
    return int(row["registered"]), int(row["points3d"]), -int(row["start_index"])


def group_rows(path):
    groups = {name: {} for name in SIZES}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["camera_model"] != "SIMPLE_PINHOLE":
                raise ValueError("Expected SIMPLE_PINHOLE for every start")
            groups[row["dataset"]].setdefault(row["sequence"], []).append(row)
    for label, clips in groups.items():
        if len(clips) != SIZES[label]:
            raise ValueError(f"Unexpected number of {label} clips")
        for seq, rows in clips.items():
            rows.sort(key=lambda r: int(r["start_index"]))
            if [r["start_index"] for r in rows] != ["0", "1", "2"]:
                raise ValueError(f"Missing or duplicated starts for {seq}")
            selected = max(rows, key=ranking)
            for row, factor in zip(rows, NAMES):
                if row["initial_factor"] != factor or row["selected"] != str(int(row is selected)):
                    raise ValueError(f"Unexpected factor or selection for {seq}")
    return groups


def score(clips, refs):
    errors = {name: [] for name in (*NAMES, "selected")}
    for seq, rows in clips.items():
        ref = refs[seq]
        target = (ref["fx"] + ref["fy"]) / 2
        for row in rows:
            if row["status"] != "ok":
                continue
            if (int(row["width"]), int(row["height"])) != (ref["width"], ref["height"]):
                raise ValueError(f"Reference dimensions differ for {seq}")
            estimate = (float(row["fx"]) + float(row["fy"])) / 2
            if not math.isfinite(estimate) or estimate <= 0:
                raise ValueError(f"Invalid estimate for {seq}")
            pct = 100 * abs(estimate - target) / target
            errors[row["initial_factor"]].append(pct)
            if row["selected"] == "1":
                errors["selected"].append(pct)
    return errors


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("csv", type=Path)
    args = cli.parse_args()
    groups = group_rows(args.csv)
    print("| Set | Start | Returned | Below 5% | Median error |")
    print("| --- | --- | ---: | ---: | ---: |")
    for label, clips in groups.items():
        folder = args.root / label
        if label == "extra":
            refs = json.loads((folder / "references.json").read_text())
        else:
            refs = {p.stem: json.loads(p.read_text()) for p in (folder / "refs").glob("*.json")}
        for start, values in score(clips, refs).items():
            n = len(clips)
            hits = sum(error < 5 for error in values)
            med = f"{median(values):.2f}%" if values else "—"
            print(f"| {label} | {start} | {len(values)}/{n} | {hits}/{n} | {med} |")


if __name__ == "__main__":
    main()
