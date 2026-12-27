"""Recompute the book comparison with the standard library. Rebuild the grid table with --references."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(filename):
    with (HERE / filename).open(newline="") as f:
        return list(csv.DictReader(f))


def label(row):
    return " ".join((row["solver"], row["variant"], row["mode"]))


def grid_table(samples, controls, source):
    from evaluate import grid_error

    refs = json.loads(source.read_text())
    with (HERE / "projection.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["camera", "method", "grid_rms_px"])
        for camera, sample in samples.items():
            writer.writerow([camera, "TiltCal", sample["grid_rms_px"]])
            for control in controls:
                if camera != control["dataset"] or not control["f_px"]:
                    continue
                params = [float(control[k]) for k in ("fx", "fy", "cx", "cy", "k1", "k2")]
                writer.writerow([camera, label(control), grid_error(refs[camera], params)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--references", type=Path, help="Rebuild projection.csv from cache/HomoTT/calib_data.json"
    )
    args = p.parse_args()
    samples = {row["camera"]: row for row in read("results.csv") if row["split"] == "test"}
    controls = [row for row in read("controls.csv") if row["split"] == "test"]
    if len(samples) != 13:
        raise ValueError("Expected all 13 test IDs")
    if args.references:
        grid_table(samples, controls, args.references)
    grid = {}
    for row in read("projection.csv"):
        grid.setdefault(row["method"], []).append(float(row["grid_rms_px"]))
    methods = {}
    for method, key in (
        ("TiltCal", "tiltcal_px"),
        ("Pinhole only", "pinhole_px"),
        ("Initializer", "initial_px"),
        ("0.8 long edge", "prior_px"),
    ):
        methods[method] = {cam: float(row[key]) for cam, row in samples.items() if row[key]}
    for row in controls:
        method = methods.setdefault(label(row), {})
        if row["f_px"]:
            method[row["dataset"]] = float(row["f_px"])
    print("method | returned | median % | max % | <=5% | grid median px | TiltCal wins")
    refs = {cam: float(r["ref_px"]) for cam, r in samples.items()}
    errors = {
        name: {c: 100 * abs(f / refs[c] - 1) for c, f in values.items()}
        for name, values in methods.items()
    }
    for name, vals in errors.items():
        wins = sum(errors["TiltCal"][c] < e for c, e in vals.items() if c in errors["TiltCal"])
        v = list(vals.values())
        projection = f"{median(grid[name]):.3f}" if name in grid else "—"
        print(
            f"{name} | {len(v)}/13 | {median(v):.3f} | {max(v):.3f} | {sum(x <= 5 for x in v)} | {projection} | {wins if name != 'TiltCal' else '—'}"
        )
    print("Warnings", sum(bool(x["flags"]) for x in samples.values()))


if __name__ == "__main__":
    main()
