"""Recompute summary tables and check published denominators from the per-clip CSV."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SIZES = {"extra": 13, "tumnew": 6, "euroc": 6, "droid": 13, "repeat": 13, "tum": 5}
CORE = {"bundle", "scene", "C pinhole", "C radial"}


def value(rows, key):
    x = [float(v[key]) for v in rows if v[key] != ""]
    return round(median(x), 6) if x else ""


def below(rows, key, bound):
    return sum(1 for r in rows if r[key] != "" and float(r[key]) < bound)


def grouped(rows, key):
    blocks = defaultdict(list)
    for r in rows:
        blocks[r[key]].append(r)
    return blocks


def pairs(rows, bundle, key):
    own = {r["sequence"]: float(r[key]) for r in rows if r[key] != ""}
    other = {r["sequence"]: float(r[key]) for r in bundle if r[key] != ""}
    common = sorted(own.keys() & other.keys())
    delta = [own[q] - other[q] for q in common]
    return dict(
        wins=sum(d > 0 for d in delta),
        ties=sum(d == 0 for d in delta),
        pairs=len(delta),
        median_advantage=round(median(delta), 6) if delta else "",
    )


def summarize(group, data):
    methods = grouped(data, "method")
    expected = CORE.copy()
    if group != "euroc":
        expected.add("family")
    if group in ("extra", "tumnew", "euroc"):
        expected.update(["plane", "C radial2 BA"])
    if group == "extra":
        expected.update(["gray7", "video"])
    assert set(methods) == expected, (group, set(methods))
    bundle = methods["bundle"]
    names = {b["sequence"] for b in bundle}
    assert len(names) == SIZES[group]
    for method, rows in methods.items():
        assert len(rows) == len(names) and {r["sequence"] for r in rows} == names
        serials = list(grouped(rows, "camera").values())
        by_device = [value(s, "error_pct") for s in serials if value(s, "error_pct") != ""]
        errors = [r for r in rows if r["error_pct"] != ""]
        rays = [r for r in rows if r["reference_max_mm"] != ""]
        candidates = [r for r in rows if r["status"] == "candidate"]
        measured = [r for r in candidates if r["reference_max_mm"] != ""]
        yield dict(
            group=group,
            method=method,
            inputs=len(rows),
            returned=len(errors),
            below_5_pct=below(rows, "error_pct", 5),
            median_pct=value(errors, "error_pct"),
            candidates=len(candidates)
            if method in ("bundle", "scene", "plane", "gray7", "video")
            else "",
            candidates_below_5=below(candidates, "error_pct", 5) if candidates else "",
            center_median_px=value(errors, "center_px"),
            valid_grids=len(rays),
            invalid_grids=sum(r["ray_status"] == "invalid" for r in rows),
            median_grid_max_mm=value(rays, "reference_max_mm"),
            grids_le_10=sum(float(r["reference_max_mm"]) <= 10 for r in rays),
            measured_candidates=len(measured) if candidates else "",
            measured_candidates_le_10=sum(float(r["reference_max_mm"]) <= 10 for r in measured)
            if candidates
            else "",
            cameras_with_estimate=len(by_device),
            cameras=len(serials),
            median_of_camera_medians_pct=round(median(by_device), 6) if by_device else "",
            **(
                {"bundle_f_" + k: v for k, v in pairs(rows, bundle, "error_pct").items()}
                if method != "bundle"
                else {"bundle_f_" + k: "" for k in pairs([], [], "error_pct")}
            ),
            **(
                {"bundle_grid_" + k: v for k, v in pairs(rows, bundle, "reference_max_mm").items()}
                if method != "bundle"
                else {"bundle_grid_" + k: "" for k in pairs([], [], "reference_max_mm")}
            ),
        )


def generate(path):
    with path.open() as f:
        groups = grouped(csv.DictReader(f), "group")
    assert groups.keys() == SIZES.keys()
    for group, records in groups.items():
        fixed = [r for r in records if r["role"].startswith("ext")]
        if group == "droid":
            assert len(fixed) == 26 and all(r["status"] == "insufficient" for r in fixed)
        else:
            assert not fixed
        yield from summarize(group, [r for r in records if not r["role"].startswith("ext")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = list(generate(HERE / "results.csv"))
    path = HERE / "summary.csv"
    if args.write:
        with path.open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    else:
        with path.open() as f:
            assert list(csv.DictReader(f)) == [{k: str(v) for k, v in row.items()} for row in rows]
    for r in rows:
        print(
            r["group"],
            r["method"],
            r["below_5_pct"],
            "of",
            r["inputs"],
            "under 5%",
            r["median_pct"],
            "median",
            r["median_grid_max_mm"],
            "mm",
        )


if __name__ == "__main__":
    main()
