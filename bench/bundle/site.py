"""Render the interactive comparison from predictions and separate reference files."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

from evaluate import FRESH, SETS, read, reference_info, references, rows

from tiltcal.diagnostics import check_projection
from tiltcal.session import html
from tiltcal.stream import _probe

NAMES = {
    "extra": "DROID",
    "tumnew": "TUM",
    "euroc": "EuRoC",
    "droid": "Original DROID",
    "repeat": "Second DROID",
    "tum": "Original TUM",
}
LABELS = {
    "bundle": "TiltCal bundle",
    "C pinhole": "COLMAP pinhole",
    "C radial": "COLMAP radial",
    "C radial2 BA": "COLMAP RADIAL + BA",
    "scene": "TiltCal scene",
    "plane": "TiltCal plane",
    "family": "Camera family prior",
}
POST = {
    "start 0.45": "Fixed 0.45 × long edge",
    "start 0.8": "Fixed 0.80 × long edge",
    "start 1.4": "Fixed 1.40 × long edge",
    "multi": "Most views, then points",
}


def item(row):
    p = row["fx"]
    return dict(
        label=(LABELS | POST)[row["method"]],
        status=row["status"],
        f=(float(p) + float(row["fy"])) / 2 if p else None,
        error=float(row["error_pct"]) if p else None,
        ray=float(row["reference_max_mm"]) if row["reference_max_mm"] else None,
    )


def camera(group, ref, ps, raw):
    name = ps.stem
    r = read(ps)
    record = raw["bundle"]
    assert r["status"] == record["status"]
    entry = dict(
        name=NAMES[group] + " / " + name,
        id=group + "-" + name,
        result=r,
        note="Additional recording" if group in FRESH else "Development recording",
    )
    if record["role"].startswith("ext"):
        entry.update(benchmark="Stationary camera control. Only the arm should move.")
        return entry
    if record["ray_status"] == "ok":
        diag, _ = check_projection(r, reference=reference_info(ref))
        r["projection"]["reference"] = diag["reference"]
    ref_f = float(record["reference_f_px"])
    message = f"Reference focal length {ref_f:.2f} px."
    if record["error_pct"]:
        message += f" Focal error {float(record['error_pct']):.2f}%."
    if record["ray_status"] == "orientation":
        message += " Uncertain image orientation. Reference grid withheld."
    if record["ray_status"] == "invalid":
        message += " Lens inversion failed on the grid."
    note = "Warnings count as returns. Empty cells indicate a missing estimate or grid."
    if "family" in raw:
        note += " The family prior uses camera-specific knowledge and no images."
    if group in FRESH:
        entry["posthoc"] = [item(raw[k]) for k in POST]
    if group == "extra" and r["params"]:
        check = deepcopy(r)
        _probe(check, read(ps.parent.parent / "gray7" / ps.name))
        if "quantization" in check["projection"]:
            r["projection"]["quantization"] = check["projection"]["quantization"]
        change = check["quantization_check"].get("focal_change_pct")
        if change is not None:
            message += f" Clearing one gray bit changed focal length by {change:.2f}%."
        if r["status"] == "candidate" and check["flags"]:
            message += " The optional gray check would withhold YAML."
    entry.update(
        benchmark=message, compareNote=note, comparison=[item(raw[k]) for k in LABELS if k in raw]
    )
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "predictions", "csv", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    table = {}
    for r in rows(args.csv):
        table.setdefault((r["group"], r["sequence"]), {})[r["method"]] = r
    for r in rows(args.csv.with_name("posthoc.csv")):
        table[r["group"], r["sequence"]][r["method"]] = r
    records = []
    for group in SETS:
        refs = references(args.data, group)
        for path in sorted((args.predictions / group / "bundle").glob("*.json")):
            records.append(camera(group, refs[path.stem], path, table[group, path.stem]))
    assert len(records) == sum(SETS.values())
    # A candidate whose ray errors exceed the local diagnostic spread.
    records.sort(key=lambda e: e["id"] != "extra-REAL-wrist")
    args.output.write_text(
        html(dict(schema="tiltcal.session.v1", cameras=records)), encoding="utf8"
    )


if __name__ == "__main__":
    main()
