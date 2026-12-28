"""Join saved predictions to per-recording references, without running a fit."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

from tiltcal.diagnostics import _distances, _reference, rays

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / "work"
sys.path.insert(0, str(WORK))
from score import KEYS, reference_info  # noqa: E402

sys.path.pop(0)

SETS = dict(extra=13, tumnew=6, euroc=6, droid=39, repeat=13, tum=5)
FRESH = ("extra", "tumnew", "euroc")
COLMAP = {"SIMPLE_RADIAL": "C radial", "SIMPLE_PINHOLE": "C pinhole", "RADIAL": "C radial2 BA"}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def write(path, data):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def references(root, group):
    if group in ("droid", "repeat", "extra"):
        table = read(root / group / "references.json")
    else:
        table = {p.stem: read(p) for p in sorted((root / group / "refs").glob("*.json"))}
    if len(table) != SETS[group]:
        raise ValueError(f"Expected {SETS[group]} references for {group}")
    return table


def controls(group):
    prefix = "colmap" if group in ("droid", "tum") else "colmap_" + group
    methods = [prefix + "_1t.csv"]
    if group in FRESH:
        methods.append(prefix + "_radial_ba_1t.csv")
    table = {}
    for method in methods:
        for row in rows(WORK / method):
            params = None
            if row["status"] == "ok":
                params = [float(row[k]) for k in KEYS[:5]] + [float(row.get("k2", 0))]
            key = (row["sequence"], COLMAP[row["camera_model"]])
            assert key not in table
            table[key] = dict(
                status=row["status"],
                params=params,
                frames_used=row["registered"],
                model_name=row["camera_model"],
                width=int(row["width"]),
                height=int(row["height"]),
                elapsed_s=row["total_s"],
                termination=row.get("ba_termination", ""),
            )
    return table


def earlier(group):
    label = "release-second" if group == "repeat" else "release"
    return {
        r["sequence"]: dict(
            status=r["status"],
            model_name=r["model"],
            params=[float(r[k]) for k in KEYS] if r["f_px"] else None,
            frames_used=r["used"],
            flags=[r["flags"]] if r["flags"] else [],
        )
        for r in rows(WORK / "release.csv")
        if r["method"] == label
    }


def projection(params, ref, group, name):
    if (group in ("droid", "repeat") and name == "GuptaLab-wrist") or (
        group == "extra" and name == "RAD-wrist"
    ):
        return dict(ray_status="orientation")
    size = (ref["width"], ref["height"])
    center = math.hypot(params[2] - ref["cx"], params[3] - ref["cy"])
    truth = _reference(reference_info(ref), size)
    try:
        grid = _distances(rays(params, size), [truth], 500.0)
    except ValueError:
        return dict(ray_status="invalid", center_px=center)
    return dict(
        ray_status="ok",
        center_px=center,
        reference_med_mm=grid["median_mm"],
        reference_max_mm=grid["max_mm"],
    )


def score(group, name, ref, method, r):
    actual = (ref["fx"] + ref["fy"]) * 0.5
    role = ref.get("camera", "flight" if group == "euroc" else "handheld")
    info = r.get("evidence", {})
    row = dict(
        group=group,
        sequence=name,
        role=role,
        camera=ref.get("profile", ref.get("serial")),
        method=method,
        status=r["status"],
        model=r.get("model_name", ""),
        used=r.get("frames_used", info.get("participating_frames")),
        reference_f_px=actual,
        **dict.fromkeys(KEYS),
        error_pct=None,
        ray_status="no_estimate",
        center_px=None,
        reference_med_mm=None,
        reference_max_mm=None,
        refits_max_mm=None,
        models_max_mm=None,
        split_max_mm=None,
        gain_pct=info.get("focal_noise_gain_pct"),
        elapsed_s=r.get("elapsed_s"),
        termination=r.get("termination", ""),
        flags=" | ".join(r.get("flags", [])),
    )
    p = r["params"]
    if p is None:
        return row
    size = ref["width"], ref["height"]
    for k, v in zip(("width", "height"), size):
        assert v == r.get(k, v), (group, name, k)
    assert len(p) == 6 and all(math.isfinite(v) for v in p)
    row.update(zip(KEYS, p))
    row.update(error_pct=100 * abs(0.5 * (p[0] + p[1]) - actual) / actual)
    row.update(projection(p, ref, group, name))
    diagnostic = r.get("projection", {})
    if diagnostic:
        assert diagnostic["reference"] is None and diagnostic["budget_mm"] is None
        assert diagnostic["depth_mm"] == 500
        for key in ("refits", "models", "split"):
            if diagnostic[key]:
                row[key + "_max_mm"] = diagnostic[key]["max_mm"]
    return row


def evaluate(root, pred, group):
    table = references(root, group)
    base = controls(group)
    old = earlier(group) if group not in FRESH else {}
    auto = (
        read(root / "droid" / "references.json")["AUTOLab-wrist"]
        if group in ("extra", "droid", "repeat")
        else None
    )
    selected = sorted((pred / group / "bundle").glob("*.json"))
    assert {p.stem for p in selected} == set(table), group
    data = []
    for path in selected:
        name = path.stem
        ref = table[name]
        records = {"bundle": read(path)}
        if ref.get("camera", "").startswith("ext"):
            data.append(score(group, name, ref, "bundle", records["bundle"]))
            continue
        if group in FRESH:
            for method in (
                ["scene", "plane", "gray7", "video"] if group == "extra" else ["scene", "plane"]
            ):
                records[method] = read(pred / group / method / path.name)
        else:
            records["scene"] = old[name]
        for model in list(COLMAP.values())[: 3 if group in FRESH else 2]:
            records[model] = base[name, model]
        if group != "euroc":
            w, h = ref["width"], ref["height"]
            f = 525.0 if auto is None else auto["focal"] * w / auto["width"]
            records["family"] = dict(
                status="ok", params=[f, f, (w - 1) * 0.5, (h - 1) * 0.5, 0.0, 0.0]
            )
        for method, r in records.items():
            data.append(score(group, name, ref, method, r))
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "predictions", "output"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--groups", nargs="+", choices=SETS, default=list(SETS))
    args = ap.parse_args()
    output = []
    for group in args.groups:
        output.extend(evaluate(args.data, args.predictions, group))
    write(args.output, output)


if __name__ == "__main__":
    main()
