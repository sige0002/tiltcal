"""Join frozen predictions to calibration records. Never pass a reference to predict.py."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tiltcal.diagnostics import _distances, _reference, rays

HERE = Path(__file__).resolve().parent
KEYS = ("fx", "fy", "cx", "cy", "k1", "k2")
GRID_KEYS = ("refits", "models", "split")
SKIP_CENTER = {"GuptaLab-wrist"}


def references(droid, tum):
    table = json.loads((droid / "references.json").read_text())
    for path in sorted((tum / "refs").glob("freiburg*.json")):
        table[path.stem] = json.loads(path.read_text())
    if len(table) != 44:
        raise ValueError("Expected 39 DROID and five TUM camera records")
    return table


def reference_info(ref):
    fx, fy, cx, cy = [ref[k] for k in KEYS[:4]]
    return dict(
        image_width=ref["width"],
        image_height=ref["height"],
        camera_matrix=dict(data=[fx, 0, cx, 0, fy, cy, 0, 0, 1]),
        distortion_model="plumb_bob",
        distortion_coefficients=dict(data=ref["distortion"]),
    )


def baselines(table, controls):
    auto = table["AUTOLab-wrist"]
    for name, ref in table.items():
        if "profile" not in ref and ref["camera"] != "wrist":
            continue
        w, h = ref["width"], ref["height"]
        f = 525.0 if "profile" in ref else auto["focal"] * w / auto["width"]
        yield (
            name,
            "family",
            dict(status="ok", params=[f, f, (w - 1) * 0.5, (h - 1) * 0.5, 0.0, 0.0]),
        )
    for file in ("colmap_1t", "colmap_view_graph", "colmap_4t"):
        with (controls / (file + ".csv")).open() as f:
            for row in csv.DictReader(f):
                name = row["sequence"]
                model = row["camera_model"].split("_")[1].lower()
                method = file if file == "colmap_view_graph" else file + "_" + model
                params = None
                if row["status"] == "ok":
                    params = [float(row[k]) for k in KEYS[:5]] + [0.0]
                yield (
                    name,
                    method,
                    dict(
                        status=row["status"],
                        params=params,
                        width=int(row["width"]),
                        height=int(row["height"]),
                        frames_used=row.get("registered", ""),
                        model_name=row["camera_model"],
                    ),
                )


def predictions(folder, table, controls):
    for name, ref in table.items():
        for method in ("scene", "legacy", "video"):
            if "profile" in ref and method == "video":
                continue
            prediction = json.loads((folder / method / (name + ".json")).read_text())
            if prediction.get("projection", {}).get("reference") is not None:
                raise ValueError("Expected estimates without a reference")
            yield name, method, prediction
    yield from baselines(table, controls)


def score(name, method, r, ref):
    tum = "profile" in ref
    dataset = "TUM" if tum else "DROID"
    role = "handheld" if tum else ref["camera"]
    split = "dev" if name.startswith(("AUTOLab-", "freiburg1_")) else "test"
    actual = (ref["fx"] + ref["fy"]) * 0.5
    row = dict(
        dataset=dataset,
        split=split,
        sequence=name,
        camera=ref.get("profile", ref.get("serial")),
        role=role,
        method=method,
        status=r["status"],
        model=r.get("model_name", ""),
        used=r.get("frames_used", r.get("evidence", {}).get("participating_frames", "")),
        reference_f_px=actual,
        **dict.fromkeys(KEYS),
        f_px=None,
        error_pct=None,
        center_px=None,
        ray_status="no_estimate",
        reference_med_mm=None,
        reference_max_mm=None,
        **{k + "_max_mm": None for k in GRID_KEYS},
        budget10=None,
        flags=" | ".join(r.get("flags", [])),
    )
    if method.startswith("release"):
        row.update(
            quantization_max_mm=None, probe=r.get("quantization_check", {}).get("status", "")
        )
    if not r["params"]:
        return row
    w, h = ref["width"], ref["height"]
    assert (w, h) == (r.get("width", w), r.get("height", h))
    row.update(zip(KEYS, r["params"]))
    f = (row["fx"] + row["fy"]) / 2
    row.update(f_px=f, error_pct=100 * abs(f - actual) / actual)
    if method in ("scene", "video") or method.startswith("release"):
        p = r["projection"]
        assert p["depth_mm"] == 500 and p["budget_mm"] is None
        maximum = 0.0
        for key in GRID_KEYS + ("quantization",):
            if p.get(key):
                row[key + "_max_mm"] = p[key]["max_mm"]
                maximum = max(maximum, p[key]["max_mm"])
        row["budget10"] = (
            "pass" if r["status"] == "candidate" and p["refits"] and maximum <= 10 else "withhold"
        )
    if name in SKIP_CENTER:
        row.update(ray_status="orientation")
        return row
    row["center_px"] = float(np.linalg.norm(np.array(r["params"][2:4]) - [ref["cx"], ref["cy"]]))
    truth = _reference(reference_info(ref), (w, h))
    try:
        check = _distances(rays(r["params"], (w, h)), [truth], 500)
    except ValueError:
        row.update(ray_status="invalid")
        return row
    row.update(
        ray_status="ok", reference_med_mm=check["median_mm"], reference_max_mm=check["max_mm"]
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("predictions", "droid", "tum", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--controls", type=Path, default=HERE)
    args = parser.parse_args()
    table = references(args.droid, args.tum)
    rows = [
        score(name, method, r, table[name])
        for name, method, r in predictions(args.predictions, table, args.controls)
    ]
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row["sequence"], row["method"])))


if __name__ == "__main__":
    main()
