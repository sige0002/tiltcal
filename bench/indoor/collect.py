"""Gather saved camera outputs. Estimators must finish before accessing references."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3", "omega")
OLD = {
    "C radial": "SIMPLE_RADIAL",
    "C pinhole": "SIMPLE_PINHOLE",
    "C radial2 BA": "RADIAL",
    "bundle": "bundle",
    "family": "family",
}
LABELS = {
    "ath": "ETH3D-train",
    "ch": "ETH3D-test",
    "mono": "MonoVO",
    "euroc": "EuRoC",
    "extra": "DROID",
    "tumnew": "TUM",
}
COLUMNS = ("cohort", "sequence", "method", "status", "views", *NAMES)


def read(path):
    return json.loads(path.read_text())


def load_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def dump(path, rows, keys):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def params(row):
    if row.get("fx"):
        return [float(row.get(k) or 0.0) for k in NAMES]
    return []


def pad(values):
    if len(values) == 5:  # FOV
        return [*values[:4], 0, 0, 0, 0, 0, values[4]]
    if len(values) not in (6, 8, 9):
        raise ValueError("Unexpected camera parameters")
    return [*values, *([0.0] * (10 - len(values)))]


def collect_group(folder, group, old, outputs, refs):
    new = group in ("ath", "ch", "mono")
    if group == "extra":
        wrists = read(folder / "references.json")
    if new:
        if group == "mono":
            names = [f"sequence_{i:02d}" for i in range(1, 51, 2)]
        else:
            names = (
                (HERE / ("training.txt" if group == "ath" else "challenge.txt"))
                .read_text()
                .splitlines()
            )
    else:
        names = sorted(
            r["sequence"] for r in old if r["group"] == group and r["method"] == "bundle"
        )
        if len(names) != (13 if group == "extra" else 6):
            raise ValueError("Unexpected replay size")
    for name in names:
        key = dict(cohort=LABELS[group], sequence=name)
        src = folder / "inputs" / name
        paths = sorted(src.glob("*.png"))
        if len(paths) != 32:
            raise ValueError(f"Need 32 PNGs in {src}")
        h, w = cv.imread(str(paths[0]), 0).shape
        digest = hashlib.sha256()
        for p in paths:
            digest.update(p.read_bytes())
        ref = wrists[name] if group == "extra" else read(folder / "refs" / (name + ".json"))
        d = ref.get("distortion", [])
        if len(d) > 5 and any(d[5:]):
            raise ValueError("Unexpected rational distortion")
        v = ref["params"] if new else [ref[k] for k in NAMES[:4]] + d[:5]
        usable = not (group == "extra" and name == "RAD-wrist")
        refs.append(
            dict(
                **key,
                width=w,
                height=h,
                score_rays=int(usable),
                png_sha256=digest.hexdigest(),
                **dict(zip(NAMES, pad(v))),
            )
        )
        seen = set()

        def add(label, status, views, values):
            if label in seen:
                raise ValueError(f"Duplicate result {key} {label}")
            seen.add(label)
            outputs.append(
                dict(
                    **key,
                    method=label,
                    status=status,
                    views=views or "",
                    **dict(zip(NAMES, values or [])),
                )
            )

        def append_run(path, method):
            r = read(path)
            if len(r["frames"]) != 32 or r.get("projection", {}).get("reference") is not None:
                raise ValueError(f"Expected independent run {path}")
            if method in ("solve", "first") and bool(
                r["evidence"].get("center_prior_fraction")
            ) != (method == "solve"):
                raise ValueError(f"Different solver version at {path}")
            if r.get("params") is not None and (r["width"], r["height"]) != (w, h):
                raise ValueError("Resolution mismatch")
            add(method, r["status"], len(r.get("used_indices", [])), r.get("params"))

        if new:
            for directory, method in [
                ("guided", "first"),
                ("offset", "solve"),
                ("bundle", "bundle"),
            ]:
                append_run(folder / directory / (name + ".json"), method)
            controls = ["basic", "radial", "low", "open"]
            if group == "mono":
                controls.append("fov")
        else:
            for sub, method in [("ft1", "first"), ("ft2", "solve")]:
                append_run(folder.parent / sub / (name + ".json"), method)
            for r in old:
                if r["sequence"] == name and r["group"] == group and r["method"] in OLD:
                    add(OLD[r["method"]], r["status"], r["used"], params(r))
            controls = ["open", "open5"] if group == "euroc" else []
            if group == "extra":
                check = read(folder.parent / "gray" / (name + ".json"))
                original = read(folder.parent / "ft2" / (name + ".json"))
                if original["params"] != check["params"]:
                    raise ValueError(f"Primary changed {name}")
                other = check.get("quantization_check", {})
                add("gray7", other.get("status", "skipped"), None, other.get("params"))
        for ctl in controls:
            data = load_csv(folder / f"{ctl}-{name}.csv")
            if len(data) != (1 if ctl == "radial" else 2):
                raise ValueError(f"Missing control {name} {ctl}")
            for r in data:
                if r["sequence"] != name or (int(r["width"]), int(r["height"])) != (w, h):
                    raise ValueError("Input mismatch")
                add(
                    r["camera_model"],
                    r["status"],
                    r["registered"],
                    params(r) if r["status"] == "ok" else [],
                )
        if new:
            add(
                "size",
                "prior",
                None,
                [0.8 * max(w, h)] * 2 + [(w - 1) * 0.5, (h - 1) * 0.5, 0.0, 0.0],
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--groups", nargs="+", choices=LABELS, default=list(LABELS))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    old = load_csv(HERE.parent / "bundle" / "results.csv")
    results, refs = [], []
    for group in args.groups:
        folder = args.root / {"extra": "droid", "tumnew": "tum"}.get(group, group)
        collect_group(folder, group, old, results, refs)
    # Label-dependent comparator only. Never passed to an image method.
    for row in refs:
        if row["cohort"] not in ("ETH3D-train", "ETH3D-test", "MonoVO"):
            continue
        pool = [
            r
            for r in refs
            if r is not row and all(r[k] == row[k] for k in ("cohort", "width", "height"))
        ]
        values = np.median([[r[k] for k in NAMES] for r in pool], axis=0) if pool else []
        results.append(
            dict(
                cohort=row["cohort"],
                sequence=row["sequence"],
                method="other-labels",
                status="oracle" if pool else "insufficient",
                views="",
                **dict(zip(NAMES, values)),
            )
        )
    dump(
        args.out / "references.csv",
        refs,
        ("cohort", "sequence", "width", "height", "score_rays", "png_sha256", *NAMES),
    )
    dump(args.out / "fits.csv", results, COLUMNS)


if __name__ == "__main__":
    main()
