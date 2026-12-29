"""Collect or rescore the release, with paired comparisons on common valid rays."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from collect import HERE, NAMES, dump, load_csv, pad, read
from networks import validate
from run import STRESS
from score import med, score
from seed import GROUPS as SEEDED
from seed import MODES

ROOT = HERE / "release"
GROUPS = {
    "ETH3D-test": "ch",
    "MonoVO-even": "even",
    "DROID": "droid",
    "EuRoC": "euroc",
    "TUM": "tum",
    "ETH3D-train": "ath",
    "MonoVO": "mono",
    "TUM-VI": "vi",
    "TUM-VI-later": "later",
}
EXTRA = {
    "vi": ["FOV", "RELAX", "FISH", "FISH4"],
    "later": ["FOV", "RELAX", "FISH", "FISH4"],
    "even": ["FOV", "FULL", "RELAX", "FISH"],
    "mono": ["FULL", "RELAX", "FISH"],
    "euroc": ["FOV", "RELAX", "FISH"],
    "tum": ["OPEN", "OPEN5", "LOW"],
    "droid": ["OPEN", "OPEN5", "LOW"],
}
KEYS = ("cohort", "sequence", "method", "status", "views", "model", *NAMES, "k4")
REFERENCE = (
    "cohort",
    "sequence",
    "width",
    "height",
    "score_rays",
    "png_sha256",
    *NAMES,
    "k4",
    "model",
)


def references(root, groups):
    refs = load_csv(HERE / "references.csv")
    for group, label, rooms in (("vi", "TUM-VI", (1, 2, 3)), ("later", "TUM-VI-later", (4, 5, 6))):
        if group not in groups:
            continue
        for room in rooms:
            for cam in (0, 1):
                for percent in (25, 50, 75):
                    name = f"room{room}-cam{cam}-{percent}"
                    data = read(root / group / "refs" / (name + ".json"))
                    refs.append(
                        dict(
                            cohort=label,
                            sequence=name,
                            width=512,
                            height=512,
                            score_rays=1,
                            model="kb4",
                            png_sha256=digest(root / group / "inputs" / name),
                            **dict(
                                zip(
                                    ("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"), data["params"]
                                )
                            ),
                        )
                    )
    if "even" not in groups:
        return refs
    for n in range(2, 51, 2):
        name = f"sequence_{n:02d}"
        folder = root / "even"
        v = read(folder / "refs" / (name + ".json"))
        refs.append(
            dict(
                cohort="MonoVO-even",
                sequence=name,
                width=v["width"],
                height=v["height"],
                score_rays=1,
                png_sha256=digest(folder / "inputs" / name),
                **dict(zip(NAMES, pad(v["params"]))),
            )
        )
    return refs


def digest(path):
    frames = sorted(path.glob("*.png"))
    if len(frames) != 32:
        raise ValueError(path)
    sha = hashlib.sha256()
    for p in frames:
        sha.update(p.read_bytes())
    return sha.hexdigest()


def neural(rows, record, key, prefix="AnyCalib"):
    frames = record["frames"]
    if len(frames) != 32:
        raise ValueError("Missing network prediction")
    available = [v for v in frames if v]
    for name, v, count in [
        (prefix + "-first", frames[0], int(bool(frames[0]))),
        (prefix + "-median", np.median(available, 0).tolist() if available else [], len(available)),
    ]:
        model = "kb4" if record["family"] == "kb:4" else record["family"]
        values = {} if not v else dict(zip(("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"), v))
        rows.append(
            dict(
                **key,
                method=name,
                status="ok" if v else "absent",
                views=count,
                model=model,
                **values,
            )
        )


def collect(root, folder, groups, options):
    refs = references(root, groups)
    before = load_csv(HERE / "fits.csv")
    rows = []
    lens = []
    for ref in refs:
        cohort, name = ref["cohort"], ref["sequence"]
        group = GROUPS[cohort]
        if group not in groups:
            continue
        key = dict(cohort=cohort, sequence=name)
        src = root / group
        if ref["png_sha256"] != digest(src / "inputs" / name):
            raise ValueError(f"Input changed at {name}")
        for r in before:
            if r["cohort"] != cohort or r["sequence"] != name:
                continue
            method = r["method"]
            if method in ("first", "size", "gray7"):
                continue
            r["model"] = "fov" if float(r.get("omega") or 0) else "pinhole/radial"
            if method == "solve":
                r["method"] = "guided"
            rows.append(r)
        out = read(src / "adaptive" / (name + ".json"))
        if len(out["frames"]) != 32 or out.get("projection", {}).get("reference") is not None:
            raise ValueError(f"Unexpected inputs {name}")
        if out["params"] and (out["width"], out["height"]) != (
            int(ref["width"]),
            int(ref["height"]),
        ):
            raise ValueError("Unexpected resolution")
        result = out["params"]
        model = out["evidence"]["pipeline"]
        if result is not None and (len(result) == 5) != (model == "fov"):
            raise ValueError("Expected a matching lens model")
        rows.append(
            dict(
                **key,
                method="adaptive",
                model=model,
                status=out["status"],
                views=len(out.get("used_indices", [])),
                **(dict(zip(NAMES, pad(result))) if result else {}),
            )
        )
        facts = out["evidence"]
        lens.append(
            dict(
                **key,
                model=model,
                curvature=facts.get("initial_curvature", ""),
                gain=facts.get("curvature_gain", ""),
                status=out["status"],
                flags=" | ".join(out["flags"]),
            )
        )

        if "angular" in options and group in ("vi", "later", "even", "mono"):
            fish = read(src / "fisheye" / (name + ".json"))
            estimated = fish["params"]
            if len(fish["frames"]) != 32 or fish.get("projection", {}).get("reference") is not None:
                raise ValueError("Unexpected input to fisheye control")
            if estimated and (
                len(estimated) != 8
                or fish["distortion_model"] != "equidistant"
                or (fish["width"], fish["height"]) != (int(ref["width"]), int(ref["height"]))
            ):
                raise ValueError("Unexpected fisheye fit")
            rows.append(
                dict(
                    **key,
                    method="fisheye",
                    model="kb4",
                    status=fish["status"],
                    views=len(fish.get("used_indices", [])),
                    **dict(zip(("fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"), estimated or [])),
                )
            )
            lens[-1]["fisheye_flags"] = " | ".join(fish["flags"])

        if "seed" in options and group in SEEDED:
            for mode in MODES:
                hybrid = read(src / mode / (name + ".json"))
                if (
                    hybrid["frame_sha256_gray"] != out["frame_sha256_gray"]
                    or hybrid["evidence"]["pipeline"] != model
                    or hybrid.get("projection", {}).get("reference") is not None
                ):
                    raise ValueError("Seeded reconstruction changed the source or branch")
                ratio = hybrid["evidence"]["initial_focal_ratio"]
                if mode == "fixed-start":
                    expected = 0.53 if model == "fov" else 1.0
                else:
                    net = read(src / "neural" / (name + ".json"))
                    expected = np.median([v[:2] for v in net["frames"] if v], axis=0).mean() / max(
                        int(ref["width"]), int(ref["height"])
                    )
                if abs(expected - ratio) > 1e-11:
                    raise ValueError("Unexpected focal start")
                result = hybrid["params"]
                rows.append(
                    dict(
                        **key,
                        method=mode,
                        model=model,
                        status=hybrid["status"],
                        views=len(hybrid.get("used_indices", [])),
                        **(dict(zip(NAMES, pad(result))) if result else {}),
                    )
                )
                lens[-1][mode + "_ratio"] = ratio
                lens[-1][mode + "_flags"] = " | ".join(hybrid["flags"])

        def network(variant):
            return validate(read(src / variant / (name + ".json")), group, variant)

        if "shared" in options:
            shared = network("shared")
            family = "geo_" + shared["family"]
            v = shared["params"]
            rows.append(
                dict(
                    **key,
                    method="GeoCalib-shared",
                    model=family,
                    status="ok" if v else "absent",
                    views=32,
                    **dict(zip(NAMES, v or [])),
                )
            )
        if "specialist" in options:
            if group in ("even", "mono"):
                for variant in ("ucm-gen", "ucm-dist"):
                    neural(
                        rows,
                        network(variant),
                        key,
                        prefix="AnyCalib-" + variant,
                    )
            elif group in ("ch", "ath", "droid"):
                neural(rows, network("pinhole"), key, prefix="AnyCalib-pinhole")
        if "network" in options:
            neural(rows, network("neural"), key)
        variants = list(
            EXTRA.get(group, []) if "extra" in options else (["FOV"] if group == "even" else [])
        )
        if "stress" in options:
            variants.extend(STRESS.get(group, []))
        for variant in variants:
            data = load_csv(src / (variant.lower() + "-" + name + ".csv"))
            if [r["camera_model"] for r in data] != [variant, variant + "_BA"]:
                raise ValueError(data)
            for r in data:
                if r["sequence"] != name or any(
                    int(r[k]) != int(ref[k]) for k in ["width", "height"]
                ):
                    raise ValueError("Control input mismatch")
                if variant in ("FISH", "FISH4", "FISHG") and r["status"] == "ok":
                    if not r.get("k3") or not r.get("k4"):
                        raise ValueError(
                            f"Incomplete OPENCV_FISHEYE coefficients: {name} {variant}"
                        )
                model = {
                    "FISH4": "kb4",
                    "FISHR": "kb4",
                    "FISHG": "kb4",
                    "LOWG": "pinhole",
                    "FISH": "kb4",
                    "LOW": "pinhole",
                    "OPEN": "opencv",
                    "OPEN5": "opencv",
                }.get(variant, "fov")
                rows.append(
                    dict(
                        **key,
                        method=r["camera_model"],
                        model=model,
                        status=r["status"],
                        views=r["registered"],
                        **{k: r.get(k, "") for k in [*NAMES, "k4"]},
                    )
                )
    folder.mkdir(exist_ok=True, parents=True)
    dump(folder / "references.csv", [r for r in refs if GROUPS[r["cohort"]] in groups], REFERENCE)
    dump(folder / "fits.csv", rows, KEYS)
    dump(
        folder / "decisions.csv",
        lens,
        [
            "cohort",
            "sequence",
            "model",
            "curvature",
            "gain",
            "status",
            "flags",
            "fisheye_flags",
            *(mode + "_" + key for mode in MODES for key in ("ratio", "flags")),
        ],
    )


def tabulate(folder):
    refs = load_csv(folder / "references.csv")
    expected = {(r["cohort"], r["sequence"]): r for r in refs}
    if len(refs) != len(expected):
        raise ValueError("Repeated reference")
    merged = {}
    errors = []
    for r in load_csv(folder / "fits.csv"):
        cohort, name, method = r["cohort"], r["sequence"], r["method"]
        by_name = merged.setdefault((cohort, method), {})
        if name in by_name:
            raise ValueError("Repeated fit")
        ref = expected[cohort, name]
        v = {key: r[key] for key in KEYS[:6]}
        v.update(score_rays=int(ref["score_rays"]), **score(r, ref))
        by_name[name] = v
        errors.append(v)
    summary = []
    for (cohort, method), by in merged.items():
        target = merged[cohort, "adaptive"]
        if set(by) != {n for c, n in expected if c == cohort}:
            raise ValueError(f"Missing rows for {cohort} {method}")
        common = [(target[n], r) for n, r in by.items() if r["grid"] == target[n]["grid"] == "ok"]
        valid = [v for v in by.values() if v["grid"] == "ok"]
        f = [v["focal_error_pct"] for v in by.values() if "focal_error_pct" in v]
        approved = [v for v in by.values() if v["status"] == "candidate"]
        summary.append(
            dict(
                cohort=cohort,
                method=method,
                inputs=len(by),
                focal_returns=len(f),
                focal_below_5=sum(v < 5 for v in f),
                median_focal_pct=med(f),
                ray_inputs=sum(v["score_rays"] for v in by.values()),
                valid=len(valid),
                within_10=sum(v["maximum_mm"] <= 10 for v in valid),
                median_of_max_mm=med([v["maximum_mm"] for v in valid]),
                median_degrees=med([v["median_degrees"] for v in valid]),
                paired=len(common),
                adaptive_max_lower=sum(a["maximum_mm"] < b["maximum_mm"] for a, b in common),
                other_max_lower=sum(a["maximum_mm"] > b["maximum_mm"] for a, b in common),
                adaptive_angle_lower=sum(
                    a["median_degrees"] < b["median_degrees"] for a, b in common
                ),
                other_angle_lower=sum(a["median_degrees"] > b["median_degrees"] for a, b in common),
                candidate=len(approved)
                if method in ("adaptive", "guided", "bundle", "fisheye", *MODES)
                else "",
                candidate_valid=sum(r["grid"] == "ok" for r in approved) if approved else "",
                candidate_within_10=sum(r.get("maximum_mm", np.inf) <= 10 for r in approved)
                if approved
                else "",
            )
        )
    dump(
        folder / "errors.csv",
        errors,
        [
            *KEYS[:6],
            "score_rays",
            "grid",
            "focal_error_pct",
            "center_px",
            "median_mm",
            "maximum_mm",
            "median_degrees",
        ],
    )
    dump(folder / "summary.csv", summary, list(summary[0]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, help="recollect from external result trees")
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--groups", nargs="+", default=list(GROUPS.values()), choices=GROUPS.values())
    p.add_argument(
        "--add",
        nargs="*",
        default=["network", "extra", "shared", "specialist", "angular", "stress", "seed"],
        choices=["network", "extra", "shared", "specialist", "angular", "stress", "seed"],
    )
    args = p.parse_args()
    if args.root:
        collect(args.root, args.out, args.groups, args.add)
    tabulate(args.out)


if __name__ == "__main__":
    main()
