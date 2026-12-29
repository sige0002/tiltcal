"""Build a standalone paired comparison page using the released camera parameters."""

import argparse
import json
from pathlib import Path

import numpy as np
from collect import HERE, load_csv
from release import ROOT
from score import model_rays, score


def tables(root):
    groups = {}
    reference = {}
    for r in load_csv(root / "references.csv"):
        group, name = r["cohort"], r["sequence"]
        reference[group, name] = r
        groups.setdefault(group, {})[name] = dict(
            size=[int(r["width"]), int(r["height"])],
            rays=bool(int(r["score_rays"])),
            fx=float(r["fx"]),
            fits={},
        )
    for row in load_csv(root / "decisions.csv"):
        record = groups[row["cohort"]][row["sequence"]]
        record["flags"] = row["flags"]
        record["fishFlags"] = row.get("fisheye_flags", "")
    for fit in load_csv(root / "fits.csv"):
        group, name = fit["cohort"], fit["sequence"]
        rec = groups[group][name]
        ref = reference[group, name]
        metrics = score(fit, ref)
        payload = dict(
            state=fit["status"],
            family=fit["model"],
            valid=metrics["grid"],
            deg=metrics.get("median_degrees"),
            focal=metrics.get("focal_error_pct"),
        )
        if metrics["grid"] == "ok":
            size = rec["size"]
            diff = model_rays(fit, size) - model_rays(ref, size)
            dist = (np.linalg.norm(diff, axis=1) * 500).round(7)
            if len(dist) != 63 or abs(dist.max() - metrics["maximum_mm"]) > 1e-6:
                raise ValueError("Explorer score mismatch")
            payload["mm"] = dist.tolist()
        rec["fits"][fit["method"]] = payload
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=HERE.parents[1] / "docs" / "compare.html")
    args = p.parse_args()
    raw = json.dumps(tables(args.root), separators=(",", ":"), allow_nan=False)
    template = (HERE / "explorer.html").read_text(encoding="utf-8")
    args.out.write_text(
        template.replace("__TABLES__", raw.replace("<", r"\u003c")), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
