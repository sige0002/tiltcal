"""Side-by-side summaries for all precomputed lens fits and exploratory regions."""

import argparse

import numpy as np
from collect import dump
from explorer import tables
from release import ROOT


def compare(cohort, subset, recordings):
    center = np.zeros((7, 9), bool)
    center[2:5, 2:7] = True
    queries = (("all", np.ones(63, bool)), ("center", center.ravel()), ("outer", ~center.ravel()))
    targets = [r["fits"] for r in recordings if r["rays"]]
    for region, mask in queries:
        scores = {}
        for method in targets[0]:
            scores[method] = np.array(
                [
                    np.max(np.asarray(r[method]["mm"])[mask]) if "mm" in r[method] else np.inf
                    for r in targets
                ]
            )
        for mode in ("adaptive", "fisheye"):
            if mode not in scores:
                continue
            a = scores[mode]
            fa = np.isfinite(a)
            for method, b in scores.items():
                if method == mode:
                    continue
                fb = np.isfinite(b)
                both = fa & fb
                common = [
                    (r[mode]["deg"], r[method]["deg"])
                    for r, yes in zip(targets, both, strict=True)
                    if yes
                ]
                yield dict(
                    cohort=cohort,
                    subset=subset,
                    region=region,
                    mode=mode,
                    comparison=method,
                    trials=len(a),
                    mode_valid=fa.sum(),
                    other_valid=fb.sum(),
                    paired=both.sum(),
                    mode_within_10=(a <= 10).sum(),
                    other_within_10=(b <= 10).sum(),
                    mode_median_max=round(float(np.median(a[fa])), 5) if fa.any() else "",
                    other_median_max=round(float(np.median(b[fb])), 5) if fb.any() else "",
                    mode_max_lower=((a < b) & both).sum(),
                    other_max_lower=((b < a) & both).sum(),
                    mode_angle_lower_full=sum(x < y for x, y in common),
                    other_angle_lower_full=sum(x > y for x, y in common),
                )


def main():
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    rows = []
    for group, table in tables(args.root).items():
        rows.extend(compare(group, "all", table.values()))
        if group in ("MonoVO-even", "MonoVO"):
            for name, wide in [("98deg", False), ("148deg", True)]:
                records = [r for r in table.values() if (r["fx"] < 500) == wide]
                rows.extend(compare(group, name, records))
        if group.startswith("TUM-VI"):
            for camera in ("cam0", "cam1"):
                records = [v for name, v in table.items() if camera in name]
                rows.extend(compare(group, camera, records))
    dump(args.root / "regions.csv", rows, list(rows[0]))


if __name__ == "__main__":
    main()
