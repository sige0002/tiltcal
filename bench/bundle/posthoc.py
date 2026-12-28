"""Separate comparison to COLMAP using the same three focal initialization ratios."""

import argparse
from pathlib import Path

from evaluate import FRESH, WORK, references, rows, score, write
from summary import below, grouped, pairs, value


def evaluate_multistart(root, group):
    table = references(root, group)
    trials = grouped(
        [r for r in rows(WORK / "colmap_multistart_1t.csv") if r["dataset"] == group], "sequence"
    )
    assert set(trials) == set(table)
    for name, ref in sorted(table.items()):
        data = trials[name]
        assert [float(d["initial_factor"]) for d in data] == [0.45, 0.8, 1.4]

        def order(d):
            return (int(d["registered"]), int(d["points3d"])) if d["status"] == "ok" else (-1, -1)

        best = max(data, key=order)
        assert [d for d in data if d["selected"] == "1"] == [best]
        for index, d in enumerate(data + [best]):
            params = None
            if d["status"] == "ok":
                params = [float(d[k]) for k in ("fx", "fy", "cx", "cy")] + [0.0, 0.0]
            key = "multi" if index == 3 else "start " + d["initial_factor"]
            r = dict(
                status=d["status"],
                params=params,
                width=int(d["width"]),
                height=int(d["height"]),
                model_name=d["camera_model"],
                frames_used=d["registered"],
            )
            yield score(group, name, ref, key, r)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    base = list(rows(args.output.with_name("results.csv")))
    out = []
    for group in FRESH:
        data = list(evaluate_multistart(args.data, group))
        out += data
        target = [r for r in base if r["group"] == group and r["method"] == "bundle"]
        for method, records in grouped(data, "method").items():
            for record in records:
                for field in ("error_pct", "reference_max_mm"):
                    if record[field] is None:
                        record[field] = ""
            print(
                group,
                method,
                below(records, "error_pct", 5),
                value(records, "error_pct"),
                value(records, "reference_max_mm"),
                pairs(records, target, "error_pct"),
                pairs(records, target, "reference_max_mm"),
            )
    write(args.output, out)


if __name__ == "__main__":
    main()
