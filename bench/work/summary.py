"""Print results from the checked-in CSVs, including all negative controls and failures."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(name, count):
    with (HERE / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == count, name
    return rows


def med(seq):
    v = list(seq)
    return f"{median(v):.3f}" if v else "—"


def values(rows, key):
    return [float(r[key]) for r in rows if r[key]]


def line(method, rows):
    errors = values(rows, "error_pct")
    by_serial = defaultdict(list)
    for row in rows:
        if row["error_pct"]:
            by_serial[row["camera"]].append(float(row["error_pct"]))
    s = Counter(r["status"] for r in rows)
    track = values(rows, "reference_max_mm")
    print(
        f"{method:22s} {len(errors):2d}/{len(rows):2d} {med(errors):>9} {sum(x < 5 for x in errors):2d} "
        f"{s['candidate']:2d} {s['review']:2d} {med(median(g) for g in by_serial.values()):>9} "
        f"{med(values(rows, 'center_px')):>7} {med(track):>8} {len(track):2d} "
        f"{sum(r['ray_status'] == 'invalid' for r in rows):2d} "
        f"{sum(r['budget10'] == 'pass' for r in rows):2d}"
    )


def compare(a, b):
    def table(rows):
        return {r["sequence"]: float(r["error_pct"]) for r in rows if r["error_pct"]}

    x, y = table(a), table(b)
    keys = sorted(x.keys() & y.keys())
    print(
        f"paired with {b[0]['method']:<20} n={len(keys)}  "
        f"release wins={sum(x[k] < y[k] for k in keys)}  "
        f"medians={med(x[k] for k in keys)} / {med(y[k] for k in keys)}"
    )


def main():
    rows = read("results", 235) + read("release", 75) + read("auto", 18) + read("repeats", 13)
    seen = set()
    for row in rows:
        key = row["sequence"], row["method"]
        assert key not in seen
        seen.add(key)
        if row["f_px"]:
            delta = abs(float(row["f_px"]) / float(row["reference_f_px"]) - 1) * 100
            assert abs(delta - float(row["error_pct"])) < 1e-6
    test = [r for r in rows if r["split"] == "test"]
    for role, n in (("wrist", 12), ("handheld", 4)):
        print("\n", role)
        print(
            "method                   fit    med(%) <5 ok rv  by-camera  ctr_px   max_mm  n bad 10"
        )
        groups = defaultdict(list)
        for row in test:
            if row["role"] == role:
                groups[row["method"]].append(row)
        for method, group in sorted(groups.items()):
            assert len(group) == n
            line(method, group)
        for method in ("legacy", "colmap_1t_radial", "colmap_1t_pinhole", "family"):
            compare(groups["release"], groups[method])
        if role == "wrist":
            for key in ("second", "release-second"):
                group = groups[key]
                grid = values(group, "between_max_mm")
                print(
                    key,
                    "repeat XY n",
                    len(grid),
                    "median",
                    med(grid),
                    "min",
                    min(grid),
                    "both unflagged",
                    sum(r["both_unflagged"] == "True" for r in group),
                )
    for method in ("scene", "legacy", "video", "release"):
        external = [r for r in test if r["method"] == method and r["role"].startswith("ext")]
        assert len(external) == 24
        print(method, "fixed cameras", dict(Counter(r["status"] for r in external)))
    decode = read("decode", 39)
    print(
        "Decode",
        len(decode),
        "sources, worst color and gray differences",
        max(values(decode, "color_max")),
        max(values(decode, "gray_max")),
    )
    matched = read("ablation", 90)
    for condition in ("full", "crop"):
        for method in ("centered", "free", "select"):
            group = [r for r in matched if r["condition"] == condition and r["method"] == method]
            assert len(group) == 15
            e = values(group, "error_pct")
            distance = values(group, "reference_max_mm")
            for row in group:
                assert (
                    len(
                        {
                            r["matches"]
                            for r in matched
                            if r["camera"] == row["camera"] and r["condition"] == condition
                        }
                    )
                    == 1
                )
            print(
                "same tracks",
                condition,
                method,
                "median",
                med(e),
                "<5%",
                sum(x < 5 for x in e),
                "center px",
                med(values(group, "center_px")),
                "max mm",
                med(distance),
                "rays",
                len(distance),
            )
    crop = read("crops", 90)
    for condition in ("full", "crop"):
        for method in ("centered", "free", "select"):
            group = [r for r in crop if (r["condition"], r["method"]) == (condition, method)]
            assert len(group) == 15
            e = values(group, "error_pct")
            print(
                condition,
                method,
                "n",
                len(e),
                "median",
                med(e),
                "<5%",
                sum(x < 5 for x in e),
                "center px",
                med(values(group, "center_px")),
                "free center",
                sum("+center" in r["model"] for r in group),
                dict(Counter(r["status"] for r in group)),
            )


if __name__ == "__main__":
    main()
