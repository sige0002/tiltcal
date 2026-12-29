"""Check published denominators and paired results after an offline rescore."""

from collections import Counter

from collect import load_csv
from quantize import example, measure
from release import ROOT


def check_rounding():
    rows = load_csv(ROOT.parent / "quantize.csv")
    assert len({(r["source"], r["inside_only"], r["side"]) for r in rows}) == len(rows) == 32
    board = example()
    for row in rows:
        if row["source"] != "freiburg1_xyz" or row["side"] != "224":
            continue
        actual = measure(board, 224, bool(int(row["inside_only"])))
        for key, value in actual.items():
            if key.endswith(("_p50", "_p95")):
                assert abs(float(row[key]) - float(value)) < 2e-6, (key, row[key], value)
            else:
                assert row[key] == str(value), (key, row[key], value)
    assert sum(r["source"] == "freiburg1_xyz" and r["side"] == "224" for r in rows) == 2
    for view in board["views"]:
        view.pop("comparison", None)
    board.pop("paired")
    solo = measure(board, 224, False)
    assert "rounding_larger" not in solo and solo["points"] == 1560


def main():
    check_rounding()
    refs = load_csv(ROOT / "references.csv")
    assert len(refs) == 207 and sum(int(r["score_rays"]) for r in refs) == 206
    assert len({(r["cohort"], r["sequence"]) for r in refs}) == len(refs)
    fits = load_csv(ROOT / "fits.csv")
    counts = Counter(f["method"] for f in fits)
    assert counts["adaptive"] == 207 and counts["fisheye"] == 86
    assert counts["GeoCalib-shared"] == counts["AnyCalib-median"] == 207
    assert counts["fixed-start"] == counts["learned-start"] == 103
    assert len(load_csv(ROOT / "errors.csv")) == len(fits)
    for row in fits:
        if row["model"] == "kb4" and row["fx"] and row["method"] not in {"FISHR", "FISHR_BA"}:
            assert row["k3"] and row["k4"], (row["sequence"], row["method"])
    summary = {(r["cohort"], r["method"]): r for r in load_csv(ROOT / "summary.csv")}
    for cohort, method, within in (
        ("ETH3D-test", "adaptive", 17),
        ("ETH3D-test", "LOWG_BA", 15),
        ("MonoVO-even", "adaptive", 11),
        ("MonoVO-even", "FOV_BA", 8),
        ("DROID", "adaptive", 6),
        ("TUM", "adaptive", 1),
        ("TUM", "OPEN_BA", 3),
        ("TUM-VI-later", "fisheye", 0),
        ("TUM-VI-later", "FISH4_BA", 0),
    ):
        assert int(summary[cohort, method]["within_10"]) == within
    for r in load_csv(ROOT / "regions.csv"):
        if r["region"] != "all" or r["subset"] != "all":
            continue
        for who, prefix in (("mode", "mode"), ("comparison", "other")):
            s = summary[r["cohort"], r[who]]
            assert r["trials"] == s["ray_inputs"]
            for key in ("valid", "within_10"):
                assert r[prefix + "_" + key] == s[key]
        if r["mode"] == "adaptive":
            control = summary[r["cohort"], r["comparison"]]
            assert r["paired"] == control["paired"]
            assert r["mode_max_lower"] == control["adaptive_max_lower"]
    print(f"Checked {len(fits)} fits across {len(refs)} clips.")


if __name__ == "__main__":
    main()
