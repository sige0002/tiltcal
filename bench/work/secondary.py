"""Additional geometry-choice and repeat-capture checks."""

import argparse
import csv
import json
from pathlib import Path

from score import references, score

from tiltcal.session import compare_repeat


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "droid", "tum", "repeat", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    table = references(args.droid, args.tum)
    repeat = json.loads((args.repeat / "references.json").read_text())
    auto = []
    pairs = []
    for name, ref in sorted(table.items()):
        if "profile" not in ref and ref["camera"] != "wrist":
            continue
        filename = name + ".json"
        result = json.loads((args.predictions / "auto" / filename).read_text())
        auto.append(score(name, "auto", result, ref) | {"branch": result["geometry"]})
        if "profile" in ref:
            continue
        assert ref["uuid"] != repeat[name]["uuid"] and ref["serial"] == repeat[name]["serial"]
        a = json.loads((args.predictions / "scene" / filename).read_text())
        b = json.loads((args.repeat / "predictions/scene" / filename).read_text())
        grid, warning = compare_repeat(a, b)
        row = score(name, "second", b, repeat[name])
        row["first_status"] = a["status"]
        row["first_error_pct"] = score(name, "scene", a, ref)["error_pct"]
        row["between_max_mm"] = grid and grid["max_mm"]
        row["between_p90_mm"] = grid and grid["p90_mm"]
        row["both_unflagged"] = a["status"] == b["status"] == "candidate"
        row["pair_warning"] = warning or ""
        pairs.append(row)
    assert len(auto) == 18 and len(pairs) == 13
    args.out.mkdir(exist_ok=True, parents=True)
    save(args.out / "auto.csv", auto)
    save(args.out / "repeats.csv", pairs)


if __name__ == "__main__":
    main()
