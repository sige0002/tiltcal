"""Compare the product pipeline to the unchanged blind runs and score second takes."""

import argparse
import json
from pathlib import Path

from score import references, score
from secondary import save

from tiltcal.session import compare_repeat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("predictions", "droid", "tum", "repeat", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    table = references(args.droid, args.tum)
    repeat = json.loads((args.repeat / "references.json").read_text())
    rows = []
    for name, ref in sorted(table.items()):
        f = name + ".json"
        primary = json.loads((args.predictions / "release" / f).read_text())
        checks = [("release", primary, ref)]
        if "profile" not in ref:
            mp4 = json.loads((args.predictions / "video" / f).read_text())
            assert mp4["params"] == primary["params"], name
        if name.endswith("-wrist") or "profile" in ref:
            checks.append(
                (
                    "release-auto",
                    json.loads((args.predictions / "release-auto" / f).read_text()),
                    ref,
                )
            )
        if name.endswith("-wrist"):
            assert ref["serial"] == repeat[name]["serial"] and ref["uuid"] != repeat[name]["uuid"]
            checks.append(
                (
                    "release-second",
                    json.loads((args.repeat / "predictions/release" / f).read_text()),
                    repeat[name],
                )
            )
        for method, result, reference in checks:
            assert result.get("projection", {}).get("reference") is None
            row = score(name, method, result, reference)
            row.update(branch=result["geometry"], between_max_mm=None, both_unflagged=None)
            if method == "release-second":
                grid, warning = compare_repeat(primary, result)
                row.update(
                    between_max_mm=grid and grid["max_mm"],
                    both_unflagged=result["status"] == primary["status"] == "candidate",
                )
            rows.append(row)
    assert len(rows) == 75
    save(args.out, rows)


if __name__ == "__main__":
    main()
