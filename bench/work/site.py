"""Create an offline viewer with diagnostics and separate, post-fit reference scores."""

import argparse
import json
from pathlib import Path

from score import SKIP_CENTER, reference_info, references

from tiltcal.diagnostics import check_projection
from tiltcal.session import compare_repeat, html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("predictions", "droid", "tum", "repeat", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    table = references(args.droid, args.tum)
    repeats = json.loads((args.repeat / "references.json").read_text())
    session = {"schema": "tiltcal.session.v1", "cameras": []}
    # Put a false reassurance example first, then list complete camera groups.
    order = ["freiburg3_sitting_halfsphere"]
    order += sorted(
        [key for key in table if key not in order],
        key=lambda key: (key.split("-")[0], 0 if key.endswith("wrist") else 1, key),
    )
    for name in order:
        filename = name + ".json"
        inputs = [(args.predictions / "release" / filename, table[name])]
        if name.endswith("-wrist"):
            inputs.append((args.repeat / "predictions/release" / filename, repeats[name]))
        data = [json.loads(path.read_text()) for path, _ in inputs]
        dataset = "TUM" if name.startswith("freiburg") else "DROID"
        prefix = "Development" if name.startswith(("AUTOLab-", "freiburg1_")) else "Evaluation"
        if len(data) == 2:
            grid, _ = compare_repeat(*data)
            if grid:
                for i, result in enumerate(data):
                    result["projection"]["repeat"] = grid
                    result["repeat_name"] = name + (" · first" if i else " · second")
        for i, ((_, ref), result) in enumerate(zip(inputs, data)):
            label = dataset + " / " + name + (" · second" if i else "")
            benchmark = ""
            if result["params"]:
                error = 100 * abs(sum(result["params"][:2]) / (ref["fx"] + ref["fy"]) - 1)
                benchmark = f"Scored after fitting · focal difference {error:.2f}%"
                if name in SKIP_CENTER:
                    benchmark += " · orientation unresolved, reference rays omitted"
                else:
                    review, _ = check_projection(result, reference=reference_info(ref))
                    result["projection"]["reference"] = review["reference"]
                    if review["reference"]:
                        benchmark += f" · max reference difference {review['reference']['max_mm']:.2f} mm at Z = 500 mm"
                benchmark += " · original decision shown"
            session["cameras"].append(
                dict(name=label, note=prefix, result=result, benchmark=benchmark)
            )
    assert len(session["cameras"]) == 57
    args.out.write_text(html(session), encoding="utf-8")


if __name__ == "__main__":
    main()
