"""Tabulate optional grayscale warnings and the three pre-selection focal solutions."""

import argparse
from pathlib import Path

from evaluate import SETS, read, write

from tiltcal.stream import _probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checked", type=Path, help="Optional folders of CLI --check-gray results")
    args = parser.parse_args()
    table = []
    for group in SETS:
        files = sorted((args.predictions / group / "bundle").glob("*.json"))
        assert len(files) == SETS[group]
        for p in files:
            r = read(p)
            starts = r["evidence"].get("starts", [])
            row = dict(group=group, sequence=p.stem, status=r["status"])
            for i, fraction in enumerate((0.45, 0.8, 1.4)):
                trace = starts[i] if starts else {}
                if trace:
                    assert trace["initial_f_over_long_edge"] == fraction
                row[f"f_{fraction}_over_edge"] = trace.get("fitted_f_over_long_edge")
                row[f"support_{fraction}"] = trace.get("support")
            row.update(video_identical="", gray7_status="", gray7_change_pct="", optional_status="")
            if group == "extra":
                v = read(p.parent.parent / "video" / p.name)
                gray = read(p.parent.parent / "gray7" / p.name)
                row["video_identical"] = r["params"] == v["params"] and r["status"] == v["status"]
                row["gray7_status"] = gray["status"]
                if r["params"]:
                    _probe(r, gray)
                    row["gray7_change_pct"] = r["quantization_check"].get("focal_change_pct")
                    if r["flags"]:
                        r["status"] = "review"
                row["optional_status"] = r["status"]
                if args.checked:
                    camera = args.checked / p.stem / "cam-01"
                    checked = read(camera / "result.json")
                    assert checked["status"] == r["status"] and checked["params"] == r["params"]
                    assert (camera / "candidate.yaml").is_file() == (r["status"] == "candidate")
            table.append(row)
    write(args.output, table)


if __name__ == "__main__":
    main()
