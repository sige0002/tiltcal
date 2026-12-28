"""Extract the additional DROID wrist cohort, then fetch references in a separate step."""

import argparse
import csv
import json
from pathlib import Path

from droid_prepare import MANIFEST, digest, episodes, extract, video


def selected():
    original = episodes()
    second = json.loads(MANIFEST.with_name("droid_repeat.json").read_text(encoding="utf8"))
    items = json.loads(Path(__file__).with_name("droid_extra.json").read_text(encoding="utf8"))
    if len(items) != len(original) or {x["lab"] for x in items} != {x["lab"] for x in original}:
        raise ValueError("Expected one new episode per original lab")
    for sample in original + second:
        if any(
            item["uuid"] == sample["uuid"]
            or item["cameras"]["wrist"]["sha256"] == sample["cameras"]["wrist"]["sha256"]
            for item in items
        ):
            raise ValueError("One of the prior recordings occurs in this manifest")
    return items


def prepare(root, items):
    rows = []
    for item in items:
        print(item["lab"], flush=True)
        rows.extend(extract(root, item, "wrist"))
    with (root / "frames-extra.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["sequence", "split", "index", "filename", "sha256"])
        writer.writerows(rows)


def write_references(root, items, local):
    from droid_references import load_table

    table = load_table(local)
    refs = {}
    for item in items:
        camera = item["cameras"]["wrist"]
        serial, uuid = camera["serial"], item["uuid"]
        src = table[uuid][serial]
        fx, cx, fy, cy = src["cameraMatrix"]
        width, height = src["width"], src["height"]
        if (
            (width, height) != (camera["width"], camera["height"])
            or any(src["distCoeffs"])
            or not (fx > 0 and fy > 0 and 0 <= cx < width and 0 <= cy < height)
        ):
            raise ValueError(f"Unexpected camera model for {uuid} {serial}")
        refs[f"{item['lab']}-wrist"] = {
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "focal": (fx + fy) / 2,
            "width": width,
            "height": height,
            "distortion": src["distCoeffs"],
            "serial": serial,
            "uuid": uuid,
            "camera": "wrist",
            "lab": item["lab"],
        }
    output = root / "references.json"
    output.write_text(json.dumps(refs, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(f"Wrote {len(refs)} extra references to {output}")


def audit_stereo(root, items):
    # Post-selection check only. Never change the selected episode or its images.
    from droid_audit import stereo

    pinned = Path(__file__).with_name("droid_extra_stereo.csv")
    with pinned.open(newline="", encoding="utf8") as f:
        audit = {row["lab"]: row for row in csv.DictReader(f)}
    rows = []
    for item in items:
        lab = item["lab"]
        sha = audit[lab]["stereo_sha256"]
        item["cameras"]["wrist"]["stereo_sha256"] = sha
        mono = video(root, item, "wrist")
        result = stereo(item, "wrist", mono, root / "stereo" / lab)
        rows.append({"lab": lab, "stereo_sha256": sha, **result})
        print(lab, result["closest_stereo_view"], flush=True)
    output = root / "droid_extra_stereo.csv"
    with output.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=next(iter(audit.values())), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(
        row["closest_stereo_view"] != audit[row["lab"]]["closest_stereo_view"]
        or str(row.get("all_three_agree", "")) != audit[row["lab"]]["all_three_agree"]
        for row in rows
    ):
        raise ValueError("The orientation checks differ. Inspect the per-camera CSV.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "references", "stereo"))
    parser.add_argument("--root", type=Path, default=Path("droid-extra"))
    parser.add_argument("--table", type=Path, help="Optional copy of the pinned intrinsics.json")
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    items = selected()
    for item in items:
        path = root / "cache" / item["lab"] / "wrist.mp4"
        if path.exists() and digest(path) != item["cameras"]["wrist"]["sha256"]:
            raise ValueError("Keep these recordings separate from the original and repeat sets")
    if args.stage == "prepare":
        prepare(root, items)
    elif args.stage == "stereo":
        audit_stereo(root, items)
    else:
        write_references(root, items, args.table)


if __name__ == "__main__":
    main()
