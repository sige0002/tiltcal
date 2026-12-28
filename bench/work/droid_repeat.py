"""Reproduce the second DROID wrist set without mixing the original videos or references."""

import argparse
import csv
import json
from pathlib import Path

from droid_prepare import digest, episodes, extract

REPEATS = Path(__file__).with_name("droid_repeat.json")


def selected():
    original = {item["lab"]: item for item in episodes()}
    repeats = json.loads(REPEATS.read_text(encoding="utf8"))
    if len(repeats) != len(original) or {item["lab"] for item in repeats} != set(original):
        raise ValueError("Expected one repeated sequence per original lab")
    for item in repeats:
        base = original[item["lab"]]
        camera, prior = item["cameras"]["wrist"], base["cameras"]["wrist"]
        if (
            item["original_uuid"] != base["uuid"]
            or item["uuid"] == base["uuid"]
            or item["group"] != base["group"]
            or not base["success_index"] < item["success_index"] < 100
            or any(camera[k] != prior[k] for k in ("serial", "width", "height"))
            or camera["sha256"] == prior["sha256"]
        ):
            raise ValueError(f"Inconsistent repeat manifest for {item['lab']}")
    return repeats


def prepare(root, repeats):
    rows = []
    for item in repeats:
        print(item["lab"], flush=True)
        rows.extend(extract(root, item, "wrist"))
    with (root / "frames-repeat.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["sequence", "original_split", "index", "filename", "sha256"])
        writer.writerows(rows)


def write_references(root, repeats, local):
    from droid_references import load_table

    table = load_table(local)
    refs = {}
    for item in repeats:
        camera = item["cameras"]["wrist"]
        serial, uuid = camera["serial"], item["uuid"]
        src = table[uuid][serial]
        fx, cx, fy, cy = src["cameraMatrix"]
        w, h = src["width"], src["height"]
        if (
            (w, h) != (camera["width"], camera["height"])
            or any(src["distCoeffs"])
            or not (fx > 0 and fy > 0 and 0 <= cx < w and 0 <= cy < h)
        ):
            raise ValueError(f"Unexpected reference model for {uuid} {serial}")
        refs[f"{item['lab']}-wrist"] = {
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "focal": (fx + fy) / 2,
            "width": w,
            "height": h,
            "distortion": src["distCoeffs"],
            "serial": serial,
            "uuid": uuid,
            "camera": "wrist",
            "lab": item["lab"],
        }
    output = root / "references.json"
    output.write_text(json.dumps(refs, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(f"Wrote {len(refs)} repeat references to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "references"))
    parser.add_argument("--root", type=Path, default=Path("droid-repeat"))
    parser.add_argument(
        "--table", type=Path, help="Optional local copy of the pinned intrinsics.json"
    )
    args = parser.parse_args()
    repeats = selected()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    # The original and repeat sets deliberately use the same camera names.
    for item in repeats:
        video = root / "cache" / item["lab"] / "wrist.mp4"
        if video.exists() and digest(video) != item["cameras"]["wrist"]["sha256"]:
            raise ValueError("Choose a separate root for the repeat set")
    if args.stage == "prepare":
        prepare(root, repeats)
    else:
        write_references(root, repeats, args.table)


if __name__ == "__main__":
    main()
