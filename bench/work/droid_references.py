"""Fetch DROID calibration metadata separately, after predictions have been recorded."""

import argparse
import json
import tempfile
from pathlib import Path

from droid_prepare import digest, episodes, fetch

TABLE = (
    "https://huggingface.co/KarlP/droid/resolve/"
    "bcb840c3b496533e0adf548a54b51f2f00057837/intrinsics.json"
)
SHA256 = "78c76755b075ae53e74a28c543bb1b185c50aa976458e95fbc9ba880a8cd2d51"


def load_table(local):
    if local is not None:
        if digest(local) != SHA256:
            raise ValueError("Wrong version of the DROID camera table")
        return json.loads(local.read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        path = fetch(TABLE, Path(tmp) / "intrinsics.json", SHA256)
        return json.loads(path.read_bytes())


def references(table):
    result = {}
    for item in episodes():
        uuid = item["uuid"]
        for role, camera in item["cameras"].items():
            serial = camera["serial"]
            src = table[uuid][serial]
            # The DROID file interleaves focal length and principal point by axis.
            fx, cx, fy, cy = src["cameraMatrix"]
            w, h = src["width"], src["height"]
            if (w, h) != (camera["width"], camera["height"]) or any(src["distCoeffs"]):
                raise ValueError(f"Reference image model mismatch for {uuid} {serial}")
            if not (fx > 0 and fy > 0 and 0 <= cx < w and 0 <= cy < h):
                raise ValueError(f"Invalid intrinsics for {uuid} {serial}")
            result[f"{item['lab']}-{role}"] = {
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
                "camera": role,
                "lab": item["lab"],
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("droid"))
    parser.add_argument(
        "--table", type=Path, help="Optional local copy of the pinned intrinsics.json"
    )
    args = parser.parse_args()
    data = references(load_table(args.table))
    args.root.mkdir(parents=True, exist_ok=True)
    output = args.root / "references.json"
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(f"Wrote {len(data)} references to {output}")


if __name__ == "__main__":
    main()
