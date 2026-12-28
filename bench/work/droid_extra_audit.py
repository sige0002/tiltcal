"""Independently reconstruct the extra cohort from the DROID catalog and camera IDs."""

import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import urlopen

from droid_prepare import BUCKET, MANIFEST, episodes
from droid_references import load_table

HERE = Path(__file__).parent
CATALOG = "https://storage.googleapis.com/storage/v1/b/gresearch/o?"


def read(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=45) as response:
                return json.load(response)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


def listings(lab):
    """Wait for the 101st metadata path so the 100th episode is fully listed."""
    params = {
        "prefix": f"robotics/droid_raw/1.0.1/{lab}/success/",
        "maxResults": 1000,
        "fields": "nextPageToken,items(name,size)",
    }
    objects = {}
    while True:
        page = read(CATALOG + urlencode(params))
        objects.update((f["name"], int(f["size"])) for f in page.get("items", []))
        paths = [p for p in sorted(objects) if "/metadata_" in p and p.endswith(".json")]
        if len(paths) > 100 or not page.get("nextPageToken"):
            break
        params["pageToken"] = page["nextPageToken"]
    result = []
    for i, path in enumerate(paths[:100]):
        root = path.rsplit("/", 1)[0] + "/recordings/MP4/"
        videos = {
            name.removeprefix(root).removesuffix(".mp4"): size
            for name, size in objects.items()
            if name.startswith(root) and name.endswith(".mp4") and not name.endswith("-stereo.mp4")
        }
        result.append(
            {
                "lab": lab,
                "index": i,
                "uuid": Path(path).stem.removeprefix("metadata_"),
                "path": path,
                "videos": videos,
            }
        )
    return result


def metadata(row):
    doc = read(BUCKET + quote(row["path"]))
    if doc["uuid"] != row["uuid"]:
        raise ValueError(f"Episode ID mismatch at {row['path']}")
    return {
        "success": doc["success"],
        "wrist": str(doc["wrist_cam_serial"]),
        "metadata_path": str(doc.get("wrist_mp4_path", "")),
    }


def prior_sets():
    first = episodes()
    second = json.loads(MANIFEST.with_name("droid_repeat.json").read_text(encoding="utf8"))
    serials = {item["lab"]: item["cameras"]["wrist"]["serial"] for item in first}
    if any(serials[x["lab"]] != x["cameras"]["wrist"]["serial"] for x in second):
        raise ValueError("The original and repeat serials must match within each lab")
    return serials, {item["uuid"] for item in first + second}


def eligible_serials(table):
    # The published metadata contains some zero-filled placeholder entries.
    # Apply the same structural checks as the original reference reader.
    def usable(record):
        w, h = record["width"], record["height"]
        fx, cx, fy, cy = record["cameraMatrix"]
        return (
            w > 0
            and h > 0
            and fx > 0
            and fy > 0
            and 0 <= cx < w
            and 0 <= cy < h
            and not any(record["distCoeffs"])
        )

    return {
        uuid: {key for key, record in values.items() if usable(record)}
        for uuid, values in table.items()
    }


def choose(rows, prior, excluded, cameras, lookup=metadata):
    """Audit all ranks. The decision uses availability and identity only."""
    decisions = []
    for row in reversed(rows):
        uuid = row["uuid"]
        serial = ""
        if uuid in excluded:
            state = "previous"
        elif uuid not in cameras:
            state = "no_usable_camera_record"
        elif not row["videos"]:
            state = "no_video"
        else:
            doc = lookup(row)
            serial = doc["wrist"]
            if not doc["success"]:
                state = "not_successful"
            elif serial not in cameras[uuid]:
                state = "no_usable_camera_record"
            elif not row["videos"].get(serial) or not doc["metadata_path"].endswith(
                f"recordings/MP4/{serial}.mp4"
            ):
                state = "no_video"
            else:
                state = "different" if serial != prior else "same"
        decisions.append({**row, "serial": serial, "status": state})
    preferred = [r for r in decisions if r["status"] == "different"]
    fallback = [r for r in decisions if r["status"] == "same"]
    if not (preferred or fallback):
        raise ValueError("No eligible wrist video")
    winner = (preferred or fallback)[0]
    states = [r["status"] for r in decisions]
    audit = {
        "lab": winner["lab"],
        "catalog_count": len(rows),
        **{
            key: states.count(key)
            for key in (
                "previous",
                "no_usable_camera_record",
                "no_video",
                "not_successful",
                "different",
                "same",
            )
        },
        "chosen_index": winner["index"],
        "prior_serial": prior,
        "chosen_serial": winner["serial"],
        "rule": winner["status"],
        "audit_sha256": hashlib.sha256(
            json.dumps(
                [[r["index"], r["path"], r["serial"], r["status"]] for r in decisions],
                separators=(",", ":"),
            ).encode()
        ).hexdigest(),
    }
    return winner, audit, decisions


def write_rows(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("droid-extra"))
    parser.add_argument("--table", type=Path, help="Optional pinned intrinsics.json")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    prior, excluded = prior_sets()
    # Keep only availability flags, then discard all intrinsic values before ranking.
    cameras = eligible_serials(load_table(args.table))
    items = json.loads((HERE / "droid_extra.json").read_text(encoding="utf8"))
    expected = {item["lab"]: item for item in items}
    records, details = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for lab, serial in prior.items():
            candidates = listings(lab)
            todo = [
                r
                for r in reversed(candidates)
                if r["uuid"] in cameras and r["videos"] and r["uuid"] not in excluded
            ]
            docs = dict(zip((r["uuid"] for r in todo), pool.map(metadata, todo)))
            winner, audit, rows = choose(
                candidates,
                serial,
                excluded,
                cameras,
                lambda row, docs=docs: docs[row["uuid"]],
            )
            item = expected[lab]
            if (
                winner["index"] != item["success_index"]
                or winner["uuid"] != item["uuid"]
                or winner["path"] != item["metadata"]
                or winner["serial"] != item["cameras"]["wrist"]["serial"]
            ):
                raise ValueError(f"Current catalog selection differs from pinned episode for {lab}")
            records.append(audit)
            details.extend(
                {key: r[key] for key in ("lab", "index", "path", "serial", "status")} for r in rows
            )
            print(f"{lab} rank {winner['index']} matched", flush=True)
    output = args.root / "droid_extra_audit.csv"
    write_rows(output, records)
    write_rows(args.root / "droid_extra_details.csv", details)
    if output.read_bytes() != (HERE / output.name).read_bytes():
        raise ValueError("Catalog decisions changed. Inspect the audit CSVs.")
    print("All lab decisions verified")


if __name__ == "__main__":
    main()
