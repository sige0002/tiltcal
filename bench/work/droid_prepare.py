"""Download the fixed DROID task videos and extract the 32-view benchmark inputs."""

import argparse
import csv
import hashlib
import json
import shutil
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import cv2
import numpy as np

MANIFEST = Path(__file__).with_name("droid_sequences.json")
BUCKET = "https://storage.googleapis.com/gresearch/"
ROLES = ("wrist", "ext1", "ext2")


def episodes(split="all"):
    data = json.loads(MANIFEST.read_text(encoding="utf8"))
    return [item for item in data if split == "all" or item["group"] == split]


def url(item, relative):
    folder = item["metadata"].rsplit("/", 1)[0]
    return BUCKET + quote(f"{folder}/{relative}")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(source, dest, sha256):
    """Verify the cached file or download a complete replacement."""
    if dest.is_file() and digest(dest) == sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(3):
        try:
            with urlopen(source, timeout=90) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            if digest(tmp) != sha256:
                raise ValueError(f"SHA-256 mismatch for {dest}")
            tmp.replace(dest)
            return dest
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))
        finally:
            tmp.unlink(missing_ok=True)


def video(root, item, role):
    camera = item["cameras"][role]
    return fetch(
        url(item, f"recordings/MP4/{camera['serial']}.mp4"),
        root / "cache" / item["lab"] / f"{role}.mp4",
        camera["sha256"],
    )


def extract(root, item, role):
    """Decode only forward. The container's playback clock is not used for sampling."""
    source = video(root, item, role)
    name = f"{item['lab']}-{role}"
    camera = item["cameras"][role]
    n = item["frames"]
    selected = set(np.rint(np.linspace(0, n - 1, 32)).astype(int))
    folder = root / "inputs" / name
    folder.mkdir(parents=True, exist_ok=True)
    expected = {f"{i:06}.png" for i in selected}
    if any(p.name not in expected for p in folder.iterdir()):
        raise ValueError(f"Unexpected files in {folder}. Choose a clean output directory.")
    rows = []
    cap = cv2.VideoCapture(str(source))
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        for i in range(n):
            if not cap.grab():
                raise ValueError(f"Video truncated at frame {i} of {source}")
            if i not in selected:
                continue
            ok, frame = cap.retrieve()
            if not ok or frame.shape[:2] != (camera["height"], camera["width"]):
                raise ValueError(
                    f"Unexpected frame dimensions or decode error at {source} frame {i}"
                )
            output = folder / f"{i:06}.png"
            if not cv2.imwrite(str(output), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Failed to save {output}")
            rows.append([name, item["group"], i, output.name, digest(output)])
        if cap.grab() or len(rows) != 32:
            raise ValueError(f"Unexpected frame count in {source}")
    finally:
        cap.release()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("droid"))
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all")
    parser.add_argument("--roles", choices=ROLES, nargs="+", default=ROLES)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    roles = list(dict.fromkeys(args.roles))
    samples = []
    for item in episodes(args.split):
        for role in roles:
            print(f"{item['lab']}-{role}", flush=True)
            samples.extend(extract(args.root, item, role))
    report = args.root / f"frames-{args.split}-{'-'.join(roles)}.csv"
    with report.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["sequence", "split", "index", "filename", "sha256"])
        writer.writerows(samples)


if __name__ == "__main__":
    main()
