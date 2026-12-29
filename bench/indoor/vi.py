"""Prepare timestamp windows from unmodified TUM VI 512/16 EuRoC exports."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

BASE = "https://cvg.cit.tum.de/tumvi/exported/euroc/512_16"
CALIB = "https://cvg.cit.tum.de/_media/data/datasets/visual-inertial-dataset/pinhole-equi-512.zip"


def get(url, dest, download):
    if not dest.exists() and download:
        part = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        part.replace(dest)
    return dest


def extract(root, archive, name, reference):
    with tarfile.open(archive, "r:") as tar:
        for cam in ("cam0", "cam1"):
            paths = sorted(
                (int(Path(info.name).stem), info)
                for info in tar.getmembers()
                if f"/mav0/{cam}/data/" in info.name
                and info.name.endswith(".png")
                and info.isfile()
            )
            if len(paths) < 32:
                raise ValueError("Expected timestamped PNGs for both cameras")
            times = np.array([t for t, _ in paths], np.int64)
            times -= times[0]
            camera = reference[cam]
            if camera["distortion_model"] != "equidistant" or camera["resolution"] != [512, 512]:
                raise ValueError("Unexpected camera model")
            for percent in (25, 50, 75):
                label = f"{name}-{cam}-{percent}"
                d = root / "inputs" / label
                d.mkdir(exist_ok=True, parents=True)
                goals = times[-1] * percent / 100 + np.linspace(-6.0, 6.0, 32) * 1e9
                ids = np.argmin(np.abs(times[:, None] - goals[None, :]), axis=0)
                if len(np.unique(ids)) != 32:
                    raise ValueError("Repeated image")
                sha = hashlib.sha256()
                for j, i in enumerate(ids):
                    info = paths[i][1]
                    if info.size > 5242880:
                        raise ValueError("Unexpected PNG size")
                    raw = tar.extractfile(info).read()
                    im = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_UNCHANGED)
                    if im.dtype != np.uint16 or im.shape != (512, 512):
                        raise ValueError(info.name)
                    sha.update(raw)
                    if not cv.imwrite(str(d / f"{j:03d}.png"), (im >> 8).astype(np.uint8)):
                        raise ValueError("Cannot write images")
                data = dict(
                    label=label,
                    sha256=sha.hexdigest(),
                    timestamp_ns=[paths[i][0] for i in ids],
                    params=[*camera["intrinsics"], *camera["distortion_coeffs"]],
                )
                (root / "refs" / (label + ".json")).write_text(json.dumps(data, indent=2) + "\n")
                print(label, sha.hexdigest()[:12], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--download", action="store_true", help="Download about 5 GiB of data")
    p.add_argument(
        "--rooms",
        nargs="+",
        default=["room1", "room2", "room3"],
        choices=("room1", "room2", "room3", "room4", "room5", "room6"),
    )
    args = p.parse_args()
    root = args.root
    (root / "refs").mkdir(exist_ok=True, parents=True)
    path = get(CALIB, root / "reference.zip", args.download)
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "75a86682894465e1bdf17d922517c559cba5b516599bca5387146a4bf6a97135"
    ):
        raise ValueError("Reference archive changed")
    with zipfile.ZipFile(path) as data:
        ref = yaml.safe_load(data.read("pinhole-equi-512/camchain-imucam-imucalib.yaml"))
    for name in args.rooms:
        archive = get(f"{BASE}/dataset-{name}_512_16.tar", root / (name + ".tar"), args.download)
        extract(root, archive, name, ref)


if __name__ == "__main__":
    main()
