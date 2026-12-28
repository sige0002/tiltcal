"""Prepare six monocular inputs from three ETH EuRoC MAV recordings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import struct
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import yaml
from euroc_download import download_member

HERE = Path(__file__).resolve().parent
DATASET = "https://doi.org/10.3929/ethz-b-000690084"
CAMERAS = ("cam0", "cam1")


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def member(archive, key, max_size=4_000_000):
    info = archive.getinfo(key)
    if not 0 < info.file_size <= max_size or info.is_dir():
        raise ValueError(f"Unexpected ZIP member {key}")
    return archive.read(info)


def camera_metadata(archive, folder):
    key = f"{folder}/sensor.yaml"
    raw = member(archive, key, 65_536)
    calibration = yaml.safe_load(raw)
    if (
        calibration["sensor_type"] != "camera"
        or calibration["camera_model"] != "pinhole"
        or calibration["distortion_model"] != "radial-tangential"
        or calibration["resolution"] != [752, 480]
    ):
        raise ValueError(f"Unexpected calibration format in {key}")
    fx, fy, cx, cy = map(float, calibration["intrinsics"])
    distortion = list(map(float, calibration["distortion_coefficients"]))
    if len(distortion) != 4 or not np.isfinite([fx, fy, cx, cy, *distortion]).all():
        raise ValueError(f"Invalid camera parameters in {key}")
    width, height = calibration["resolution"]
    return {
        "sensor": "Aptina MT9V034",
        "sensor_file": key,
        "sensor_sha256": hashlib.sha256(raw).hexdigest(),
        "width": width,
        "height": height,
        "camera_model": "pinhole",
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "distortion_model": "radtan",
        "distortion_order": ["k1", "k2", "p1", "p2"],
        "distortion": distortion,
        "undistorted_by_publisher": False,
    }


def read_index(archive, folder):
    data = member(archive, f"{folder}/data.csv").decode("ascii")
    rows = []
    for row in csv.reader(data.splitlines()):
        if not row or row[0].startswith("#"):
            continue
        timestamp, name = row
        if not re.fullmatch(r"\d{19}", timestamp) or name != f"{timestamp}.png":
            raise ValueError("Unexpected camera CSV entry")
        if rows and timestamp <= rows[-1]:
            raise ValueError("Camera timestamps must increase")
        rows.append(timestamp)
    prefix = f"{folder}/data/"
    files = [p for p in archive.namelist() if p.startswith(prefix) and p.endswith(".png")]
    if len(rows) < 32 or sorted(files) != [f"{prefix}{t}.png" for t in rows]:
        raise ValueError(f"Missing, duplicated or unindexed PNGs in {folder}")
    return rows


def sample(archive, folder, images):
    stamps = read_index(archive, folder)
    indices = np.rint(np.linspace(0, len(stamps) - 1, 32)).astype(int).tolist()
    frames = []
    for i, index in enumerate(indices):
        stamp = stamps[index]
        png = member(archive, f"{folder}/data/{stamp}.png")
        if png[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">4sIIBB", png[12:26]) != (
            b"IHDR",
            752,
            480,
            8,
            0,
        ):
            raise ValueError("Expected original 752 by 480, 8-bit grayscale PNG")
        name = f"{i:03d}.png"
        (images / name).write_bytes(png)
        frames.append(
            {
                "file": name,
                "frame_index": index,
                "timestamp_ns": stamp,
                "timestamp_s": f"{stamp[:-9]}.{stamp[-9:]}",
                "sha256": hashlib.sha256(png).hexdigest(),
            }
        )
    return len(stamps), frames


def install(cache, images, meta):
    clip = meta["sequence"]
    target = cache / "inputs" / clip
    ref = cache / "refs" / f"{clip}.json"
    encoded = json.dumps(meta, indent=2, allow_nan=False) + "\n"
    if ref.exists() and ref.read_text() != encoded:
        raise ValueError(f"Refusing to overwrite different reference {ref}")
    if target.exists():
        expected = {frame["file"]: frame["sha256"] for frame in meta["frames"]}
        if {p.name for p in target.iterdir()} != set(expected):
            raise ValueError(f"Unexpected contents of {target}")
        for name, digest in expected.items():
            if checksum(target / name) != digest:
                raise ValueError(f"Modified input {target / name}")
    else:
        images.rename(target)
    if not ref.exists():
        ref.write_text(encoded)
    print(f"Verified {clip} with 32 of {meta['source_frames']} frames", flush=True)


def prepare(cache, sequence, source, download):
    for folder in ("archives", "inputs", "refs"):
        (cache / folder).mkdir(parents=True, exist_ok=True)
    archive = cache / "archives" / f"{sequence}.zip"
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        if not archive.exists() and not download:
            raise FileNotFoundError(f"Provide {archive} or use --download for non-commercial use")
        local = archive if archive.exists() else Path(tmp) / archive.name
        if local != archive:
            print(f"Downloading {sequence} from ETH Research Collection", flush=True)
            download_member(source, local)
        if checksum(local) != source["sha256"]:
            raise ValueError(f"Unexpected SHA-256 for {local}")
        if local != archive:
            local.rename(archive)
        with zipfile.ZipFile(archive) as data:
            for camera in CAMERAS:
                folder = f"mav0/{camera}"
                images = Path(tmp) / camera
                images.mkdir()
                count, frames = sample(data, folder, images)
                meta = {
                    "sequence": f"{sequence}-{camera}",
                    "recording": sequence,
                    "split": "test",
                    "profile": f"euroc-{camera}",
                    "camera": camera,
                    **camera_metadata(data, folder),
                    "reference_url": DATASET,
                    "archive_url": source["url"],
                    "archive_member": source["member"],
                    "archive_sha256": source["sha256"],
                    "source_frames": count,
                    "frames": frames,
                }
                install(cache, images, meta)


def main():
    sources = json.loads((HERE / "sources.json").read_text())
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--sequence", choices=sources, action="append")
    cli.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing sequence ZIPs for non-commercial use under ETH's dataset terms",
    )
    args = cli.parse_args()
    for sequence in args.sequence or sources:
        prepare(args.cache, sequence, sources[sequence], args.download)


if __name__ == "__main__":
    main()
