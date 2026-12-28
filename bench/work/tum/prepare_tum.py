"""Prepare 32 original RGB PNGs per TUM RGB-D sequence, with references kept separate."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import tarfile
import tempfile
import urllib.request
from decimal import Decimal
from pathlib import Path

BASE = "https://cvg.cit.tum.de/rgbd/dataset"
REFERENCE = "https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats"
DIGESTS = {
    "freiburg1_desk": "e983d6830916e66dc4a46a71368046b149b283de87769690e7aa4e0b9483530c",
    "freiburg2_desk": "1a0756d72510a26e26e2a02bf0b6c69c2796619fca531e176fc2e5110173807c",
    "freiburg2_desk_with_person": "47efc3c36d7a58575a7f7eee79092dfecd4d6b422e9e88f91d3e1d51d35f00fa",
    "freiburg3_long_office_household": "c7cd8e1afb87c80e5744a356214819b110fa09b4744fa4ba0cc2382f9ba59e9c",
    "freiburg3_sitting_halfsphere": "ba9f0fab0d07e22f04fbfae16eb4e3fb44088a32c920ad36c782b5024ed4b767",
}
# Separate group of six recordings. Keep the original default selection.
EXTRA_DIGESTS = {
    "freiburg1_room": "5ace47a1d2e53696bc939a84999293a04a7226958e848a609666691fd3cc38da",
    "freiburg1_xyz": "a0236d97b8c30cd93b653656d2b6c293ff7c982a4130ef2a1a8beecdb124ef98",
    "freiburg2_xyz": "a4903027a7fe6bc6573a1ce96a8afa5689f15d74f4a3f0627e91b5799f62e40b",
    "freiburg2_pioneer_360": "35bd9d764e29a52a90c166ae93fe648a1c540f636c5f690d87aca5f884e2c8ce",
    "freiburg3_sitting_rpy": "2ac397fff9e21cbfad707d549bc07b83d27fe02f59f3678072e9a7bba684a67e",
    "freiburg3_walking_xyz": "1459e9488ac0e61a2ec80dfbc35cfb77942f6d8eabded1c8d26a70be650d0e1d",
}
ALL_DIGESTS = {**DIGESTS, **EXTRA_DIGESTS}
# Color camera table, with distortion ordered as k1, k2, p1, p2, k3.
RGB = {
    "freiburg1": (
        "Kinect",
        [517.3, 516.5, 318.6, 255.3],
        [0.2624, -0.9531, -0.0054, 0.0026, 1.1633],
    ),
    "freiburg2": (
        "Kinect",
        [520.9, 521.0, 325.1, 249.7],
        [0.2312, -0.7849, -0.0033, -0.0001, 0.9172],
    ),
    "freiburg3": ("ASUS Xtion", [535.4, 539.2, 320.1, 247.6], [0.0] * 5),
}


# TUM attaches a full-precision calibration archive to each table row.
FULL = {
    "freiburg1": {
        "calibration_url": "https://cvg.cit.tum.de/_media/data/datasets/rgbd-dataset/file_formats/fr1_rgb_calibration.tgz",
        "calibration_sha256": "708518afb94b0e30664129dd05830502e2eb706baca0bb851e35102137c8c1ce",
        "source_field": "ost.txt / camera matrix",
        "fx": 517.306408,
        "fy": 516.469215,
        "cx": 318.64304,
        "cy": 255.313989,
        "distortion": [0.262383, -0.953104, -0.005358, 0.002628, 1.163314],
    },
    "freiburg2": {
        "calibration_url": "https://cvg.cit.tum.de/_media/data/datasets/rgbd-dataset/file_formats/fr2_rgb_calibration.tgz",
        "calibration_sha256": "5fe7474cbc869fffcba749ca12a14da015f52d3abdb52534986e304cb33e1f81",
        "source_field": "ost.txt / camera matrix",
        "fx": 520.90862,
        "fy": 521.007327,
        "cx": 325.141442,
        "cy": 249.701764,
        "distortion": [0.231222, -0.784899, -0.003257, -0.000105, 0.917205],
    },
    "freiburg3": {
        "calibration_url": "https://cvg.cit.tum.de/_media/data/datasets/rgbd-dataset/file_formats/fr3_rgb_calibration.tgz",
        "calibration_sha256": "ba033384d25139a97214ecbf710830400c86277582780f1073e3ea1065027e4c",
        "source_field": "ost.txt / projection",
        "fx": 535.433105,
        "fy": 539.212524,
        "cx": 320.106653,
        "cy": 247.632132,
        "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
    },
}


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(path, sequence):
    if checksum(path) != ALL_DIGESTS[sequence]:
        raise ValueError(f"Unexpected SHA-256 for {path}")


def select_rows(text):
    rows = []
    for line in text.splitlines():
        if line and not line.startswith("#"):
            time, relative = line.split()
            if not re.fullmatch(r"\d+\.\d+", time) or relative != f"rgb/{time}.png":
                raise ValueError(f"Unexpected RGB index row {line}")
            if rows and Decimal(time) <= Decimal(rows[-1][0]):
                raise ValueError("Expected increasing timestamps")
            rows.append((time, relative))
    if len(rows) < 32:
        raise ValueError("Need at least 32 RGB frames")
    return rows, [(i * (len(rows) - 1) + 15) // 31 for i in range(32)]


def extract(archive, sequence, staging):
    root = f"rgbd_dataset_{sequence}"
    with tarfile.open(archive, "r:gz") as source:
        index = source.getmember(f"{root}/rgb.txt")
        if not index.isfile() or not 0 < index.size <= 4_000_000:
            raise ValueError("Unexpected RGB index")
        with source.extractfile(index) as stream:
            rows, indices = select_rows(stream.read().decode("ascii"))
        selected = []
        for i, number in enumerate(indices):
            stamp, relative = rows[number]
            entry = source.getmember(f"{root}/{relative}")
            if not entry.isfile() or not 0 < entry.size <= 4_000_000:
                raise ValueError("Unexpected PNG member")
            selected.append((entry, i, number, stamp))
        manifest = []
        # Traverse the compressed source in offset order to avoid repeated rewinds.
        for entry, i, number, stamp in sorted(selected, key=lambda row: row[0].offset):
            with source.extractfile(entry) as stream:
                data = stream.read()
            if data[:8] != b"\x89PNG\r\n\x1a\n" or struct.unpack(">II", data[16:24]) != (640, 480):
                raise ValueError("Expected a 640 by 480 PNG")
            name = f"{i:03d}.png"
            (staging / name).write_bytes(data)
            manifest.append(
                {
                    "file": name,
                    "frame_index": number,
                    "timestamp_s": stamp,
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
    return len(rows), sorted(manifest, key=lambda row: row["file"])


def prepare(cache, sequence, download):
    profile = sequence.split("_")[0]
    filename = f"rgbd_dataset_{sequence}.tgz"
    archive = cache / "archives" / filename
    target = cache / "inputs" / sequence
    reference = cache / "refs" / f"{sequence}.json"
    url = f"{BASE}/{profile}/{filename}"
    for path in (archive.parent, target.parent, reference.parent):
        path.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        if archive.exists():
            verify(archive, sequence)
        elif download:
            staged = Path(tmp) / filename
            with urllib.request.urlopen(url, timeout=120) as src, staged.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            verify(staged, sequence)
            staged.rename(archive)
        else:
            raise FileNotFoundError(f"Provide {archive} or use --download")
        images = Path(tmp) / "images"
        images.mkdir()
        count, manifest = extract(archive, sequence, images)
        sensor, intrinsics, distortion = RGB[profile]
        fx, fy, cx, cy = intrinsics
        meta = {
            "sequence": sequence,
            "split": "development" if sequence == "freiburg1_desk" else "test",
            "profile": profile,
            "sensor": sensor,
            "width": 640,
            "height": 480,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
            "distortion": distortion,
            "undistorted_by_publisher": profile == "freiburg3",
            "full_precision": FULL[profile],
            "reference_url": REFERENCE,
            "archive_url": url,
            "archive_sha256": ALL_DIGESTS[sequence],
            "rgb_frames": count,
            "frames": manifest,
        }
        encoded = json.dumps(meta, indent=2) + "\n"
        if reference.exists() and reference.read_text() != encoded:
            raise ValueError(f"Refusing to overwrite different metadata in {reference}")
        if target.exists():
            if sorted(p.name for p in target.iterdir()) != [row["file"] for row in manifest]:
                raise ValueError(f"Unexpected directory contents in {target}")
            for row in manifest:
                if checksum(target / row["file"]) != row["sha256"]:
                    raise ValueError(f"Modified input in {target}")
        else:
            images.rename(target)
        if not reference.exists():
            reference.write_text(encoded)
    print(f"Verified {sequence} with 32 of {count} RGB frames", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--download", action="store_true")
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--sequence", choices=ALL_DIGESTS, action="append")
    group.add_argument("--extra", action="store_true", help="All six additional recordings")
    args = cli.parse_args()
    for name in args.sequence or (EXTRA_DIGESTS if args.extra else DIGESTS):
        prepare(args.cache, name, args.download)
