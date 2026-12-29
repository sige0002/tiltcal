"""Rebuild the two image-free, downloadable example reports from public inputs."""

import argparse
import hashlib
import json
import sys
import tarfile
from importlib.resources import files
from pathlib import Path

import cv2 as cv
import numpy as np
from boards import ARCHIVES
from collect import HERE, load_csv, params

from tiltcal import calibrate_pair, verify_board

sys.path.insert(0, str(HERE.parent / "target"))
from extra import DIGEST


def pictures(archive, idx="1"):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVES[idx]:
        raise ValueError("Unexpected TUM archive")
    with tarfile.open(archive, "r:gz") as source:
        for member in sorted(source.getmembers(), key=lambda p: p.name):
            if member.isfile() and member.name.endswith(".png"):
                contents = source.extractfile(member).read()
                color = cv.imdecode(
                    np.frombuffer(contents, np.uint8),
                    cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION,
                )
                yield member.name, cv.cvtColor(color, cv.COLOR_BGR2GRAY)


def board(cache):
    models = {}
    for row in load_csv(HERE / "release" / "fits.csv"):
        if row["sequence"] == "freiburg1_xyz" and row["method"] in ("adaptive", "OPEN_BA"):
            fx, fy, cx, cy, *d = params(row)
            models[row["method"]] = dict(
                K=[[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                distortion=d[:5],
                image_size=[640, 480],
                status="external" if row["method"] == "OPEN_BA" else row["status"],
            )
    result = verify_board(
        models["adaptive"],
        list(pictures(cache / "fr1_rgb_calibration.tgz")),
        grid=(8, 6),
        frames=65,
        against=models["OPEN_BA"],
    )
    assert result["paired"]["checks"] == 1560
    return result


def stereo(folder):
    for side, digest in DIGEST.items():
        raw = b"".join(p.read_bytes() for p in sorted((folder / side).iterdir()))
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Unexpected sample folders")
    result = calibrate_pair(folder / "left", folder / "right")
    assert result["checks"] == 324
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("boards", type=Path)
    p.add_argument("opencv", type=Path)
    p.add_argument("--out", type=Path, default=HERE.parents[1] / "docs")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    cv.setNumThreads(1)
    for name, result in (("verify", board(args.boards)), ("pair", stereo(args.opencv))):
        raw = json.dumps(result, allow_nan=False, separators=(",", ":"))
        template = files("tiltcal").joinpath(name + ".html").read_text(encoding="utf-8")
        page = template.replace("__DATA__", raw.replace("<", r"\u003c"))
        (args.out / f"{name}.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
