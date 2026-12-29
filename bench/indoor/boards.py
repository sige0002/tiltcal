"""Independent board-plane checks on the two unrectified TUM RGB-D cameras."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
import urllib.request
from pathlib import Path

import cv2 as cv
import numpy as np
from collect import HERE, dump, load_csv, params

from tiltcal import verify_plane
from tiltcal.board import corners, split

SOURCE = "https://cvg.cit.tum.de/_media/data/datasets/rgbd-dataset/file_formats/"
ARCHIVES = {
    "1": "708518afb94b0e30664129dd05830502e2eb706baca0bb851e35102137c8c1ce",
    "2": "5fe7474cbc869fffcba749ca12a14da015f52d3abdb52534986e304cb33e1f81",
}


def detections(cache, id_, download, *, legacy_gray=False):
    name = f"fr{id_}_rgb_calibration.tgz"
    archive = cache / name
    if download and not archive.exists():
        archive.parent.mkdir(exist_ok=True, parents=True)
        urllib.request.urlretrieve(SOURCE + name, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVES[id_]:
        raise ValueError(f"Archive changed {archive}")
    with tarfile.open(archive, "r:gz") as tar:
        for frame in tar:
            if frame.name.endswith(".png"):
                raw = tar.extractfile(frame).read()
                buf = np.frombuffer(raw, dtype=np.uint8)
                if legacy_gray:
                    gray = cv.imdecode(buf, cv.IMREAD_GRAYSCALE)
                else:
                    color = cv.imdecode(buf, cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
                    gray = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
                if gray is None or gray.shape != (480, 640):
                    raise ValueError(frame.name)
                yield frame.name, corners(gray, (8, 6))


def measure(rows, views):
    xy, mask = split((8, 6))
    for r in rows:
        if r.get("model") == "geo_radial":
            # Its inverse-series convention is different from OpenCV Brown.
            continue
        k = params(r)
        if k and k[-1]:
            raise ValueError("Expected Brown, pinhole or radial estimates")
        methods = [(r["method"], k)]
        if r["method"] in ("solve", "adaptive"):
            methods.append(("uncorrected homography", None))
        for name, lens in methods:
            values = []
            missed = []
            for path, uv in views:
                if uv is None:
                    continue
                try:
                    if lens is None:
                        H, _ = cv.findHomography(uv[mask].astype(float), xy[mask])
                        z = cv.perspectiveTransform(uv[~mask, None].astype(float), H)[:, 0]
                        error = np.linalg.norm(z - xy[~mask], axis=1)
                    elif lens:
                        fx, fy, cx, cy, *d = lens
                        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
                        check = verify_plane(
                            K,
                            uv[mask],
                            xy[mask],
                            uv[~mask],
                            xy[~mask],
                            distortion=d[:5],
                            unit="square",
                        )
                        error = [c["error"] for c in check["checks"]]
                    else:
                        raise ValueError("No estimate")
                except (ValueError, cv.error):
                    missed.append(path)
                    continue
                values.extend(error)
            found = sum(v is not None for _, v in views)
            yield dict(
                sequence=r["sequence"],
                method=name,
                images=len(views),
                detected=found,
                poses=found - len(missed),
                checks=len(values),
                median_squares=round(float(np.median(values)), 7) if values else "",
                p95_squares=round(float(np.percentile(values, 95)), 7) if values else "",
                max_squares=round(float(np.max(values)), 7) if values else "",
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--results", type=Path, default=HERE / "release")
    p.add_argument(
        "--legacy-gray",
        action="store_true",
        help="Reproduce the earlier direct grayscale PNG decoding",
    )
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    cv.setNumThreads(1)
    fits = load_csv(args.results / "fits.csv")
    out = []
    for idx in ARCHIVES:
        # The third camera's raw calibration images have a different image mode.
        rows = [
            r
            for r in fits
            if r["cohort"] == "TUM" and r["sequence"].startswith("freiburg" + idx + "_")
        ]
        out.extend(
            measure(
                rows, list(detections(args.cache, idx, args.download, legacy_gray=args.legacy_gray))
            )
        )
    dump(args.results / "board-errors.csv", out, out[0].keys())


if __name__ == "__main__":
    main()
