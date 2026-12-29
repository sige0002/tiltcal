"""Compare an extra learned focal start to a fixed extra start without reading labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from networks import validate

from tiltcal import solve

GROUPS = ("ch", "even", "later", "euroc", "tum", "droid")
MODES = ("fixed-start", "learned-start")


def read(p):
    return json.loads(p.read_text())


def job(item):
    path, method = item
    group = path.parent.parent
    name = path.name + ".json"
    dest = group / method / name
    if dest.exists():
        return
    cv.setNumThreads(1)
    base = read(group / "adaptive" / name)
    pipeline = base["evidence"]["pipeline"]
    if method == "learned-start":
        net = validate(read(group / "neural" / name), group.name, "neural")
        values = [v[:2] for v in net["frames"] if v]
        if not values:
            raise ValueError("Missing initialization")
        im = cv.imread(str(sorted(path.glob("*.png"))[0]), cv.IMREAD_GRAYSCALE)
        ratio = float(np.median(values, axis=0).mean() / max(im.shape))
    else:
        ratio = 0.53 if pipeline == "fov" else 1.0
    result = solve(path, initial_focal_ratio=ratio)
    if (
        base["frame_sha256_gray"] != result["frame_sha256_gray"]
        or result["evidence"]["pipeline"] != pipeline
        or result["evidence"]["initial_focal_ratio"] != ratio
    ):
        raise ValueError(f"Input or branch changed {path}")
    dest.parent.mkdir(exist_ok=True)
    partial = dest.with_suffix(".part")
    partial.write_text(json.dumps(result, allow_nan=False))
    partial.replace(dest)
    print(group.name, path.name, method, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    jobs = [
        (path, method)
        for group in GROUPS
        for path in sorted((args.root / group / "inputs").iterdir())
        if path.is_dir() and path.name != "freiburg1_desk"
        for method in MODES
    ]
    if len(jobs) != 206:
        raise ValueError(f"Expected 206 jobs, found {len(jobs)}")
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        list(executor.map(job, jobs))


if __name__ == "__main__":
    main()
