"""Compute predictions before opening any reference data. One fresh process per input."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv

from tiltcal import analyze
from tiltcal.stream import _stills


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("method", choices=["bundle", "scene", "plane", "gray7", "video"])
    ap.add_argument("images", type=Path)
    args = ap.parse_args()
    cv.setNumThreads(1)
    path = args.images
    if len(list(path.glob("*.png"))) != 32:
        raise ValueError("Expected 32 PNGs per input")
    target = args.output / args.method / f"{path.name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    source = path
    geometry = args.method
    if args.method == "gray7":
        source = ((name, im & 254) for name, im in _stills(path, 32))
        geometry = "bundle"
    if args.method == "video":
        lab, role = path.name.split("-")
        source = path.parents[1] / "cache" / lab / f"{role}.mp4"
        geometry = "bundle"
    r = analyze(source, geometry=geometry)
    r["elapsed_s"] = perf_counter() - start
    if r.get("projection", {}).get("reference") is not None:
        raise ValueError("No reference allowed")
    with target.open("x") as f:
        json.dump(r, f, allow_nan=False, indent=2)
        f.write("\n")
    print(path.name, args.method, r["status"], round(r["elapsed_s"], 3), flush=True)


if __name__ == "__main__":
    main()
