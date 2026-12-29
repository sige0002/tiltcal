"""Run adaptive calibration on image folders, without access to a reference."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv

from tiltcal import solve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("images", type=Path)
    p.add_argument("--gray", action="store_true")
    p.add_argument("--fisheye", action="store_true")
    args = p.parse_args()
    if len(list(args.images.glob("*.png"))) != 32:
        p.error("Expected 32 PNGs")
    cv.setNumThreads(1)
    t = perf_counter()
    result = solve(
        args.images, check_gray=args.gray, geometry="fisheye" if args.fisheye else "adaptive"
    )
    result["elapsed_s"] = perf_counter() - t
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / (args.images.name + ".json")).open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
