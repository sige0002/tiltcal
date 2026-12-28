"""Run estimates from image folders or videos, without calibration metadata."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from tiltcal import calibrate
from tiltcal.work import analyze


def predict(source, method):
    try:
        if method in ("release", "release-auto"):
            from tiltcal import analyze as public_analyze

            return public_analyze(source, geometry="auto" if method == "release-auto" else "scene")
        if method == "legacy":
            r = calibrate(source, frames=32)
            return {key: r[key] for key in ("params", "flags", "width", "height")} | {
                "status": "review" if r["flags"] else "candidate",
                "model_name": "radial2",
                "frames_used": len(r["views"]) + 1,
            }
        return analyze(source, frames=32, geometry="auto" if method == "auto" else "scene")
    except (ValueError, np.linalg.LinAlgError, cv.error) as exc:
        return dict(status="insufficient", flags=[str(exc)], params=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "method", choices=["scene", "legacy", "video", "auto", "release", "release-auto"]
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(2)
    target = args.out / args.method
    target.mkdir(parents=True, exist_ok=True)
    for path in args.sources:
        if args.method == "video":
            assert path.is_file()
            name = path.parent.name + "-" + path.stem
        else:
            assert len(list(path.glob("*.png"))) == 32, path
            name = path.name
        out = target / f"{name}.json"
        result = predict(path, args.method)
        with out.open("x") as f:
            json.dump(result, f, allow_nan=False)
        print(name, result["status"], flush=True)


if __name__ == "__main__":
    main()
