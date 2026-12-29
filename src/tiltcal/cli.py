"""Command line for local plane calibration."""

import argparse
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

from .demo import render
from .export import camera_info
from .frames import calibrate
from .report import save


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["pair"]:
        from .pair import main as pair_main

        return pair_main(argv[1:])
    if argv[:1] == ["target"]:
        from .target import main as target_main

        return target_main(argv[1:])
    if argv[:1] == ["points"]:
        from .board import points_main

        return points_main(argv[1:])
    if argv[:1] == ["verify"]:
        from .board import main as verify_main

        return verify_main(argv[1:])
    if argv[:1] in (["work"], ["solve"]):
        from .work_cli import main as work_main

        return work_main(argv[1:], guided=argv[0] == "solve")
    p = argparse.ArgumentParser(
        description="Recover camera intrinsics from views of a textured flat surface. Run tiltcal solve --help for ordinary scenes or multiple cameras. Use tiltcal pair for matched stereo images or tiltcal target with a chessboard, tiltcal verify for independent checks, and tiltcal points for board coordinates."
    )
    p.add_argument("source", help="directory of stills, video file, or 'demo' for generated images")
    p.add_argument("--out", type=Path, default=Path("result"), help="new or empty output directory")
    p.add_argument("--image-topic", help="read this Image or CompressedImage topic from a ROS bag")
    p.add_argument("--start", type=float, default=0.0, help="bag start, seconds from first image")
    p.add_argument("--duration", type=float, help="bag duration, seconds")
    p.add_argument("--frames", type=int, default=12, help="uniform samples, 5–80 (default 12)")
    p.add_argument(
        "--pinhole", action="store_true", help="fix distortion to zero for rectified input"
    )
    p.add_argument("--free-aspect", action="store_true", help="fit independent focal lengths")
    p.add_argument("--free-center", action="store_true", help="estimate the principal point")
    p.add_argument(
        "--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="crop for YAML only"
    )
    p.add_argument(
        "--resize", type=int, nargs=2, metavar=("W", "H"), help="resize after crop, YAML only"
    )
    p.add_argument("--strict", action="store_true", help="return 2 and withhold YAML on a warning")
    args = p.parse_args(argv)
    cv.setNumThreads(2)
    out = args.out
    try:
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ValueError("Choose an empty --out folder")
        source = args.source
        if args.image_topic:
            from .bag import frames

            source = frames(
                source, args.image_topic, args.frames, start=args.start, duration=args.duration
            )
        elif args.start or args.duration is not None:
            raise ValueError("--start and --duration require --image-topic")
        elif source == "demo":
            source = out / "frames"
            truth = render(source)
        data = calibrate(
            source,
            frames=args.frames,
            square=not args.free_aspect,
            centered=not args.free_center,
            pinhole=args.pinhole,
        )
        if args.source == "demo" and not args.image_topic:
            data["simulation_truth"] = list(truth)
        info = camera_info(data, crop=args.crop, resize=args.resize)
        save(data, out)
        print("fx fy cx cy k1 k2  " + "  ".join(f"{v:.6f}" for v in data["params"]))
        print(
            f"{len(data['views']) + 1} views   {data['median_px']:.3f} px median transfer   {out / 'report.html'}"
        )
        for note in data["flags"]:
            print(f"Review: {note}", file=sys.stderr)
        if data["flags"] and args.strict:
            return 2
        filename = "candidate.yaml" if data["flags"] else "camera.yaml"
        (out / filename).write_text(yaml.safe_dump(info, sort_keys=False), encoding="utf-8")
        print(out / filename)
        return 0
    except (OSError, ValueError, cv.error, np.linalg.LinAlgError) as e:
        print(f"tiltcal: {e}", file=sys.stderr)
        return 1
