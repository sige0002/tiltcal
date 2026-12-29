"""Analyze moving cameras and diagnose stationary controls."""

import argparse
import sys
from pathlib import Path

import cv2 as cv

from .export import camera_info
from .session import analyze_many, save_session


def _sources(args):
    paths = args.inputs
    if args.repeat:
        if len(paths) != 1 or args.image_topic or paths == ["demo"] or args.compare:
            raise ValueError("Use --repeat with one source and a separate capture of the same lens")
        if Path(paths[0]).resolve() == args.repeat.resolve() or (
            Path(paths[0]).exists() and args.repeat.exists() and args.repeat.samefile(paths[0])
        ):
            raise ValueError("Supply a second recording for --repeat")
        paths = [paths[0], str(args.repeat)]
    if args.image_topic:
        if len(paths) != 1 or len(set(args.image_topic)) != len(args.image_topic):
            raise ValueError("Select one bag and distinct --image-topic values")
        return dict.fromkeys(args.image_topic, paths[0]), {t: t for t in args.image_topic}
    if paths == ["demo"]:
        from .work_demo import sequence

        if args.compare or args.start or args.duration or args.geometry == "plane":
            raise ValueError("Use demo without plane mode, a time range or an external reference")
        return {
            "Orbit · simulated": sequence(args.frames),
            "Fixed · simulated": sequence(args.frames, fixed=True),
        }, {}
    return {f"{i:02d} · {Path(path).name or 'images'}": path for i, path in enumerate(paths, 1)}, {}


def main(argv=None, *, guided=False):
    p = argparse.ArgumentParser(
        prog="tiltcal solve" if guided else "tiltcal work",
        description="Estimate each camera independently from RGB motion, then inspect the results offline.",
    )
    p.add_argument("inputs", nargs="+", help="videos, folders of stills, one ROS bag or demo")
    p.add_argument("--out", type=Path, default=Path("result"), help="empty output folder")
    p.add_argument(
        "--geometry",
        choices=("adaptive", "guided", "fov", "fisheye", "bundle", "scene", "plane", "auto"),
        default="adaptive" if guided else "scene",
        help="adaptive for image-based lens selection, guided for mild distortion, fov for wide lenses, fisheye for equidistant, bundle for sparse multiview calibration, scene for pairwise geometry, plane for a tilted surface, auto for scene or plane",
    )
    p.add_argument(
        "--initial-focal-ratio",
        type=float,
        help="try an extra focal length divided by the long edge (0.1 to 5), for adaptive, guided, fov or fisheye",
    )
    p.add_argument(
        "--check-gray",
        action="store_true",
        help="rerun calibration with the lowest gray bit cleared and flag instability",
    )
    p.add_argument(
        "--native-size",
        metavar=("WIDTH", "HEIGHT"),
        nargs=2,
        type=int,
        help="original dimensions before full-frame stretch. Output remains in stored pixels",
    )
    p.add_argument("--frames", type=int, default=32, help="uniformly sample 8–80 frames per input")
    p.add_argument(
        "--image-topic", action="append", help="repeat to read multiple topics from one ROS bag"
    )
    p.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="seconds from video start or first image on each topic",
    )
    p.add_argument("--duration", type=float, help="seconds of video or bag time to sample")
    p.add_argument(
        "--depth-mm", type=float, default=500.0, help="optical depth Z for XY comparisons"
    )
    p.add_argument("--budget-mm", type=float, help="flag any available grid exceeding this maximum")
    p.add_argument(
        "--compare",
        type=Path,
        help="one TiltCal result, ROS YAML or COLMAP cameras.txt/.bin for post-fit comparison",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="return 2 if any camera needs review or lacks evidence",
    )
    p.add_argument(
        "--repeat",
        type=Path,
        help="compare a second recording with the same lens, resolution and crop",
    )
    args = p.parse_args(argv)
    cv.setNumThreads(1)
    try:
        if args.check_gray and args.geometry not in (
            "adaptive",
            "guided",
            "fov",
            "fisheye",
            "bundle",
        ):
            raise ValueError(
                "--check-gray requires --geometry adaptive, guided, fov, fisheye or bundle"
            )
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            raise ValueError("Choose an empty --out folder")
        if args.native_size and (
            args.geometry not in ("adaptive", "guided", "fov", "fisheye") or args.inputs == ["demo"]
        ):
            raise ValueError("--native-size is for adaptive, guided, fov or fisheye footage")
        if args.initial_focal_ratio is not None and (
            args.geometry not in ("adaptive", "guided", "fov", "fisheye")
            or not 0.1 <= args.initial_focal_ratio <= 5
        ):
            raise ValueError(
                "Use --initial-focal-ratio 0.1 to 5 with adaptive, guided, fov or fisheye"
            )
        sources, topics = _sources(args)
        session = analyze_many(
            sources,
            topics=topics,
            repeat=args.repeat is not None,
            frames=args.frames,
            check_gray=args.check_gray,
            geometry=args.geometry,
            depth_mm=args.depth_mm,
            budget_mm=args.budget_mm,
            reference=args.compare,
            start=args.start,
            duration=args.duration,
            **(
                {"initial_focal_ratio": args.initial_focal_ratio}
                if args.initial_focal_ratio is not None
                else {}
            ),
            **({"native_size": args.native_size} if args.native_size else {}),
        )
        if args.inputs == ["demo"] and not topics:
            from .diagnostics import check_projection
            from .work_demo import SIZE, TRUTH

            truth = camera_info({"width": SIZE[0], "height": SIZE[1], "params": TRUTH})
            r = session["cameras"][0]["result"]
            if r["params"]:
                r["simulation_truth"] = TRUTH
                gray = r["projection"].get("quantization")
                r["projection"], flags = check_projection(
                    r, depth_mm=args.depth_mm, budget_mm=args.budget_mm, reference=truth
                )
                if gray is not None:
                    r["projection"]["quantization"] = gray
                r["flags"] = list(dict.fromkeys(r["flags"] + flags))
                if r["flags"]:
                    r["status"] = "review"
        save_session(session, args.out)
        statuses = set()
        for i, entry in enumerate(session["cameras"], 1):
            r = entry["result"]
            statuses.add(r["status"])
            print(f"cam-{i:02d}  {entry['name']}  {r['status']}")
            if r["params"]:
                names = (
                    "  fx fy cx cy omega  "
                    if r.get("distortion_model") == "fov"
                    else "  fx fy cx cy k1 k2  "
                )
                if r.get("distortion_model") == "equidistant":
                    names = "  fx fy cx cy k1 k2 k3 k4  "
                print(names + "  ".join(f"{v:.5f}" for v in r["params"]))
                for metric in ("refits", "models", "split", "quantization", "repeat", "reference"):
                    grid = r["projection"].get(metric)
                    if grid:
                        print(
                            f"  {metric}  max {grid['max_mm']:.2f} mm at Z = {args.depth_mm:g} mm"
                        )
            if r.get("repeat_notice"):
                print(f"  {r['repeat_notice']}")
            for flag in r["flags"]:
                print(f"  {flag}")
        print(args.out / "report.html")
        if "error" in statuses:
            return 1
        return 2 if args.strict and statuses != {"candidate"} else 0
    except (OSError, ValueError) as exc:
        print(f"tiltcal work: {exc}", file=sys.stderr)
        return 1
