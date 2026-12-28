"""Estimate one shared camera from each set of 32 frames using COLMAP 4.2.1 CPU."""

import argparse
import csv
import math
import os
import re
import sqlite3
import struct
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from time import perf_counter

import cv2

VERSION = "4.2.1"
FIELDS = (
    "sequence",
    "version",
    "camera_model",
    "status",
    "width",
    "height",
    "input_count",
    "resized_width",
    "resized_height",
    "initial_f_px",
    "features",
    "pairs",
    "verified",
    "models",
    "model_id",
    "registered",
    "points3d",
    "f_px",
    "fx",
    "fy",
    "cx",
    "cy",
    "cx_colmap",
    "cy_colmap",
    "k1",
    "init_relaxations",
    "mapper_warnings",
    "prepare_s",
    "extract_s",
    "match_s",
    "mapper_s",
    "total_s",
    "exit_code",
    "threads",
)


GRAPH_FIELDS = tuple(
    x
    for x in FIELDS
    if x
    not in {
        "models",
        "model_id",
        "registered",
        "points3d",
        "init_relaxations",
        "mapper_warnings",
        "mapper_s",
    }
) + ("view_graph_s", "graph_pairs", "rejected_pairs", "accepted_pairs", "database_f_px")


def read_graph(database, row, output):
    with closing(sqlite3.connect(database)) as db:
        blob, prior = db.execute("SELECT params,prior_focal_length FROM cameras").fetchone()
    f, cx, cy = struct.unpack("<3d", blob)
    sx = row["width"] / row["resized_width"]
    sy = row["height"] / row["resized_height"]
    row["database_f_px"] = f * (sx + sy) / 2
    counts = re.search(r"Invalid / total number of two-view geometry:\s*(\d+) / (\d+)", output)
    if counts:
        invalid, total = map(int, counts.groups())
        row.update(graph_pairs=total, rejected_pairs=invalid, accepted_pairs=total - invalid)
    if "No image pairs to calibrate" in output:
        row.update(graph_pairs=0, rejected_pairs=0, accepted_pairs=0)
        return "no_pairs"
    if not prior or "No cameras to optimize" in output:
        return "no_fit"
    if re.search(r"\b1 cameras rejected in view graph calibration", output):
        # COLMAP restores the initialized focal length when a fit violates its limits.
        return "reverted"
    if counts is None or not all(math.isfinite(v) for v in (f, cx, cy)) or f <= 0:
        raise ValueError("Unrecognized view graph output")
    row.update(
        f_px=row["database_f_px"],
        fx=f * sx,
        fy=f * sy,
        cx_colmap=cx * sx,
        cy_colmap=cy * sy,
        cx=cx * sx - 0.5,
        cy=cy * sy - 0.5,
        k1=0.0,
    )
    return "ok"


def prepare(folder, images, row):
    frames = sorted(folder.glob("*.png"))
    row["input_count"] = len(frames)
    if len(frames) != 32:
        raise ValueError("Expected 32 PNG images")
    images.mkdir()
    for i, p in enumerate(frames):
        im = cv2.imread(str(p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if im is None:
            raise ValueError("Unreadable input frame")
        h, w = im.shape[:2]
        if i == 0:
            scale = min(1.0, 960 / max(w, h))
            resized = (round(w * scale), round(h * scale))
            row.update(width=w, height=h, resized_width=resized[0], resized_height=resized[1])
        if (w, h) != (row["width"], row["height"]):
            raise ValueError("Inconsistent input dimensions")
        if resized != (w, h):
            im = cv2.resize(im, resized, interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(images / f"{i:03}.png"), im):
            raise ValueError("Could not save image")


def count(path):
    with path.open("rb") as f:
        return struct.unpack("<Q", f.read(8))[0]


def read_model(sparse, row):
    candidates = []
    for model in sorted(sparse.iterdir()):
        if model.is_dir() and model.name.isdigit():
            candidates.append(
                (
                    count(model / "images.bin"),
                    count(model / "points3D.bin"),
                    -int(model.name),
                    model,
                )
            )
    row["models"] = len(candidates)
    if not candidates:
        row.update(registered=0, points3d=0)
        return False
    registered, points, _, best = max(candidates)
    row.update(model_id=best.name, registered=registered, points3d=points)
    # COLMAP cameras.bin contains a count, camera ID, model ID, dimensions and doubles.
    radial = row["camera_model"] == "SIMPLE_RADIAL"
    values = struct.unpack(
        "<QIiQQ" + ("4d" if radial else "3d"), (best / "cameras.bin").read_bytes()
    )
    n, _, model_id, w, h, f, cx, cy, *extra = values
    if (
        n != 1
        or model_id != (2 if radial else 0)
        or (w, h) != (row["resized_width"], row["resized_height"])
    ):
        raise ValueError("Expected one camera with the requested model and image dimensions")
    if not all(math.isfinite(v) for v in values) or min(f, registered, points) <= 0:
        raise ValueError("Invalid camera or empty reconstruction")
    sx, sy = row["width"] / w, row["height"] / h
    row.update(
        f_px=f * (sx + sy) / 2,
        fx=f * sx,
        fy=f * sy,
        # COLMAP uses pixel corners for the origin. Report OpenCV coordinates too.
        cx_colmap=cx * sx,
        cy_colmap=cy * sy,
        cx=cx * sx - 0.5,
        cy=cy * sy - 0.5,
        k1=extra[0] if radial else 0.0,
    )
    return True


def estimate(sequence, args, work):
    row = dict(
        sequence=sequence.name,
        version=VERSION,
        camera_model=args.model,
        status="error",
        threads=args.threads,
    )
    database = work / "colmap.db"
    images = work / "images"
    sparse = work / "sparse"
    sparse.mkdir()
    environment = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS=str(args.threads),
    )
    base = [
        "--database_path",
        str(database),
        "--default_random_seed",
        "0",
        "--log_target",
        "stderr",
    ]
    start = perf_counter()
    stage = "prepare"

    def run(name, *options):
        t = perf_counter()
        try:
            process = subprocess.run(
                [args.colmap, name, *base, *map(str, options)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=environment,
                timeout=args.timeout,
                text=True,
                errors="replace",
            )
        finally:
            row[stage + "_s"] = round(perf_counter() - t, 5)
        row["exit_code"] = process.returncode
        if args.logs:
            args.logs.mkdir(parents=True, exist_ok=True)
            (args.logs / f"{sequence.name}-{args.model}-{name}.log").write_text(process.stdout)
        return process

    try:
        prepare(sequence, images, row)
        row["prepare_s"] = round(perf_counter() - start, 5)
        stage = "extract"
        result = run(
            "feature_extractor",
            "--image_path",
            images,
            "--ImageReader.single_camera",
            1,
            "--ImageReader.camera_model",
            args.model,
            "--ImageReader.default_focal_length_factor",
            1.2,
            "--FeatureExtraction.use_gpu",
            0,
            "--FeatureExtraction.num_threads",
            args.threads,
        )
        if result.returncode:
            row["status"] = "extract_error"
            return row
        with closing(sqlite3.connect(database)) as db:
            cameras = db.execute("SELECT params,prior_focal_length FROM cameras").fetchall()
            n, features = db.execute("SELECT COUNT(*),SUM(rows) FROM keypoints").fetchone()
        if len(cameras) != 1 or cameras[0][1] or n != 32:
            raise ValueError("Expected a single shared camera without a focal prior and all views")
        row.update(
            initial_f_px=struct.unpack_from("<d", cameras[0][0])[0]
            * max(row["width"], row["height"])
            / max(row["resized_width"], row["resized_height"]),
            features=features,
        )
        stage = "match"
        result = run(
            "exhaustive_matcher",
            "--FeatureMatching.use_gpu",
            0,
            "--FeatureMatching.num_threads",
            args.threads,
            "--TwoViewGeometry.random_seed",
            0,
        )
        if result.returncode:
            row["status"] = "match_error"
            return row
        with closing(sqlite3.connect(database)) as db:
            row["pairs"] = db.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
            row["verified"] = db.execute(
                "SELECT COUNT(*) FROM two_view_geometries WHERE rows>=15"
            ).fetchone()[0]
        if args.view_graph:
            stage = "view_graph"
            # Omit the optional pose re-estimation after focal calibration.
            result = run("view_graph_calibrator", "--reestimate_relative_pose", 0)
            if result.returncode:
                row["status"] = "view_graph_error"
                return row
            row["status"] = read_graph(database, row, result.stdout)
            return row
        stage = "mapper"
        result = run(
            "mapper",
            "--image_path",
            images,
            "--output_path",
            sparse,
            "--Mapper.num_threads",
            args.threads,
            "--Mapper.random_seed",
            0,
            "--Mapper.ba_use_gpu",
            0,
            "--Mapper.ba_refine_focal_length",
            1,
            "--Mapper.ba_refine_principal_point",
            0,
            "--Mapper.ba_refine_extra_params",
            1,
        )
        row.update(
            init_relaxations=result.stdout.count("Relaxing the initialization constraints."),
            mapper_warnings=sum(line.startswith("W") for line in result.stdout.splitlines()),
        )
        if result.returncode and "failed to create any sparse model" not in result.stdout.lower():
            row["status"] = "mapper_error"
            return row
        stage = "read"
        row["status"] = "ok" if read_model(sparse, row) else "no_model"
    except subprocess.TimeoutExpired:
        row["status"] = stage + "_timeout"
        row["exit_code"] = ""
    except (OSError, ValueError, sqlite3.Error, struct.error, cv2.error) as exc:
        row["status"] = stage + "_error"
        print(sequence.name, exc, file=sys.stderr)
    finally:
        row["total_s"] = round(perf_counter() - start, 5)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences", nargs="+", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--timeout", type=int, default=300, help="Maximum seconds for each COLMAP invocation"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--model", choices=["SIMPLE_RADIAL", "SIMPLE_PINHOLE", "BOTH"], default="SIMPLE_RADIAL"
    )
    mode.add_argument(
        "--view-graph",
        action="store_true",
        help="Use focal-only view graph calibration with SIMPLE_PINHOLE",
    )
    parser.add_argument("--colmap", default="colmap")
    parser.add_argument("--logs", type=Path)
    args = parser.parse_args()
    if args.view_graph:
        args.model = "SIMPLE_PINHOLE"
    if len({p.name for p in args.sequences}) != len(args.sequences):
        parser.error("Each input directory requires a unique basename")
    if args.threads < 1 or args.timeout < 1:
        parser.error("Threads and timeout must be positive")
    version = subprocess.check_output([args.colmap, "-h"], text=True, stderr=subprocess.STDOUT)
    if not version.startswith("COLMAP " + VERSION + " "):
        parser.error(f"Use COLMAP {VERSION} to reproduce these results")
    cv2.setNumThreads(1)
    writer = csv.DictWriter(
        sys.stdout, GRAPH_FIELDS if args.view_graph else FIELDS, lineterminator="\n"
    )
    writer.writeheader()
    models = ("SIMPLE_RADIAL", "SIMPLE_PINHOLE") if args.model == "BOTH" else (args.model,)
    for model in models:
        args.model = model
        for seq in sorted(args.sequences, key=lambda path: path.name):
            with tempfile.TemporaryDirectory() as tmp:
                row = estimate(seq, args, Path(tmp))
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
