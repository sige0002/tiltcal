"""Run one CPU COLMAP RADIAL reconstruction and final global BA per image sequence."""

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
from colmap_control import FIELDS, VERSION, count, prepare

MODEL = "RADIAL"
MODEL_ID = 3
FOCAL_FACTOR = 0.8
OUTPUT_FIELDS = (*FIELDS, "k2", "mapper_points3d", "ba_s", "ba_warnings", "ba_termination")


def read_database(database, row):
    with closing(sqlite3.connect(database)) as db:
        cameras = db.execute("SELECT model, params, prior_focal_length FROM cameras").fetchall()
        n, features = db.execute("SELECT COUNT(*), SUM(rows) FROM keypoints").fetchone()
    if len(cameras) != 1 or n != 32:
        raise ValueError("Expected one shared camera and all views")
    model_id, raw, prior = cameras[0]
    w, h = row["resized_width"], row["resized_height"]
    expected = FOCAL_FACTOR * max(w, h), w / 2, h / 2, 0.0, 0.0
    if model_id != MODEL_ID or prior or struct.unpack("<5d", raw) != expected:
        raise ValueError("Unexpected camera model, focal prior or initial parameters")
    row.update(features=features, initial_f_px=FOCAL_FACTOR * max(row["width"], row["height"]))


def select_model(sparse, row):
    # Select exactly once, before final BA, with the same ordering as colmap_control.
    candidates = [
        (count(p / "images.bin"), count(p / "points3D.bin"), -int(p.name), p)
        for p in sparse.iterdir()
        if p.is_dir() and p.name.isdigit()
    ]
    row["models"] = len(candidates)
    if not candidates:
        row.update(registered=0, mapper_points3d=0, points3d=0)
        return None
    registered, points, _, selected = max(candidates)
    row.update(model_id=selected.name, registered=registered, mapper_points3d=points)
    w, h = row["resized_width"], row["resized_height"]
    _, _, _, _, _, _, cx, cy, _, _ = camera(selected, row)
    if (cx, cy) != (w / 2, h / 2):
        raise ValueError("Expected a fixed principal point during mapping")
    return selected


def camera(model, row):
    values = struct.unpack("<QIiQQ5d", (model / "cameras.bin").read_bytes())
    n, _, model_id, w, h, focal, *_ = values
    if n != 1 or model_id != MODEL_ID or (w, h) != (row["resized_width"], row["resized_height"]):
        raise ValueError("Expected one RADIAL camera of the input dimensions")
    if focal <= 0 or not all(math.isfinite(x) for x in values):
        raise ValueError("Invalid camera parameters")
    return values


def read_adjusted(model, row):
    _, _, _, w, h, f, cx, cy, k1, k2 = camera(model, row)
    registered = count(model / "images.bin")
    points = count(model / "points3D.bin")
    if registered != row["registered"] or min(registered, points) <= 0:
        raise ValueError("Empty reconstruction or changed view count after BA")
    sx, sy = row["width"] / w, row["height"] / h
    row.update(
        points3d=points,
        fx=f * sx,
        fy=f * sy,
        f_px=f * (sx + sy) / 2,
        cx_colmap=cx * sx,
        cy_colmap=cy * sy,
        cx=cx * sx - 0.5,
        cy=cy * sy - 0.5,
        k1=k1,
        k2=k2,
        status="ok",
    )


def estimate(sequence, args, work):
    row = dict(
        sequence=sequence.name, version=VERSION, camera_model=MODEL, threads=1, status="error"
    )
    database, images = work / "colmap.db", work / "images"
    sparse, adjusted = work / "sparse", work / "adjusted"
    environment = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    start = perf_counter()
    stage = "prepare"

    def run(name, **options):
        command = [args.colmap, name, "--default_random_seed", "0", "--log_target", "stderr"]
        if name != "bundle_adjuster":
            command.extend(["--database_path", str(database)])
        for key, value in options.items():
            command.extend(["--" + key.replace("__", "."), str(value)])
        t = perf_counter()
        try:
            result = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=environment,
                timeout=300,
                text=True,
                errors="replace",
            )
        finally:
            row[stage + "_s"] = round(perf_counter() - t, 5)
        row["exit_code"] = result.returncode
        if args.logs:
            log = args.logs / f"{sequence.name}-{MODEL}-{name}.log"
            log.write_text(result.stdout)
        return result

    try:
        sparse.mkdir()
        prepare(sequence, images, row)
        row["prepare_s"] = round(perf_counter() - start, 5)
        stage = "extract"
        result = run(
            "feature_extractor",
            image_path=images,
            ImageReader__single_camera=1,
            ImageReader__camera_model=MODEL,
            ImageReader__default_focal_length_factor=FOCAL_FACTOR,
            FeatureExtraction__use_gpu=0,
            FeatureExtraction__num_threads=1,
        )
        if result.returncode:
            row["status"] = "extract_error"
            return row
        read_database(database, row)
        stage = "match"
        result = run(
            "exhaustive_matcher",
            FeatureMatching__use_gpu=0,
            FeatureMatching__num_threads=1,
            TwoViewGeometry__random_seed=0,
        )
        if result.returncode:
            row["status"] = "match_error"
            return row
        with closing(sqlite3.connect(database)) as db:
            row["pairs"] = db.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
            row["verified"] = db.execute(
                "SELECT COUNT(*) FROM two_view_geometries WHERE rows>=15"
            ).fetchone()[0]
        stage = "mapper"
        result = run(
            "mapper",
            image_path=images,
            output_path=sparse,
            Mapper__num_threads=1,
            Mapper__random_seed=0,
            Mapper__ba_use_gpu=0,
            Mapper__ba_refine_focal_length=1,
            Mapper__ba_refine_principal_point=0,
            Mapper__ba_refine_extra_params=1,
        )
        row.update(
            init_relaxations=result.stdout.count("Relaxing the initialization constraints."),
            mapper_warnings=sum(line.startswith("W") for line in result.stdout.splitlines()),
        )
        if result.returncode and "failed to create any sparse model" not in result.stdout.lower():
            row["status"] = "mapper_error"
            return row
        selected = select_model(sparse, row)
        if selected is None:
            row["status"] = "no_model"
            return row
        stage = "ba"
        adjusted.mkdir()
        # COLMAP 4.2.1 sets Ceres to one thread below this residual count.
        result = run(
            "bundle_adjuster",
            input_path=selected,
            output_path=adjusted,
            BundleAdjustment__refine_focal_length=1,
            BundleAdjustment__refine_principal_point=1,
            BundleAdjustment__refine_extra_params=1,
            BundleAdjustmentCeres__use_gpu=0,
            BundleAdjustmentCeres__min_num_residuals_for_cpu_multi_threading=2147483647,
        )
        row["ba_warnings"] = sum(line.startswith("W") for line in result.stdout.splitlines())
        termination = re.search(r"Termination\s*:\s*(\w+)", result.stdout)
        row["ba_termination"] = termination.group(1) if termination else "unknown"
        if result.returncode or row["ba_termination"] in {"FAILURE", "USER_FAILURE"}:
            row["status"] = "ba_error"
            return row
        stage = "read"
        read_adjusted(adjusted, row)
    except subprocess.TimeoutExpired:
        row.update(status=stage + "_timeout", exit_code="")
    except (OSError, ValueError, sqlite3.Error, struct.error, cv2.error) as exc:
        row["status"] = stage + "_error"
        print(sequence.name, exc, file=sys.stderr)
    finally:
        row["total_s"] = round(perf_counter() - start, 5)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences", nargs="+", type=Path)
    parser.add_argument("--colmap", default="colmap")
    parser.add_argument("--logs", type=Path)
    args = parser.parse_args()
    if len({p.name for p in args.sequences}) != len(args.sequences):
        parser.error("Each input directory requires a unique basename")
    version = subprocess.check_output([args.colmap, "-h"], text=True, stderr=subprocess.STDOUT)
    if not version.startswith("COLMAP " + VERSION + " "):
        parser.error(f"Use COLMAP {VERSION} to reproduce these results")
    if args.logs:
        args.logs.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    writer = csv.DictWriter(sys.stdout, OUTPUT_FIELDS, lineterminator="\n")
    writer.writeheader()
    for seq in sorted(args.sequences, key=lambda path: path.name):
        with tempfile.TemporaryDirectory() as tmp:
            writer.writerow(estimate(seq, args, Path(tmp)))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
