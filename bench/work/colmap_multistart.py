"""Post-hoc COLMAP SIMPLE_PINHOLE control with the three TiltCal focal starts."""

import argparse
import csv
import math
import os
import sqlite3
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from time import perf_counter

import cv2
from colmap_control import FIELDS, VERSION, prepare, read_model

MODEL = "SIMPLE_PINHOLE"
FACTORS = (0.45, 0.8, 1.4)
COLUMNS = ("dataset", "start_index", "initial_factor", "selected", *FIELDS)


def estimate(dataset, sequence, index, work, args):
    row = dict(
        dataset=dataset,
        sequence=sequence.name,
        start_index=index,
        initial_factor=FACTORS[index],
        selected=0,
        version=VERSION,
        camera_model=MODEL,
        status="error",
        threads=1,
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
        OMP_NUM_THREADS="1",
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
                timeout=300,
                text=True,
                errors="replace",
            )
        finally:
            row[stage + "_s"] = round(perf_counter() - t, 5)
        row["exit_code"] = process.returncode
        if args.logs:
            logs = args.logs / dataset / sequence.name
            logs.mkdir(parents=True, exist_ok=True)
            (logs / f"{index}-{name}.log").write_text(process.stdout)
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
            MODEL,
            "--ImageReader.default_focal_length_factor",
            FACTORS[index],
            "--FeatureExtraction.use_gpu",
            0,
            "--FeatureExtraction.num_threads",
            1,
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
        if not math.isclose(row["initial_f_px"], FACTORS[index] * max(row["width"], row["height"])):
            raise ValueError("COLMAP did not use the requested initialization")
        stage = "match"
        result = run(
            "exhaustive_matcher",
            "--FeatureMatching.use_gpu",
            0,
            "--FeatureMatching.num_threads",
            1,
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
        stage = "mapper"
        result = run(
            "mapper",
            "--image_path",
            images,
            "--output_path",
            sparse,
            "--Mapper.num_threads",
            1,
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


def select(rows):
    # Python max retains the first row on exact ties. All failures leave one failed row selected.
    def key(row):
        if row["status"] != "ok":
            return (0, 0)
        return row["registered"], row["points3d"]

    max(rows, key=key)["selected"] = 1


def run_clip(dataset, sequence, args):
    rows = []
    for index in range(len(FACTORS)):
        with tempfile.TemporaryDirectory() as tmp:
            rows.append(estimate(dataset, sequence, index, Path(tmp), args))
    select(rows)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Parent of extra, tumnew and euroc data directories")
    cli.add_argument("--colmap", default="colmap")
    cli.add_argument("--logs", type=Path)
    cli.add_argument("--jobs", type=int, default=1, help="Concurrent independent clips")
    args = cli.parse_args()
    if args.jobs < 1:
        cli.error("Use at least one job")
    version = subprocess.check_output([args.colmap, "-h"], text=True, stderr=subprocess.STDOUT)
    if not version.startswith("COLMAP " + VERSION + " "):
        cli.error(f"Use COLMAP {VERSION} to reproduce these results")
    cv2.setNumThreads(1)
    clips = []
    for dataset, n in (("extra", 13), ("tumnew", 6), ("euroc", 6)):
        root = args.root / dataset / "inputs"
        folders = sorted(p for p in root.iterdir() if p.is_dir())
        if len(folders) != n:
            cli.error(f"Expected {n} camera directories in {root}")
        clips.extend((dataset, path) for path in folders)

    writer = csv.DictWriter(sys.stdout, COLUMNS, lineterminator="\n")
    writer.writeheader()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        tasks = [pool.submit(run_clip, dataset, seq, args) for dataset, seq in clips]
        for job in tasks:
            writer.writerows(job.result())
            sys.stdout.flush()


if __name__ == "__main__":
    main()
