"""COLMAP 4.2.1 controls, before and after refining the center."""

import argparse
import csv
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work"))
from colmap_control import VERSION, count, prepare

MODELS = {
    "LOW": ("SIMPLE_PINHOLE", 0, 3, 0.8),
    "OPEN": ("OPENCV", 4, 8, 0.8),
    "OPEN5": ("OPENCV", 4, 8, 0.5),
    "FOV": ("FOV", 7, 5, 0.5),
    "FULL": ("FOV", 7, 5, 0.5),
    "RELAX": ("FOV", 7, 5, 0.4),
    "FISH": ("OPENCV_FISHEYE", 5, 8, 0.5),
    "FISH4": ("OPENCV_FISHEYE", 5, 8, 0.4),
    "FISHR": ("RADIAL_FISHEYE", 9, 5, 0.4),
    "FISHG": ("OPENCV_FISHEYE", 5, 8, 0.4),
    "FULLG": ("FOV", 7, 5, 0.5),
    "LOWG": ("SIMPLE_PINHOLE", 0, 3, 0.8),
}


def estimate(src, colmap, variant="LOW"):
    model_name, model_id, params, init = MODELS[variant]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        images = root / "images"
        sparse = root / "sparse"
        adjusted = root / "adjusted"
        sparse.mkdir()
        adjusted.mkdir()
        row = {"sequence": src.name}
        if variant in ("FULL", "FULLG"):
            paths = sorted(src.glob("*.png"))
            if len(paths) != 32:
                raise ValueError("Need 32 PNGs")
            images.mkdir()
            for i, path in enumerate(paths):
                im = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                h, w = im.shape[:2]
                if i == 0:
                    row.update(width=w, height=h, resized_width=w, resized_height=h)
                if (w, h) != (row["width"], row["height"]) or not cv2.imwrite(
                    str(images / f"{i:03}.png"), im
                ):
                    raise ValueError("Inconsistent images")
        else:
            prepare(src, images, row)

        def run(tool, **flags):
            if tool != "bundle_adjuster":
                flags["database_path"] = root / "input.db"
            cmd = [colmap, tool, "--default_random_seed", "0", "--log_target", "stderr"]
            for flag, value in flags.items():
                cmd.extend(["--" + flag.replace("__", "."), str(value)])
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env={
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": "",
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                },
                timeout=1800,
            )
            if proc.returncode and not (
                tool == "mapper" and "failed to create any sparse model" in proc.stdout.lower()
            ):
                raise RuntimeError(proc.stdout[-900:])

        init_flags = {}
        # The fisheye verifier in COLMAP needs a focal prior.
        # A default_focal_length_factor alone does not mark one as supplied.
        if model_id in (5, 7, 9):
            w0, h0 = row["resized_width"], row["resized_height"]
            f0 = max(w0, h0) * init
            extra = "0.9" if model_id == 7 else "0,0,0,0"
            init_flags["ImageReader__camera_params"] = f"{f0},{f0},{w0 / 2},{h0 / 2},{extra}"
            if model_id == 9:
                init_flags["ImageReader__camera_params"] = f"{f0},{w0 / 2},{h0 / 2},0,0"
        run(
            "feature_extractor",
            image_path=images,
            ImageReader__single_camera=1,
            ImageReader__camera_model=model_name,
            ImageReader__default_focal_length_factor=init,
            **init_flags,
            FeatureExtraction__use_gpu=0,
            FeatureExtraction__num_threads=1,
        )
        run(
            "exhaustive_matcher",
            FeatureMatching__use_gpu=0,
            FeatureMatching__num_threads=1,
            TwoViewGeometry__random_seed=0,
            **({"FeatureMatching__guided_matching": 1} if variant.endswith("G") else {}),
        )
        run(
            "mapper",
            image_path=images,
            output_path=sparse,
            Mapper__num_threads=1,
            Mapper__random_seed=0,
            Mapper__ba_use_gpu=0,
            Mapper__init_min_tri_angle=3
            if variant in ("LOW", "RELAX", "FISH4", "FISHR", "FISHG", "LOWG")
            else 16,
            Mapper__init_min_num_inliers=50
            if variant in ("LOW", "RELAX", "FISH4", "FISHR", "FISHG", "LOWG")
            else 100,
            Mapper__ba_refine_focal_length=1,
            Mapper__ba_refine_principal_point=0,
        )
        components = [
            (count(p / "images.bin"), count(p / "points3D.bin"), -int(p.name), p)
            for p in sparse.iterdir()
            if p.name.isdigit()
        ]
        if not components:
            return [
                {**row, "camera_model": label, "status": "no_model", "registered": 0}
                for label in (variant, variant + "_BA")
            ]
        registered, _, _, best = max(components)
        run(
            "bundle_adjuster",
            input_path=best,
            output_path=adjusted,
            BundleAdjustment__refine_principal_point=1,
            BundleAdjustment__refine_focal_length=1,
            BundleAdjustmentCeres__min_num_residuals_for_cpu_multi_threading=2147483647,
        )
        rows = []
        for path, label in [(best, variant), (adjusted, variant + "_BA")]:
            n, _, model, w, h, *values = struct.unpack(
                f"<QIiQQ{params}d", (path / "cameras.bin").read_bytes()
            )
            if n != 1 or model != model_id:
                raise ValueError("Unexpected camera model")
            if model in (0, 9):
                values = [values[0], *values]
            fx, fy, cx, cy, *dist = values
            k1, k2, p1, p2 = dist if model == 4 else (0.0,) * 4
            omega = dist[0] if model == 7 else ""
            if model == 9:
                k1, k2 = dist
            if model == 5:
                k1, k2, _, _ = dist
                row.update(k3=dist[2], k4=dist[3])
            sx, sy = row["width"] / w, row["height"] / h
            rows.append(
                dict(
                    **row,
                    camera_model=label,
                    status="ok",
                    registered=registered,
                    fx=fx * sx,
                    fy=fy * sy,
                    cx=cx * sx - 0.5,
                    cy=cy * sy - 0.5,
                    k1=k1,
                    k2=k2,
                    p1=p1,
                    p2=p2,
                    omega=omega,
                )
            )
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("--colmap", default="colmap")
    parser.add_argument("--variant", choices=MODELS, default="LOW")
    args = parser.parse_args()
    if not subprocess.check_output(
        [args.colmap, "-h"], text=True, stderr=subprocess.STDOUT
    ).startswith("COLMAP " + VERSION + " "):
        parser.error(f"Use COLMAP {VERSION}")
    cv2.setNumThreads(1)
    writer = csv.DictWriter(
        sys.stdout,
        (
            "sequence",
            "camera_model",
            "status",
            "registered",
            "width",
            "height",
            "fx",
            "fy",
            "cx",
            "cy",
            "k1",
            "k2",
            "p1",
            "p2",
            "omega",
            *(["k3", "k4"] if MODELS[args.variant][1] == 5 else []),
        ),
        extrasaction="ignore",
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(estimate(args.images, args.colmap, args.variant))


if __name__ == "__main__":
    main()
