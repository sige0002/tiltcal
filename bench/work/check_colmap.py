"""Cross-check two post-hoc examples against COLMAP's own text export and analyzer."""

import argparse
import csv
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
from colmap_control import VERSION, estimate


def verify_output(seq, model, work, exe, saved):
    settings = SimpleNamespace(
        colmap=exe, model=model, threads=1, timeout=300, logs=None, view_graph=False
    )
    row = estimate(seq, settings, work)
    if row["status"] != "ok":
        raise RuntimeError(f"Cannot export {seq.name} {model}, status={row['status']}")
    selected = work / "sparse" / row["model_id"]
    text = work / "text"
    text.mkdir()
    subprocess.run(
        [
            exe,
            "model_converter",
            "--input_path",
            selected,
            "--output_path",
            text,
            "--output_type",
            "TXT",
            "--log_target",
            "stderr",
        ],
        check=True,
        timeout=300,
    )
    data = (text / "cameras.txt").read_text().splitlines()
    cameras = [line.split() for line in data if line and not line.startswith("#")]
    if len(cameras) != 1:
        raise ValueError("Expected one camera in the text export")
    _, kind, w, h, f, cx, cy, *params = cameras[0]
    sx, sy = row["width"] / int(w), row["height"] / int(h)
    exported = (
        float(f) * sx,
        float(f) * sy,
        float(cx) * sx - 0.5,
        float(cy) * sy - 0.5,
        float(params[0]) if params else 0.0,
    )
    fields = ("fx", "fy", "cx", "cy", "k1")
    if kind != model or any(
        not math.isclose(row[k], v, rel_tol=1e-10, abs_tol=1e-12)
        for k, v in zip(fields, exported, strict=True)
    ):
        raise ValueError("COLMAP text export differs from the binary reader")
    report = subprocess.check_output(
        [exe, "model_analyzer", "--path", selected, "--log_target", "stderr"],
        stderr=subprocess.STDOUT,
        text=True,
        timeout=300,
    )
    parsed = re.search(r"Mean reprojection error:\s*([0-9.eE+-]+)px", report)
    if not parsed:
        raise ValueError("Could not parse COLMAP reprojection error")
    for field, key in (("Registered images", "registered"), ("Points", "points3d")):
        count = re.search(field + r":\s*(\d+)", report)
        if not count or int(count[1]) != row[key]:
            raise ValueError(f"COLMAP analyzer and reader disagree for {key}")
    same_fit = all(
        math.isclose(row[k], float(saved[k]), rel_tol=1e-7, abs_tol=1e-9)
        for k in (*fields, "registered", "points3d")
    )
    return {
        "sequence": seq.name,
        "camera_model": model,
        "registered": row["registered"],
        "points3d": row["points3d"],
        "working_width": w,
        "working_height": h,
        "text_f_working_px": f,
        "mean_reprojection_working_px": parsed[1],
        "f_px": row["f_px"],
        "matches_saved_fit": same_fit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="DROID inputs directory")
    parser.add_argument("--colmap", default="colmap")
    args = parser.parse_args()
    version = subprocess.check_output([args.colmap, "-h"], text=True, stderr=subprocess.STDOUT)
    if not version.startswith("COLMAP " + VERSION + " "):
        parser.error(f"Use COLMAP {VERSION}")
    cv2.setNumThreads(1)
    with Path(__file__).with_name("colmap_1t.csv").open(newline="") as f:
        saved = {(r["sequence"], r["camera_model"]): r for r in csv.DictReader(f)}
    writer = None
    for name in ("CLVR-wrist", "PennPAL-wrist"):
        for lens in ("SIMPLE_RADIAL", "SIMPLE_PINHOLE"):
            with tempfile.TemporaryDirectory() as tmp:
                row = verify_output(
                    args.inputs / name, lens, Path(tmp), args.colmap, saved[name, lens]
                )
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
