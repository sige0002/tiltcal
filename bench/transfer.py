"""Evaluate TiltCal on every non-Book, non-calibration scene in HomoTT."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# The settings used for the recorded CPU experiment.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import cv2  # noqa: E402 - limit numerical threads before importing
import numpy as np  # noqa: E402

import tiltcal  # noqa: E402

SCENES = ("Boats", "Floor", "Facade", "Papers", "Asphalt")
BOOK_DEV = {"DellWide", "SamsungGlossyFront"}
CALIBRATION = "HomoTT/sym_scenes/calib_data.json"
META_SHA256 = "cfd8adb3fc56fd290f4c67250f38cf3e9c3e8b321dc022c383ba7e5a45e046a8"
SUCCESS = {"clear", "warning"}


def cases(archive):
    with zipfile.ZipFile(archive) as z:
        metadata = z.read(CALIBRATION)
        if hashlib.sha256(metadata).hexdigest() != META_SHA256:
            raise ValueError("Expected the calibration table from Zenodo record 14638904.")
        calibrations = json.loads(metadata)
        files = [name for name in z.namelist() if not name.endswith("/")]
    for scene in SCENES:
        for camera, calibration in sorted(calibrations.items()):
            prefix = f"HomoTT/sym_scenes/{camera}/{scene}/"
            names = sorted(name for name in files if name.startswith(prefix))
            yield archive, scene, camera, calibration, names


def prepare(z, directory, names, indices, calibration):
    """Match the reference loader's portrait convention, preserving image scale."""
    digest = hashlib.sha256()
    for i in indices:
        raw = z.read(names[i])
        digest.update(hashlib.sha256(raw).digest())
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable image {names[i]}")
        if image.shape[0] > image.shape[1]:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        if image.shape[:2] != (calibration["height"], calibration["width"]):
            raise ValueError(f"Unexpected resolution {image.shape[:2]} for {names[i]}")
        if not cv2.imwrite(str(directory / f"{i:03}.png"), image, [cv2.IMWRITE_PNG_COMPRESSION, 0]):
            raise OSError(f"Cannot write decoded image {names[i]}")
    return digest.hexdigest()


def evaluate(case):
    cv2.setNumThreads(2)
    archive, scene, camera, calibration, names = case
    n = len(names)
    indices = np.rint(np.linspace(0, n - 1, min(12, n))).astype(int)
    ref = float(calibration["focal"])
    row = {
        "scene": scene,
        "camera": camera,
        "book_group": "dev" if camera in BOOK_DEV else "test",
        "available_frames": n,
        "indices": " ".join(map(str, indices)),
        "source_sha256": "",
        "status": "missing",
        "f_ref_px": ref,
        "f_est_px": None,
        "abs_rel_pct": None,
        "matched_including_reference": None,
        "median_transfer_px": None,
        "p90_transfer_px": None,
        "flags": "",
        "failure": "",
    }
    if not n:
        return row
    # Input corruption is a reproduction error. Let the caller see it instead of
    # charging it to the estimator or silently changing the sample.
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with zipfile.ZipFile(archive) as z:
            row["source_sha256"] = prepare(z, folder, names, indices, calibration)
        try:
            fit = tiltcal.calibrate(folder, frames=12)
            f = float(fit["params"][0])
            if not np.isfinite(f) or f <= 0:
                raise ValueError("Invalid estimated focal length")
        except (
            tiltcal.Insufficient,
            ValueError,
            np.linalg.LinAlgError,
            cv2.error,
        ) as exc:
            row["status"] = "failure"
            row["failure"] = f"{type(exc).__name__}: {exc}"
            return row
    row.update(
        status="warning" if fit["flags"] else "clear",
        f_est_px=f,
        abs_rel_pct=100 * abs(f - ref) / ref,
        matched_including_reference=1 + len(fit["views"]),
        median_transfer_px=float(fit["median_px"]),
        p90_transfer_px=float(fit["p90_px"]),
        flags=" | ".join(fit["flags"]),
    )
    return row


def summary(rows):
    """One observation per camera ID and scene. Warnings remain in error metrics."""
    estimates = [row for row in rows if row["status"] in SUCCESS]
    errors = [row["abs_rel_pct"] for row in estimates]
    clear = [row["abs_rel_pct"] for row in estimates if row["status"] == "clear"]
    fixed = [row["fixed_abs_rel_pct"] for row in rows if row["status"] != "missing"]
    paired = [row["fixed_abs_rel_pct"] for row in estimates]
    return {
        "slots": len(rows),
        "missing": sum(row["status"] == "missing" for row in rows),
        "available": sum(row["status"] != "missing" for row in rows),
        "failure": sum(row["status"] == "failure" for row in rows),
        "returned": len(estimates),
        "warning": len(estimates) - len(clear),
        "clear": len(clear),
        "median_abs_rel_pct": float(np.median(errors)) if errors else None,
        "p90_abs_rel_pct": float(np.percentile(errors, 90)) if errors else None,
        "within_5pct": sum(error <= 5 for error in errors),
        "clear_within_5pct": sum(error <= 5 for error in clear),
        "clear_over_10pct": sum(error > 10 for error in clear),
        "fixed_median_abs_rel_pct": float(np.median(fixed)) if fixed else None,
        "fixed_within_5pct": sum(error <= 5 for error in fixed),
        "fixed_on_returned_median_abs_rel_pct": float(np.median(paired)) if paired else None,
        "lower_error_than_fixed": sum(e < base for e, base in zip(errors, paired)),
    }


def save(rows, output, archive):
    with zipfile.ZipFile(archive) as z:
        calibrations = json.loads(z.read(CALIBRATION))
    for row in rows:
        ref = calibrations[row["camera"]]
        f = 0.8 * max(ref["width"], ref["height"])
        row["fixed_f_px"] = f if row["available_frames"] else None
        row["fixed_abs_rel_pct"] = (
            100 * abs(f - ref["focal"]) / ref["focal"] if row["available_frames"] else None
        )
    rows = sorted(rows, key=lambda row: (SCENES.index(row["scene"]), row["camera"]))
    if len(rows) != 75 or len({(r["scene"], r["camera"]) for r in rows}) != 75:
        raise ValueError("Expected 75 distinct camera and scene combinations")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "transfer.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    metrics = {"all": summary(rows)}
    for scene in SCENES:
        metrics[scene] = summary([row for row in rows if row["scene"] == scene])
    for group in ("dev", "test"):
        metrics[f"book_{group}"] = summary([row for row in rows if row["book_group"] == group])
    (output / "transfer.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(json.dumps(metrics["all"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="Original HomoTT.zip from Zenodo record 14638904"
    )
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("transfer-results"))
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        rows = []
        for row in workers.map(evaluate, cases(args.archive)):
            rows.append(row)
            print(
                f"{len(rows)}/75 {row['scene']} {row['camera']} {row['status']}",
                flush=True,
            )
    save(rows, args.output, args.archive)


if __name__ == "__main__":
    main()
