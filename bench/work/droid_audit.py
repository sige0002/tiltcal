"""Optional checks of camera IDs, capture timing and available stereo counterparts."""

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import cv2
import h5py
import numpy as np
from droid_prepare import BUCKET, episodes, fetch, url, video


def check_roles(item):
    # Keep only camera metadata in memory. Do not save operator information.
    with urlopen(BUCKET + quote(item["metadata"]), timeout=30) as response:
        metadata = json.load(response)
    if metadata["uuid"] != item["uuid"] or not metadata["success"]:
        raise ValueError(f"Unexpected episode metadata for {item['lab']}")
    for role, camera in item["cameras"].items():
        filename = f"recordings/MP4/{camera['serial']}.mp4"
        if str(metadata[f"{role}_cam_serial"]) != camera["serial"]:
            raise ValueError(f"Unexpected serial for {item['lab']} {role}")
        if not metadata[f"{role}_mp4_path"].endswith(filename):
            raise ValueError(f"Unexpected view for {item['lab']} {role}")


def timing(item, dest):
    path = fetch(url(item, "trajectory.h5"), dest / "trajectory.h5", item["trajectory_sha256"])
    stamps = {}
    motion = {}
    with h5py.File(path, "r") as h:
        for role, camera in item["cameras"].items():
            serial = camera["serial"]
            stamps[role] = np.asarray(
                h[f"observation/timestamp/cameras/{serial}_estimated_capture"],
                dtype=np.int64,
            )
            xyz = np.asarray(h[f"observation/camera_extrinsics/{serial}_left"])[:, :3]
            motion[role] = float(np.linalg.norm(np.ptp(xyz, axis=0)))
    spread = np.ptp(np.stack(list(stamps.values())), axis=0)
    return {
        role: {
            "h5_rows": len(ts),
            "estimated_hz": round(1000 * (len(ts) - 1) / int(ts[-1] - ts[0]), 3),
            "capture_spread_median_ms": float(np.median(spread)),
            "capture_spread_max_ms": int(spread.max()),
            "logged_xyz_box_diagonal_m": round(motion[role], 5),
        }
        for role, ts in stamps.items()
    }


def stereo(item, role, mono, dest):
    camera = item["cameras"][role]
    if not camera["stereo_sha256"]:
        return {"closest_stereo_view": "unavailable"}
    source = fetch(
        url(item, f"recordings/MP4/{camera['serial']}-stereo.mp4"),
        dest / f"{role}-stereo.mp4",
        camera["stereo_sha256"],
    )
    n, width = item["frames"], camera["width"]
    indices = {0, n // 2, n - 1}
    names = ("left", "right", "left_180", "right_180")
    errors = []
    a, b = cv2.VideoCapture(str(mono)), cv2.VideoCapture(str(source))
    try:
        for cap in (a, b):
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        for i in range(n):
            if not a.grab() or not b.grab():
                raise ValueError(f"Unexpected frame count for {mono}")
            if i in indices:
                ok1, color = a.retrieve()
                ok2, pair = b.retrieve()
                if not ok1 or not ok2 or pair.shape[:2] != (camera["height"], 2 * width):
                    raise ValueError(f"Cannot compare the stereo counterpart of {mono}")
                left, right = pair[:, :width], pair[:, width:]
                options = (left, right, cv2.flip(left, -1), cv2.flip(right, -1))
                errors.append([cv2.absdiff(color, img).mean() for img in options])
        if a.grab() or b.grab():
            raise ValueError(f"Unexpected extra frames for {mono}")
    finally:
        a.release()
        b.release()
    scores = np.mean(errors, axis=0)
    fields = {f"mae_{key}": round(float(score), 4) for key, score in zip(names, scores)}
    return {
        "closest_stereo_view": names[int(np.argmin(scores))],
        "all_three_agree": len(set(np.argmin(errors, axis=1))) == 1,
        **fields,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("droid"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    rows = []
    for item in episodes():
        lab = item["lab"]
        print(lab, flush=True)
        dest = args.root / "audit" / lab
        check_roles(item)
        statistics = timing(item, dest)
        for role, camera in item["cameras"].items():
            mono = video(args.root, item, role)
            cap = cv2.VideoCapture(str(mono))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
            finally:
                cap.release()
            rows.append(
                {
                    "lab": lab,
                    "group": item["group"],
                    "camera": role,
                    "serial": camera["serial"],
                    "frames": item["frames"],
                    "width": camera["width"],
                    "height": camera["height"],
                    "container_fps": fps,
                    **statistics[role],
                    **stereo(item, role, mono, dest),
                }
            )
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.root / "droid_audit.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
