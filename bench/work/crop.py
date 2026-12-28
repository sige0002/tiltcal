"""Paired planar stress test, using the original HomoTT Book sample and a left crop."""

import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from tiltcal import Insufficient, analyze, calibrate


def predict(folder, crop, mode):
    def frames():
        for i, path in enumerate(sorted(folder.glob("*.png"))):
            image = cv.imread(str(path), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
            cut = image.shape[1] // 5 if crop else 0
            yield str(i), image[:, cut:]

    if mode == "select":
        return analyze(frames(), frames=12, geometry="plane")
    try:
        r = calibrate(frames(), frames=12, centered=mode == "centered")
        r["model_name"] = "radial2" if mode == "centered" else "radial2+center"
        r["status"] = "review" if r["flags"] else "candidate"
        return r
    except (Insufficient, np.linalg.LinAlgError) as exc:
        return dict(params=None, status="insufficient", flags=[str(exc)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    p = parser.parse_args()
    cv.setNumThreads(2)
    results = []
    for folder in sorted((p.root / "HomoTT12").iterdir()):
        if not folder.is_dir():
            continue
        assert len(list(folder.glob("*.png"))) == 12
        for crop in (False, True):
            for mode in ("centered", "free", "select"):
                results.append((folder.name, crop, mode, predict(folder, crop, mode)))
        print(folder.name, flush=True)
    assert len(results) == 90
    meta = json.loads((p.root / "HomoTT/calib_data.json").read_text())
    rows = []
    for name, crop, mode, r in results:
        m = meta[name]
        left = m["width"] // 5 if crop else 0
        target = (m["pp"][0] - left, m["pp"][1])
        row = dict(
            camera=name,
            condition="crop" if crop else "full",
            left_px=left,
            method=mode,
            status=r["status"],
            model=r.get("model_name", ""),
            reference_f_px=m["focal"],
            f_px=None,
            error_pct=None,
            center_px=None,
            flags=" | ".join(r["flags"]),
        )
        if r["params"]:
            assert r["width"] == m["width"] - left
            focal = np.mean(r["params"][:2])
            row.update(
                f_px=focal,
                error_pct=100 * abs(focal / m["focal"] - 1),
                center_px=np.linalg.norm(np.array(r["params"][2:4]) - target),
            )
        rows.append(row)
    with p.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
