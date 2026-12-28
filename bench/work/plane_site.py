"""Re-run the plane selection arm and build the paired crop explorer."""

import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from crop import predict

from tiltcal.diagnostics import check_projection
from tiltcal.session import html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("table", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(2)
    sessions = []
    folders = [f for f in (args.root / "HomoTT12").iterdir() if f.is_dir()]
    for folder in sorted(folders, key=lambda f: (f.name != "SamsungFront", f.name)):
        for crop in (True, False):
            result = predict(folder, crop, "select")
            sessions.append((folder.name, "crop" if crop else "full", result))
        print(folder.name, flush=True)
    references = json.loads((args.root / "HomoTT/calib_data.json").read_text())
    with args.table.open() as f:
        scores = {(r["camera"], r["condition"], r["method"]): r for r in csv.DictReader(f)}
    entries = []
    for name, mode, result in sessions:
        m = references[name]
        row = scores[name, mode, "select"]
        assert abs(np.mean(result["params"][:2]) - float(row["f_px"])) < 1e-5
        k = np.array(m["K"])
        k[0, 2] -= int(row["left_px"])
        source = dict(
            image_width=result["width"],
            image_height=result["height"],
            camera_matrix=dict(data=k.ravel().tolist()),
            distortion_model="plumb_bob",
            distortion_coefficients=dict(data=m["distortion_coeffs"][0]),
        )
        try:
            p, _ = check_projection(result, reference=source)
            result["projection"]["reference"] = p["reference"]
        except ValueError:
            result["projection"]["reference"] = None
        condition = "Original" if mode == "full" else f"Left crop · {row['left_px']} px"
        message = f"Scored after fitting · focal difference {float(row['error_pct']):.2f}% · center difference {float(row['center_px']):.2f} px"
        if result["projection"]["reference"]:
            message += f" · max reference difference {result['projection']['reference']['max_mm']:.2f} mm at Z = 500 mm"
        entries.append(
            dict(
                name=f"HomoTT / {name} / {condition}",
                result=result,
                note="Book · grayscale inputs",
                benchmark=message,
            )
        )
    assert len(entries) == 30
    args.out.write_text(html(dict(schema="tiltcal.session.v1", cameras=entries)), encoding="utf-8")


if __name__ == "__main__":
    main()
