"""Run the public API on the OpenCV chessboard folders and their MJPEG copies."""

import csv
import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv

from tiltcal import calibrate_board

DIGEST = {
    "left": "9b83acfac89a1ae00425822dac04efc4fe29548e7bdcc9dd847c1d6a89ac1a91",
    "right": "4b32ed487b37f2fea263efe5c200bf8a173a3d433a175dc2bfb9195e9d856d9c",
}


def main(root):
    cv.setNumThreads(1)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "camera",
            "source",
            "status",
            "model",
            "detected",
            "development",
            "retained",
            "held_out",
            "checks",
            "method",
            "median_sq",
            "p95_sq",
            "max_sq",
        ]
    )
    for side, digest in DIGEST.items():
        directory = root / side
        files = sorted(directory.iterdir())
        assert len(files) == 13
        assert hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest() == digest
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "video.avi"
            stream = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"MJPG"), 12, (640, 480))
            if not stream.isOpened():
                raise RuntimeError("An MJPG encoder is required")
            try:
                for image in files:
                    stream.write(cv.imread(str(image)))
            finally:
                stream.release()
            for kind, source in (("jpg", directory), ("mjpg", path)):
                result = calibrate_board(source)
                control, held = result["opencv"], result["holdout"]
                assert control["same_views"] and held["checks"] == control["checks"]
                for method, data in (("opencv", control), ("target", held)):
                    error = data["error"]
                    writer.writerow(
                        [
                            side,
                            kind,
                            result["status"] if method == "target" else data["status"],
                            result["selected_model"] if method == "target" else "brown5",
                            result["detected"],
                            result["development"],
                            len(
                                result["fit"]["rows"] if method == "target" else control["fit_rows"]
                            ),
                            held["usable"],
                            held["checks"],
                            method,
                            *(round(error[key], 7) for key in ("median", "p95", "maximum")),
                        ]
                    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
