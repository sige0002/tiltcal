"""Verify the grayscale inputs seen from MP4 and the lossless color export."""

import csv
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from tiltcal.frames import _read


def main(root):
    cv.setNumThreads(2)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["sequence", "frames", "color_max", "gray_max", "gray_changed_fraction"])
    for path in sorted((root / "cache").glob("*/*.mp4")):
        if path.stem not in ("ext1", "ext2", "wrist"):
            continue
        name = path.parent.name + "-" + path.stem
        folder = root / "inputs" / name
        maximum = changed = count = 0
        capture = cv.VideoCapture(str(path))
        capture.set(cv.CAP_PROP_ORIENTATION_AUTO, 0)
        idx = 0
        try:
            for number, (label, image) in enumerate(_read(path, 32), 1):
                file = folder / f"{int(label):06}.png"
                while idx <= int(label):
                    assert capture.grab()
                    idx += 1
                ok, bgr = capture.retrieve()
                assert ok and np.array_equal(bgr, cv.imread(str(file)))
                diff = cv.absdiff(image, cv.imread(str(file), cv.IMREAD_GRAYSCALE))
                maximum = max(maximum, int(diff.max()))
                changed += np.count_nonzero(diff)
                count += diff.size
            assert number == 32
            writer.writerow([name, number, 0, maximum, changed / count])
        finally:
            capture.release()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
