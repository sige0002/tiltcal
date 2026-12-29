"""Redetect TUM corners before and after the OpenPI PIL resize. See REAL.md."""

import argparse
import csv
import hashlib
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np
import PIL
from openpi_client import image_tools

from tiltcal import Camera, reframe
from tiltcal.board import corners

REFERENCES = Path(__file__).resolve().parents[1] / "indoor" / "references.csv"
ARCHIVES = {
    "fr1": "708518afb94b0e30664129dd05830502e2eb706baca0bb851e35102137c8c1ce",
    "fr2": "5fe7474cbc869fffcba749ca12a14da015f52d3abdb52534986e304cb33e1f81",
}
HELPER = "d48b4bd7f44e79fe6db8a8e07c9161144fa250be686e1245014a8b47e6171977"
CROPS = {"full": (0, 0, 640, 480), "odd": (11, 9, 619, 457)}
SIZE = (224, 224)
GRID = (8, 6)
Z_MM = 500


def source_camera(name):
    with REFERENCES.open(newline="") as f:
        row = next(r for r in csv.DictReader(f) if r["sequence"] == f"freiburg{name[-1]}_xyz")
    fx, fy, cx, cy = (float(row[k]) for k in ("fx", "fy", "cx", "cy"))
    d = [float(row[k]) for k in ("k1", "k2", "p1", "p2", "k3")]
    size = int(row["width"]), int(row["height"])
    return Camera([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], d, size)


def images(cache, name, size):
    path = cache / f"{name}_rgb_calibration.tgz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVES[name]:
        raise ValueError(f"Unexpected archive digest for {path.name}")
    with tarfile.open(path, "r:gz") as tar:
        for entry in tar:
            if not entry.isfile() or not entry.name.endswith(".png"):
                continue
            data = np.frombuffer(tar.extractfile(entry).read(), np.uint8)
            bgr = cv.imdecode(data, cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
            if bgr is None or bgr.shape[:2] != size[::-1]:
                raise ValueError(f"Unexpected input image {entry.name}")
            yield entry.name, cv.cvtColor(bgr, cv.COLOR_BGR2RGB)


def resize(rgb):
    return image_tools.resize_with_pad(rgb, height=SIZE[1], width=SIZE[0])


def controls(view, crop):
    # Measure placement from the actual helper, independently of reframe.
    w, h = crop[2:]
    white = np.full((h, w, 3), 255, dtype=np.uint8)
    valid = resize(white)[..., 0] != 0
    v, u = np.nonzero(valid)
    origin = np.array([u.min(), v.min()])
    content = np.array([np.ptp(u), np.ptp(v)]) + 1
    np.testing.assert_array_equal(view.crop, crop)
    np.testing.assert_array_equal(valid, view.valid_mask())
    np.testing.assert_array_equal([*origin, *content], view.valid_roi)
    direct = np.divide(SIZE, (w, h))
    ideal = np.repeat(min(direct), 2)
    actual = content / (w, h)
    # Each control receives the true crop. Differences are scale, offset and
    # whether the scale is applied to a coordinate shifted by half a pixel.
    return {
        "direct": (direct, np.zeros(2), 0.0),
        "ideal": (ideal, (SIZE - ideal * (w, h)) / 2, 0.5),
        "integer": (actual, origin, 0.0),
        "manual": (actual, origin, 0.5),
    }


def match(source, observed):
    """Align row and column order using only the detected board directions."""
    a, b = (uv.reshape(GRID[1], GRID[0], 2) for uv in (source, observed))
    flips = 0
    for axis in (0, 1):
        u, v = (np.diff(grid, axis=axis).mean(axis=(0, 1)) for grid in (a, b))
        dot = u @ v
        if abs(dot) <= 0.5 * np.linalg.norm(u) * np.linalg.norm(v):
            return None, None
        if dot < 0:
            b = np.flip(b, axis=axis)
            flips |= 1 << axis
    return np.ascontiguousarray(b.reshape(-1, 2)), flips


def pair(view, source, observed):
    if source is None:
        return ("both_missed" if observed is None else "source_only_missed"), None, None
    if observed is None:
        return "output_only_missed", None, None
    matched, flips = match(source, observed)
    if matched is None:
        return "ambiguous", None, None
    local = source - view.crop[:2] + 0.5
    if (local < 0).any() or (local >= view.crop[2:]).any() or not view.contains(matched).all():
        return "outside", None, None
    return "paired", matched, flips


def errors(predicted, observed, rays, reference):
    px = np.linalg.norm(predicted - observed, axis=1)
    cross = np.linalg.norm(np.cross(rays, reference), axis=1)
    angle = np.degrees(np.arctan2(cross, (rays * reference).sum(axis=1)))
    mm = Z_MM * np.linalg.norm(rays[:, :2] - reference[:, :2], axis=1)
    return np.column_stack((px, angle, mm))


def compare(view, methods, source, observed):
    camera = view.source
    reference = camera.rays(source)
    predicted = view.to_output(source)
    recovered = view.rays(observed)
    for name, (scale, pad, shift) in methods.items():
        projected = (source - view.crop[:2] + shift) * scale + pad - shift
        k = camera.K.copy()
        k[0, 0] *= scale[0]
        k[1, 1] *= scale[1]
        k[:2, 2] = (k[:2, 2] - view.crop[:2] + shift) * scale + pad - shift
        rays = Camera(k, camera.distortion, SIZE).rays(observed)
        if name == "manual":
            np.testing.assert_allclose(k, view.camera.K, rtol=0, atol=1e-10)
            np.testing.assert_allclose(projected, predicted, rtol=0, atol=1e-10)
            delta_mm = Z_MM * np.linalg.norm(rays - recovered, axis=1)
            np.testing.assert_allclose(delta_mm, 0, rtol=0, atol=1e-9)
        yield name, errors(projected, observed, rays, reference)
    yield "reframe", errors(predicted, observed, recovered, reference)


def detect(rgb):
    uv = corners(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), GRID)
    if uv is None:
        return None
    if uv.shape != (GRID[0] * GRID[1], 2) or not np.isfinite(uv).all():
        raise ValueError("Non-finite or incomplete corner detection")
    return uv.astype(float)


def measure(cache, name, verbose):
    camera = source_camera(name)
    views = {key: reframe(camera, crop=crop, letterbox=SIZE) for key, crop in CROPS.items()}
    methods = {key: controls(view, CROPS[key]) for key, view in views.items()}
    values = {key: defaultdict(list) for key in views}
    counts = {key: Counter() for key in views}
    for path, rgb in images(cache, name, camera.size):
        source = detect(rgb)
        for key, view in views.items():
            x, y, w, h = CROPS[key]
            observed = detect(resize(rgb[y : y + h, x : x + w]))
            count = counts[key]
            count["images"] += 1
            reason, matched, flips = pair(view, source, observed)
            count[reason] += 1
            if reason != "paired":
                if verbose:
                    print(name, key, path, reason, file=sys.stderr)
                continue
            count["reversed_both"] += int(flips == 3)
            count["reversed_one"] += int(flips in (1, 2))
            for method, error in compare(view, methods[key], source, matched):
                values[key][method].append(error)

    for key, totals in counts.items():
        labels = (
            "images",
            "source_only_missed",
            "output_only_missed",
            "both_missed",
            "ambiguous",
            "outside",
            "paired",
            "reversed_both",
            "reversed_one",
        )
        if not totals["paired"]:
            raise ValueError(f"No paired boards in {name}/{key}")
        for method, batches in values[key].items():
            row = dict(camera=name, crop=key, method=method)
            row.update({label: totals[label] for label in labels})
            sample = np.vstack(batches)
            row["points"] = len(sample)
            for unit, column in zip(("px", "deg", "mm"), sample.T, strict=True):
                for label, p in (("median", 50), ("p95", 95), ("max", 100)):
                    row[f"{label}_{unit}"] = f"{np.percentile(column, p):.7f}"
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="directory containing both TUM .tgz archives")
    parser.add_argument("--verbose", action="store_true", help="list unpaired views on stderr")
    args = parser.parse_args()
    if hashlib.sha256(Path(image_tools.__file__).read_bytes()).hexdigest() != HELPER:
        raise ValueError("Use the pinned OpenPI PIL helper described in REAL.md")
    print(
        "OpenCV",
        cv.__version__,
        "NumPy",
        np.__version__,
        "Pillow",
        PIL.__version__,
        file=sys.stderr,
    )
    cv.setNumThreads(1)
    rows = [row for name in ARCHIVES for row in measure(args.cache, name, args.verbose)]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
