"""Measure ray changes on images resized by the official openpi_client PIL helper."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import PIL
from openpi_client import image_tools
from PIL import Image

from tiltcal import Camera, reframe

# Source size, crop rectangle, network input size. All sizes use (width, height).
CASES = {
    "landscape": ((1280, 720), (0, 0, 1280, 720), (224, 224)),
    "odd": ((672, 376), (0, 0, 672, 376), (224, 224)),
    "crop": ((1280, 720), (13, 17, 1249, 669), (224, 224)),
    "portrait": ((480, 640), (19, 13, 415, 607), (224, 224)),
    "float": ((302, 189), (0, 0, 302, 189), (224, 224)),
}


def chart(size, crop):
    """Render nine separated spots at known source pixel coordinates."""
    x, y, w, h = crop
    image = np.zeros((size[1], size[0], 3), np.uint8)
    image[..., 0] = 255  # identifies the entire non-padded region
    sigma = min(w, h) / 45
    points = []
    for row, col in np.ndindex(3, 3):
        u = x + (col + 0.5) * w / 3 - 0.5
        v = y + (row + 0.5) * h / 3 - 0.5
        points.append((u, v))
        a, b = int(u - 4 * sigma), int(v - 4 * sigma)
        n = int(8 * sigma) + 2
        j, i = np.ogrid[b : b + n, a : a + n]
        d2 = (i - u) ** 2 + (j - v) ** 2
        image[b : b + n, a : a + n, 1] = np.rint(255 * np.exp(-d2 / (2 * sigma**2)))
    return image[y : y + h, x : x + w], np.asarray(points)


def locate(image):
    """Read the actual content rectangle and intensity centroids from output pixels."""
    v, u = np.nonzero(image[..., 0])
    left, top = u.min(), v.min()
    w, h = np.ptp(u) + 1, np.ptp(v) + 1
    v, u = np.nonzero(image[..., 1])
    weights = image[v, u, 1].astype(float)
    regions = ((v - top) * 3 // h) * 3 + (u - left) * 3 // w
    centers = []
    for i in range(9):
        keep = regions == i
        centers.append(np.average(np.c_[u[keep], v[keep]], axis=0, weights=weights[keep]))
    return np.array([left, top]), np.array([w, h]), np.asarray(centers)


def evaluate(size, crop, target):
    width, height = size
    f = 0.62 * max(size)
    K = [[f, 0, 0.48 * width], [0, f, 0.51 * height], [0, 0, 1]]
    source = Camera(K, np.zeros(5), size)
    view = reframe(source, crop=crop, letterbox=target)
    image, expected = chart(size, crop)
    resized = image_tools.resize_with_pad(image, height=target[1], width=target[0])
    origin, content, observed = locate(resized)
    np.testing.assert_array_equal(view.valid_mask(), resized[..., 0] > 0)
    truth = source.rays(expected)

    def error(rays):
        # Maximum transverse displacement at optical depth Z = 500 mm.
        return 500 * np.linalg.norm(rays[:, :2] - truth[:, :2], axis=1).max()

    def baseline(scale, pad, shift):
        # All controls know the crop and undo the preprocessing manually.
        uv = (observed - pad + shift) / scale + crop[:2] - shift
        return source.rays(uv)

    shape = np.asarray(crop[2:])
    direct = target / shape
    ideal = direct.min()
    actual = content / shape
    manual = baseline(actual, origin, 0.5)
    calibrated = view.rays(observed)
    np.testing.assert_allclose(500 * calibrated, 500 * manual, rtol=0, atol=1e-9)
    residual = np.linalg.norm(view.to_output(expected) - observed, axis=1).max()
    return (
        error(baseline(direct, 0, 0)),
        error(baseline(ideal, (target - shape * ideal) / 2, 0.5)),
        error(baseline(actual, origin, 0)),
        error(calibrated),
        residual,
    )


def verify_rgb(path):
    """Rebuild a 224×224 observation with only the geometry supplied by reframe."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    # Only the input dimensions matter in this pixel comparison.
    view = reframe(Camera(np.eye(3), np.zeros(5), rgb.size), letterbox=(224, 224))
    actual = image_tools.resize_with_pad(np.asarray(rgb), height=224, width=224)
    expected = np.zeros_like(actual)
    x, y, w, h = view.valid_roi
    expected[y : y + h, x : x + w] = rgb.resize(view.resize, Image.BILINEAR)
    np.testing.assert_array_equal(expected, actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="*", type=Path, help="optional images for RGB comparison")
    args = parser.parse_args()
    print("Pillow", PIL.__version__, "NumPy", np.__version__)
    print(
        "image_tools.py SHA256", hashlib.sha256(Path(image_tools.__file__).read_bytes()).hexdigest()
    )
    print("case,direct_mm,ideal_mm,integer_no_half_mm,reframe_mm,centroid_px")
    for name, case in CASES.items():
        print(name, *(f"{value:.5f}" for value in evaluate(*case)), sep=",")
    for path in args.images:
        verify_rgb(path)
    if args.images:
        print(f"All RGB values matched for {len(args.images)} images.")
