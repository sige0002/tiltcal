"""Render a deterministic textured plane through a camera with known intrinsics."""

from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

SIZE = (800, 600)
PARAMS = (685.0, 685.0, 399.5, 299.5, -0.17, 0.055)


def _print():
    rng = np.random.default_rng(379)
    a = np.full((1240, 1640), 240, np.uint8)
    for _ in range(3100):
        x, y = rng.integers([0, 0], [1640, 1240])
        r = int(rng.integers(1, 14))
        cv.circle(a, (x, y), r, int(rng.integers(50, 220)), int(rng.choice([-1, 2, 3])), cv.LINE_AA)
    for i in range(4):
        for j in range(3):
            x, y = 16 + i * 406, 25 + j * 406
            cv.rectangle(a, (x, y), (x + 390, y + 377), 65, 2)
            cv.rectangle(a, (x + 18, y + 14), (x + 370, y + 72), 35, -1)
            name = "ORBIT   /   " + chr(65 + i) + str(j + 1)
            cv.putText(a, name, (x + 36, y + 58), cv.FONT_HERSHEY_DUPLEX, 1.35, 248, 2, cv.LINE_AA)
            center = (x + 203, y + 224)
            for _ in range(6):
                axes = tuple(rng.integers([75, 18], [125, 88]))
                cv.ellipse(a, center, axes, float(rng.uniform(-90, 90)), 0, 360, 72, 2, cv.LINE_AA)
                p = tuple(rng.integers([x + 50, y + 95], [x + 335, y + 346]))
                cv.line(a, p, center, 128, 2, cv.LINE_AA)
                cv.circle(a, p, int(rng.integers(6, 22)), 26, -1, cv.LINE_AA)
            cv.circle(a, center, 15, 245, -1, cv.LINE_AA)
    return cv.GaussianBlur(a, (5, 5), 0.9)


def render(path):
    """Create 12 grayscale images. Return the simulated fx, fy, cx, cy, k1, k2."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    width, height = SIZE
    fx, fy, cx, cy, k1, k2 = PARAMS
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    pixels = np.indices((height, width))[::-1].transpose(1, 2, 0).astype(float)
    xy = cv.undistortPointsIter(
        pixels.reshape(-1, 1, 2),
        k,
        np.array([k1, k2, 0.0, 0.0]),
        None,
        None,
        (cv.TERM_CRITERIA_COUNT, 20, 0.0),
    ).reshape(-1, 2)
    rays = np.c_[xy, np.ones(len(xy))]
    texture = _print()
    angles = [
        (0, 0),
        (20, 7),
        (-28, 10),
        (5, 26),
        (0, -32),
        (-16, -22),
        (9, 14),
        (31, -12),
        (-22, 17),
        (4, -11),
        (18, 23),
        (-27, -23),
    ]
    for i, (x, y) in enumerate(angles):
        R = Rotation.from_euler("xyz", [x, y, 8 * np.sin(i)], degrees=True).as_matrix()
        shift = np.array([0.12 * np.sin(i * 2), 0.07 * np.cos(i), 1.08 + 0.11 * np.sin(i * 0.8)])
        xyz = rays * ((R[:, 2] @ shift) / (rays @ R[:, 2]))[:, None]
        local = ((xyz - shift) @ R[:, :2]) * 755 + [820, 620]
        image = cv.remap(
            texture,
            local.reshape(height, width, 2).astype(np.float32),
            None,
            cv.INTER_LINEAR,
            borderValue=95,
        )
        if not cv.imwrite(str(path / f"view-{i:02}.png"), image):
            raise OSError("Unable to write image")
    return PARAMS
