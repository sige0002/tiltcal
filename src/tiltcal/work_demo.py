"""Render an RGB-D-like scene with three textured surfaces at different depths."""

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from .demo import _print

SIZE = (640, 480)
TRUTH = [528.0, 528.0, 319.5, 239.5, 0.0, 0.0]


def sequence(count=16, fixed=False):
    """An orbit over a tabletop and a stationary control with a moving occluder."""
    width, height = SIZE
    texture = _print()
    fx, fy, cx, cy = TRUTH[:4]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    layers = [
        (texture, 1.5, 2.9, 0, 0),
        (texture[4:405, 405:809], 1.10, 0.40, -0.24, 0.09),
        (texture[412:811, 815:1211], 0.94, 0.32, 0.23, -0.09),
    ]
    for i in range(count):
        theta = 2 * np.pi * i / count if not fixed else 0.0
        R = Rotation.from_euler(
            "xyz", [0.23 * np.sin(2 * theta), 0.30 * np.sin(theta), 0.09 * np.cos(3 * theta)]
        ).as_matrix()
        center = R.T @ [0, 0, 1.24 + 0.08 * np.cos(2 * theta)]
        center = np.array([0.07 * np.sin(3 * theta), 0.04 * np.cos(2 * theta), 1.24]) - center
        image = np.zeros((height, width), np.uint8)
        for layer, z, span, x, y in layers:
            scale = span / layer.shape[1]
            origin = np.array([x - 0.5 * span, y - 0.5 * scale * layer.shape[0], z])
            H = K @ R @ np.column_stack((scale * np.eye(3)[:, :2], origin - center))
            cv.warpPerspective(
                layer, H, (width, height), dst=image, borderMode=cv.BORDER_TRANSPARENT
            )
        if fixed:
            cv.rectangle(
                image, (i * width // count - 90, 220), (i * width // count + 90, 300), 70, -1
            )
        yield f"frame-{i:03}", cv.GaussianBlur(image, (3, 3), 0.55)
