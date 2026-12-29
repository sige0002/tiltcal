"""Build a ROS camera_info YAML dictionary for full or cropped sensor data."""

import numpy as np


def camera_info(result, *, crop=None, resize=None):
    """Return raw plumb_bob coefficients. Coordinates have integer pixel centers."""
    if result.get("distortion_model") == "fov":
        raise ValueError("FOV is not a plumb_bob lens. Rectify with Camera.rectification first.")
    w, h = int(result["width"]), int(result["height"])
    fx, fy, cx, cy, k1, k2 = map(float, result["params"])
    if crop is not None:
        x, y, a, b = crop
        if x < 0 or y < 0 or a < 1 or b < 1 or x + a > w or y + b > h:
            raise ValueError("Crop must lie inside the stored sensor dimensions")
        cx, cy = cx - x, cy - y
        w, h = a, b
    if resize is not None:
        a, b = resize
        if min(a, b) < 1:
            raise ValueError("Resize dimensions must be positive")
        sx, sy = a / w, b / h
        fx, fy = fx * sx, fy * sy
        cx, cy = (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5
        w, h = a, b

    def matrix(m):
        x = np.asarray(m, dtype=float)
        return dict(rows=x.shape[0], cols=x.shape[1], data=x.ravel().tolist())

    k = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    return dict(
        image_width=w,
        image_height=h,
        camera_name="tiltcal",
        camera_matrix=matrix(k),
        distortion_model="plumb_bob",
        distortion_coefficients=matrix([[k1, k2, 0.0, 0.0, 0.0]]),
        rectification_matrix=matrix(np.eye(3)),
        projection_matrix=matrix(np.c_[k, np.zeros(3)]),
    )
