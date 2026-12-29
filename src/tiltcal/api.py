"""Public entry points for calibration with or without file-backed inputs."""

from __future__ import annotations

import platform
from pathlib import Path

import cv2 as cv
import numpy as np
import scipy

from . import stream
from .frames import _indices
from .guided import estimate
from .matches import inputs


def _arrays(source, maximum, color_order):
    if isinstance(source, (np.ndarray, tuple, list)):
        indices = _indices(len(source), maximum)
        data = ((i, source[i]) for i in indices)
    else:
        data = enumerate(source)
    for i, item in data:
        if isinstance(item, tuple) and len(item) == 2:
            name, im = item
        else:
            name, im = str(i), item
        if not isinstance(im, np.ndarray) or im.dtype != np.uint8:
            raise ValueError("Expected grayscale or color uint8 images")
        if im.ndim == 3 and im.shape[2] == 3:
            im = cv.cvtColor(im, cv.COLOR_RGB2GRAY if color_order == "rgb" else cv.COLOR_BGR2GRAY)
        if im.ndim != 2:
            raise ValueError("Use H×W or H×W×3 frames")
        yield str(name), im


def solve(
    source,
    *,
    geometry="adaptive",
    frames=32,
    native_size=None,
    color_order="rgb",
    depth_mm=500.0,
    budget_mm=None,
    reference=None,
    start=0.0,
    duration=None,
    topic=None,
    check_gray=False,
    initial_focal_ratio=None,
):
    """Estimate a fixed lens from a path, stack of uint8 frames or frame iterator.

    A sequence is sampled uniformly. Iterators supply their first `frames` items.
    The adaptive default tests pixel curvature before selecting guided or fov.
    Choose geometry="guided", "fov" or "fisheye" to specify a lens family.
    For stretched images, set native_size=(width,height) before full-frame resizing.
    Pass color_order="bgr" for arrays from OpenCV. Paths decode in stored
    orientation. Optional reference comparisons run after lens estimation.
    An optional initial_focal_ratio adds a fourth starting value in units of
    the native image long edge. It is not fixed or used as a regularizer.
    The result includes hashes of the sampled grayscale frames so later
    checks can detect exact pixel reuse. Re-encoding can change these hashes.
    """
    if color_order not in ("rgb", "bgr"):
        raise ValueError("color_order must be rgb or bgr")
    if not isinstance(frames, (int, np.integer)) or not 8 <= frames <= 80:
        raise ValueError("Select 8 to 80 frames")
    file_input = isinstance(source, (str, Path))
    if file_input and not topic and not start and duration is None and Path(source).is_dir():
        images = stream._stills(Path(source), frames)
    else:
        if not file_input and topic:
            raise ValueError("Use a bag path with an image topic")
        raw = source if file_input else _arrays(source, frames, color_order)
        images = inputs(raw, frames, start, duration, topic)
    if check_gray:
        images = [(name, im.copy()) for name, im in images]
    digests = []
    result = estimate(
        stream._record_frames(images, digests),
        geometry=geometry,
        native_size=native_size,
        initial_focal_ratio=initial_focal_ratio,
        depth_mm=depth_mm,
        budget_mm=budget_mm,
        reference=reference,
    )
    result["frame_sha256_gray"] = digests
    if check_gray and result["params"] is not None:
        alternate = estimate(
            ((name, im & 254) for name, im in images),
            geometry=geometry,
            native_size=native_size,
            initial_focal_ratio=initial_focal_ratio,
            depth_mm=depth_mm,
            budget_mm=budget_mm,
        )
        stream._probe(result, alternate)
        if result["flags"]:
            result["status"] = "review"
    result["runtime"] = dict(
        python=platform.python_version(),
        platform=platform.system(),
        architecture=platform.machine(),
        opencv=cv.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
    )
    return result


def analyze(source, *, geometry="scene", **options):
    """Preserve the 0.3 default and allow geometry='guided' for the new pipeline."""
    if geometry in ("adaptive", "guided", "fov", "fisheye"):
        return solve(source, geometry=geometry, **options)
    return stream.analyze(source, geometry=geometry, **options)
