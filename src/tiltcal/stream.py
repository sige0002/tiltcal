"""One color-to-gray path for stills and videos, with a scene stability probe."""

import hashlib
import platform
from pathlib import Path

import cv2 as cv
import numpy as np
import scipy

from .diagnostics import _distances, rays
from .frames import _EXT, _indices
from .matches import inputs
from .work import analyze as _fit


def _record_frames(images, digests):
    """Hash the sampled grayscale pixels before resize or a gray-bit probe."""
    for name, image in images:
        if isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.ndim == 2:
            digests.append(hashlib.sha256(np.ascontiguousarray(image)).hexdigest())
        yield name, image


def _still(path):
    image = cv.imread(str(path), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Unreadable image {path.name}")
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def _stills(path, maximum):
    # libpng's built-in grayscale conversion and cvtColor can differ by one
    # count. Decode in color so a lossless export of a video uses the same pixels.
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in _EXT and p.is_file())
    for i in _indices(len(files), maximum):
        yield files[i].name, _still(files[i])


def _probe(r, alternate):
    """Flag unstable fits without replacing the original estimate."""
    p = r["projection"]
    flags = r["flags"]
    r["quantization_check"] = dict(
        status=alternate["status"],
        params=alternate["params"],
        model=alternate.get("model_name"),
        flags=alternate["flags"],
    )
    if alternate["status"] != "candidate":
        flags.append("Removing the lowest gray bit changed the fit to a warning or refusal.")
    if alternate["params"] is None:
        return
    if (r["width"], r["height"], r["frames"]) != (
        alternate["width"],
        alternate["height"],
        alternate["frames"],
    ):
        flags.append("Input changed between reads.")
        return
    if "fov" in (r.get("distortion_model"), alternate.get("distortion_model")):
        from .camera import Camera

        if r.get("distortion_model") != alternate.get("distortion_model"):
            flags.append("The lens family changed after removing the lowest gray bit.")
        df = float(np.max(abs(Camera.read(alternate).focal / Camera.read(r).focal - 1)))
    else:
        df = float(np.max(abs(np.asarray(alternate["params"][:2]) / r["params"][:2] - 1)))
    r["quantization_check"]["focal_change_pct"] = 100 * df
    if df > 0.05:
        flags.append("Focal length changes by over 5% after removing the lowest gray bit.")
    size = (r["width"], r["height"])
    try:
        p["quantization"] = _distances(
            rays(r["params"], size), [rays(alternate["params"], size)], p["depth_mm"]
        )
    except ValueError:
        flags.append("Invalid ray grid after removing the lowest gray bit.")
        return
    if p["quantization"]["p90_mm"] > 0.06 * p["depth_mm"]:
        flags.append("Ray geometry is sensitive to a one-level gray change.")
    if p["budget_mm"] is not None and p["quantization"]["max_mm"] > p["budget_mm"]:
        flags.append("Grid maximum exceeds the requested budget (quantization).")


def analyze(
    source,
    *,
    frames=32,
    geometry="scene",
    depth_mm=500.0,
    budget_mm=None,
    reference=None,
    start=0.0,
    duration=None,
    topic=None,
    check_gray=False,
):
    """Return a diagnostic record in native pixel coordinates.

    Sources may be folders, videos, bag paths with a topic, or iterables
    of (label, grayscale uint8 array). File-backed scene candidates get a
    second pass with the least significant gray bit removed. Bundle uses
    independent focal starts with a shared reconstruction per start. Set
    check_gray=True in bundle mode for a one-bit perturbation test on returns.
    Non-file inputs for this check are buffered in memory. A reference enters
    only after fitting.
    """
    if check_gray and geometry != "bundle":
        raise ValueError("The optional gray check requires bundle geometry")
    file_input = isinstance(source, (str, Path))

    def read():
        if file_input and not topic and not start and duration is None and Path(source).is_dir():
            return _stills(Path(source), frames)
        return inputs(source, frames, start, duration, topic)

    def fit(images, reference=None):
        if geometry == "bundle":
            from .bundle import analyze as estimate

            return estimate(
                inputs(images, frames, 0, None, None),
                depth_mm=depth_mm,
                budget_mm=budget_mm,
                reference=reference,
            )
        return _fit(
            images,
            frames=frames,
            geometry=geometry,
            depth_mm=depth_mm,
            budget_mm=budget_mm,
            reference=reference,
        )

    buffered = None
    if check_gray and not file_input:
        # Some iterators reuse a single mutable image buffer.
        buffered = [(name, np.copy(image)) for name, image in read()]
    digests = []
    result = fit(_record_frames(read() if buffered is None else buffered, digests), reference)
    result["frame_sha256_gray"] = digests
    scene_check = (
        result.get("geometry") == "scene" and result["status"] == "candidate" and file_input
    )
    if scene_check or (check_gray and result["params"] is not None):
        second = read() if buffered is None else iter(buffered)
        alternate = fit(((label, image & 254) for label, image in second))
        _probe(result, alternate)
        if result["flags"]:
            result["status"] = "review"
    result["runtime"] = {
        "python": platform.python_version(),
        "platform": platform.system(),
        "architecture": platform.machine(),
        "opencv": cv.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    return result
