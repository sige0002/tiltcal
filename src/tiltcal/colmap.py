"""Load intrinsics from one explicitly chosen COLMAP camera table."""

from __future__ import annotations

import math
import struct
from numbers import Integral
from pathlib import Path

from .camera import Camera

# Model ID maps to name, parameter count and exact Camera family. Known but
# unsupported models still have to be parsed to find the next camera.
_MODELS = {
    0: ("SIMPLE_PINHOLE", 3, "plumb_bob"),
    1: ("PINHOLE", 4, "plumb_bob"),
    2: ("SIMPLE_RADIAL", 4, "plumb_bob"),
    3: ("RADIAL", 5, "plumb_bob"),
    4: ("OPENCV", 8, "plumb_bob"),
    5: ("OPENCV_FISHEYE", 8, "equidistant"),
    6: ("FULL_OPENCV", 12, "rational_polynomial"),
    7: ("FOV", 5, "fov"),
    8: ("SIMPLE_RADIAL_FISHEYE", 4, "equidistant"),
    9: ("RADIAL_FISHEYE", 5, "equidistant"),
    10: ("THIN_PRISM_FISHEYE", 12, None),
    11: ("RAD_TAN_THIN_PRISM_FISHEYE", 16, None),
    12: ("SIMPLE_DIVISION", 4, None),
    13: ("DIVISION", 5, None),
    14: ("SIMPLE_FISHEYE", 3, "equidistant"),
    15: ("FISHEYE", 4, "equidistant"),
    16: ("EUCM", 6, None),
    17: ("EQUIRECTANGULAR", 2, None),
    18: ("SKEWED_PINHOLE", 5, None),
}
_SPECS = {name: (count, model) for name, count, model in _MODELS.values()}
_MAX_BYTES = 16 * 1024 * 1024
_MAX_LINE = 16 * 1024
_MAX_CAMERAS = 65_536
_INVALID_ID = 2**32 - 1


def _unpack(stream, fmt):
    n = struct.calcsize(fmt)
    data = stream.read(n)
    if len(data) != n:
        raise ValueError("Truncated COLMAP camera table")
    return struct.unpack(fmt, data)


def _binary(stream):
    (n,) = _unpack(stream, "<Q")
    if n > _MAX_CAMERAS:
        raise ValueError("Too many COLMAP cameras")
    for _ in range(n):
        index, model_id, w, h = _unpack(stream, "<IiQQ")
        if model_id not in _MODELS:
            raise ValueError(f"Unknown COLMAP model ID {model_id}. Cannot locate next record")
        name, count, _ = _MODELS[model_id]
        yield index, name, w, h, _unpack(stream, f"<{count}d")
    if stream.read(1):
        raise ValueError("Trailing bytes in COLMAP camera table")


def _text(stream):
    expected = None
    nbytes = observed = 0
    for line_no, line in enumerate(iter(lambda: stream.readline(_MAX_LINE + 1), b""), 1):
        nbytes += len(line)
        if len(line) > _MAX_LINE or nbytes > _MAX_BYTES:
            raise ValueError("Oversized COLMAP text line or file")
        if line_no == 1:
            line = line.removeprefix(b"\xef\xbb\xbf")
        line = line.strip()
        # COLMAP's writer includes the count in a comment. Check it when
        # present so losing the entire last record cannot hide a second lens.
        if line.startswith(b"# Number of cameras:"):
            count = line.split(b":", 1)[1].strip()
            if not count.isdigit() or expected not in (None, int(count)):
                raise ValueError("Invalid COLMAP camera count")
            expected = int(count)
        if not line or line.startswith(b"#"):
            continue
        try:
            index, name, w, h, *values = line.split()
            if not all(v.isdigit() for v in (index, w, h)) or any(b"_" in v for v in values):
                raise ValueError
            name = name.decode("ascii")
            params = tuple(map(float, values))
            record = int(index), name, int(w), int(h), params
        except ValueError as exc:
            raise ValueError(f"Invalid COLMAP camera on line {line_no}") from exc
        if name not in _SPECS:
            raise ValueError(f"Unknown COLMAP camera model {name!r} on line {line_no}")
        if len(params) != _SPECS[name][0]:
            raise ValueError(f"Incorrect parameter count for {name} on line {line_no}")
        observed += 1
        yield record
    if expected is not None and observed != expected:
        raise ValueError("COLMAP text camera count differs from the header")


def _single_focal(name):
    return name.startswith("SIMPLE_") or name in ("RADIAL", "RADIAL_FISHEYE")


def _convert(name, size, params):
    model = _SPECS[name][1]
    if model is None:
        raise ValueError(f"Unsupported COLMAP camera model {name}. No exact mapping")
    if _single_focal(name):
        fx, cx, cy, *d = params
        fy = fx
    else:
        fx, fy, cx, cy, *d = params
    if model == "plumb_bob":
        d.extend([0.0] * (5 - len(d)))
    elif model == "equidistant":
        d.extend([0.0] * (4 - len(d)))
    # COLMAP assigns (0.5, 0.5) to the center of the first pixel.
    K = [[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]]
    return Camera(K, d, size, model)


def read_colmap(source, *, camera_id=None) -> Camera:
    """Read one lens from a COLMAP cameras.txt or cameras.bin file.

    With multiple cameras, specify the exact integer camera_id. A camera ID
    need not be consecutive or match an image ID. The returned Camera uses
    integer pixel centers, including the half-pixel principal point shift.
    """
    if camera_id is not None and (
        isinstance(camera_id, bool)
        or not isinstance(camera_id, Integral)
        or not 0 <= camera_id < _INVALID_ID
    ):
        raise ValueError("Use a non-negative integer COLMAP camera_id below 4294967295")
    path = Path(source)
    reader = {".txt": _text, ".bin": _binary}.get(path.suffix.lower())
    if reader is None or not path.is_file():
        raise ValueError("Specify a COLMAP cameras.txt or cameras.bin file")
    if path.stat().st_size > _MAX_BYTES:
        raise ValueError("Use a regular COLMAP camera file of at most 16 MiB")
    seen, examples, selected = set(), [], None
    with path.open("rb") as stream:
        for i, name, w, h, params in reader(stream):
            if len(seen) >= _MAX_CAMERAS:
                raise ValueError("Too many COLMAP cameras")
            if i >= _INVALID_ID or i in seen:
                raise ValueError(f"Invalid or duplicate COLMAP camera ID {i}")
            if min(w, h) < 1 or max(w, h) >= 2**31:
                raise ValueError(f"Invalid COLMAP image dimensions for camera {i}")
            if not all(map(math.isfinite, params)):
                raise ValueError(f"Nonfinite COLMAP parameter for camera {i}")
            if params[0] <= 0 or (not _single_focal(name) and params[1] <= 0):
                raise ValueError(f"Invalid COLMAP focal length or dimensions for camera {i}")
            if name == "FOV" and abs(params[-1]) >= math.pi:
                raise ValueError(f"Invalid COLMAP FOV omega for camera {i}")
            seen.add(i)
            if len(examples) < 8:
                examples.append(str(i))
            if camera_id == i or (camera_id is None and selected is None):
                selected = name, (w, h), params
    if not seen:
        raise ValueError("Empty COLMAP camera table")
    choices = ", ".join(examples) + (", …" if len(seen) > len(examples) else "")
    if camera_id is None and len(seen) != 1:
        raise ValueError(
            f"Multiple cameras. Use read_colmap(path, camera_id=...) with ID {choices}"
        )
    if selected is None:
        raise ValueError(f"Unknown COLMAP camera_id {camera_id}. Available IDs include {choices}")
    return _convert(*selected)
