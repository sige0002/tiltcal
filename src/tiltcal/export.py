"""Carry camera geometry through integer crops, resizes and padding."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import Camera, _points, _size


def _quad(values, name):
    try:
        v = tuple(values)
    except TypeError as exc:
        raise ValueError(f"Use four integers for {name}") from exc
    if len(v) != 4 or any(
        isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0 for n in v
    ):
        raise ValueError(f"Use four nonnegative integers for {name}")
    return tuple(map(int, v))


def _crop(source, values):
    if source.size is None:
        raise ValueError("Supply source dimensions with Camera(K, D, (width, height))")
    w, h = source.size
    x, y, a, b = (0, 0, w, h) if values is None else _quad(values, "crop")
    if a < 1 or b < 1 or x + a > w or y + b > h:
        raise ValueError("Crop must lie inside the stored sensor dimensions")
    return x, y, a, b


def _inside(points, roi):
    # Pixel (0, 0) covers [-0.5, 0.5) on each axis. Include the subpixel
    # coordinates reached when an outer row is enlarged or reduced.
    local = points - roi[:2] + 0.5
    return ((local >= 0) & (local < roi[2:])).all(axis=1)


@dataclass(frozen=True)
class ImageTransform:
    """Pixel geometry returned by reframe. All sizes use (width, height)."""

    source: Camera
    crop: tuple[int, int, int, int]
    resize: tuple[int, int]
    pad: tuple[int, int, int, int]
    camera: Camera = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "crop", _crop(self.source, self.crop))
        object.__setattr__(self, "resize", _size(self.resize))
        object.__setattr__(self, "pad", _quad(self.pad, "pad"))
        left, top, right, bottom = self.pad
        size = self.resize[0] + left + right, self.resize[1] + top + bottom
        lens = self.source
        camera = Camera(self.matrix @ lens.K, lens.distortion, size, lens.model)
        object.__setattr__(self, "camera", camera)

    @property
    def matrix(self):
        """3×3 homogeneous transform from source pixels to output pixels."""
        scale = np.divide(self.resize, self.crop[2:])
        affine = np.diag([*scale, 1.0])
        affine[:2, 2] = (0.5 - np.asarray(self.crop[:2])) * scale + self.pad[:2] - 0.5
        return affine

    @property
    def valid_roi(self):
        """Unpadded (x, y, width, height) in the output image."""
        return (*self.pad[:2], *self.resize)

    def valid_mask(self):
        """Return an H×W boolean mask of the resized image, excluding padding."""
        mask = np.zeros(self.camera.size[::-1], dtype=bool)
        x, y, w, h = self.valid_roi
        mask[y : y + h, x : x + w] = True
        return mask

    def contains(self, pixels):
        """Return one boolean per output (u, v) for membership in valid_roi."""
        return _inside(_points(pixels, 2), self.valid_roi)

    def to_source(self, pixels):
        """Map N×2 output positions to source pixels. Reject any padding."""
        uv = _points(pixels, 2)
        if not _inside(uv, self.valid_roi).all():
            raise ValueError("Pixel in padding or outside the output image")
        scale = np.divide(self.crop[2:], self.resize)
        return (uv - self.pad[:2] + 0.5) * scale + self.crop[:2] - 0.5

    def to_output(self, pixels):
        """Map N×2 source positions into the output. Reject cropped pixels."""
        uv = _points(pixels, 2)
        if not _inside(uv, self.crop).all():
            raise ValueError("Pixel outside the source crop")
        scale = np.divide(self.resize, self.crop[2:])
        return (uv - self.crop[:2] + 0.5) * scale + self.pad[:2] - 0.5

    def rays(self, pixels):
        """Return N×3 camera rays with Z=1, rejecting pixels in padding."""
        return self.source.rays(self.to_source(pixels))


def reframe(camera, *, crop=None, resize=None, pad=None, letterbox=None) -> ImageTransform:
    """Describe a crop, a half-pixel resize, then constant padding.

    Supply a Camera with size, a TiltCal result, ROS calibration YAML, or
    a single-camera COLMAP file.
    Use integer crop=(x, y, width, height), resize=(width, height) and
    pad=(left, top, right, bottom). Alternatively, after an optional crop,
    letterbox=(width, height) follows OpenPI's PIL resize_with_pad.
    """
    source = Camera.read(camera)
    crop = _crop(source, crop)
    if letterbox is not None:
        if resize is not None or pad is not None:
            raise ValueError("Use either letterbox or explicit resize and pad")
        width, height = _size(letterbox)
        # Keep the division order used in openpi_client.image_tools. Even
        # the nominally full edge can truncate to one fewer pixel.
        w, h = crop[2:]
        ratio = max(w / width, h / height)
        resize = int(w / ratio), int(h / ratio)
        dx, dy = width - resize[0], height - resize[1]
        pad = dx // 2, dy // 2, dx - dx // 2, dy - dy // 2
    resize = crop[2:] if resize is None else resize
    pad = (0, 0, 0, 0) if pad is None else pad
    return ImageTransform(source, crop, resize, pad)


def _ros_matrix(data, name, default):
    if name not in data:
        return default
    try:
        value = np.asarray(data[name]["data"], float).reshape(default.shape)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid ROS {name}") from exc
    if not np.isfinite(value).all():
        raise ValueError(f"Invalid ROS {name}")
    return value


def camera_info(result, *, crop=None, resize=None, pad=None, letterbox=None):
    """Return a ROS YAML dictionary in the same pixel coordinates as reframe.

    Keep the original distortion model and all coefficients. ROS camera_info
    does not encode padding validity. Keep the ImageTransform for ray lookup.
    """
    result = Camera._source(result)
    view = reframe(result, crop=crop, resize=resize, pad=pad, letterbox=letterbox)
    lens = view.camera
    if lens.model == "fov":
        raise ValueError("FOV cannot be exported to ROS YAML. Use Camera.rectification first.")
    data = result if isinstance(result, dict) and "camera_matrix" in result else {}
    rotation = _ros_matrix(data, "rectification_matrix", np.eye(3))
    projection = _ros_matrix(data, "projection_matrix", np.c_[view.source.K, np.zeros(3)])

    def matrix(m):
        x = np.asarray(m, dtype=float)
        return dict(rows=x.shape[0], cols=x.shape[1], data=x.ravel().tolist())

    return dict(
        image_width=lens.size[0],
        image_height=lens.size[1],
        camera_name=data.get("camera_name", "tiltcal"),
        camera_matrix=matrix(lens.K),
        distortion_model=lens.model,
        distortion_coefficients=matrix([lens.distortion]),
        rectification_matrix=matrix(rotation),
        projection_matrix=matrix(view.matrix @ projection),
    )
