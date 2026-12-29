"""Validated forward-facing ray and projection operations in integer-center pixels."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml


def _points(x, width):
    a = np.ascontiguousarray(x, dtype=float)
    if a.ndim != 2 or a.shape[1] != width or not len(a) or not np.isfinite(a).all():
        raise ValueError(f"Expected finite N×{width} coordinates")
    return a


def _ratio(a, b):
    return np.divide(a, b, out=np.ones_like(b), where=b != 0)


def _fov_factor(omega):
    return 2 * np.tan(omega / 2)


@dataclass(frozen=True, eq=False)
class Camera:
    """An intrinsic model in the stored image orientation. Size is (width, height)."""

    K: np.ndarray
    distortion: np.ndarray
    size: tuple[int, int] | None = None
    model: str = "plumb_bob"

    def __post_init__(self):
        K = np.array(self.K, dtype=float, copy=True)
        D = np.array(self.distortion, dtype=float, copy=True).reshape(-1)
        if (
            K.shape != (3, 3)
            or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1])
            or K[0, 1] != 0
            or K[1, 0] != 0
        ):
            raise ValueError(
                "Expected a finite 3x3 OpenCV camera matrix with positive focal lengths"
            )
        limits = {
            "plumb_bob": (4, 5, 8, 12, 14),
            "rational_polynomial": (8, 12, 14),
            "equidistant": (4,),
            "fov": (1,),
        }
        if len(D) not in limits.get(self.model, ()) or not np.isfinite(D).all():
            raise ValueError("Unsupported distortion model or vector length")
        if self.model == "fov" and abs(D[0]) >= np.pi:
            raise ValueError("Invalid FOV omega")
        if self.size is not None:
            if len(self.size) != 2 or not all(
                isinstance(n, (int, np.integer)) and n > 0 for n in self.size
            ):
                raise ValueError("Expected positive camera dimensions")
            object.__setattr__(self, "size", tuple(map(int, self.size)))
        K.setflags(write=False)
        D.setflags(write=False)
        object.__setattr__(self, "K", K)
        object.__setattr__(self, "distortion", D)

    @classmethod
    def read(cls, camera, distortion=None):
        """Read a TiltCal result, ROS YAML, Camera, or OpenCV K and optional D."""
        if isinstance(camera, (str, Path)):
            camera = yaml.safe_load(Path(camera).read_text(encoding="utf-8"))
        if isinstance(camera, (dict, cls)) and distortion is not None:
            raise ValueError("For custom distortion provide a 3x3 camera matrix")
        if isinstance(camera, cls):
            return camera
        if not isinstance(camera, dict):
            return cls(camera, np.zeros(5) if distortion is None else distortion)
        try:
            if "params" in camera:
                v = camera["params"]
                if v is None:
                    raise ValueError("The input has no lens estimate")
                model = camera.get("distortion_model", "plumb_bob")
                if (model == "fov" and len(v) != 5) or (
                    model != "fov" and (model != "plumb_bob" or len(v) != 6)
                ):
                    raise ValueError("Invalid TiltCal parameter count or model")
                fx, fy, cx, cy, *d = v
                return cls(
                    [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                    d if model == "fov" else [*d, 0, 0, 0],
                    (camera["width"], camera["height"]),
                    model,
                )
            if "K" in camera and "distortion" in camera:
                return cls(
                    camera["K"],
                    camera["distortion"],
                    camera.get("image_size"),
                    camera.get("distortion_model", "plumb_bob"),
                )
            K = np.asarray(camera["camera_matrix"]["data"], float).reshape(3, 3)
            return cls(
                K,
                camera["distortion_coefficients"]["data"],
                (camera["image_width"], camera["image_height"]),
                camera["distortion_model"],
            )
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError("Malformed camera metadata") from exc

    @property
    def focal(self):
        """Two image-center derivatives in pixels (at the principal point)."""
        f = self.K.diagonal()[:2]
        if self.model == "fov" and self.distortion[0]:
            omega = self.distortion[0]
            return f * (_fov_factor(omega) / omega)
        return f.copy()

    def project(self, xyz):
        """Map an N×3 array of camera-frame points with Z > 0 to N×2 pixels."""
        xyz = _points(xyz, 3)
        if (xyz[:, 2] <= 0).any():
            raise ValueError("Expected forward-facing points")
        k, d = self.K, self.distortion
        if self.model == "fov":
            p = xyz[:, :2] / xyz[:, 2:3]
            omega = d[0]
            if omega:
                r = np.linalg.norm(p, axis=1, keepdims=True)
                p = p * _ratio(np.arctan(r * _fov_factor(omega)), r * omega)
            uv = p * k.diagonal()[:2] + k[:2, 2]
        elif self.model == "equidistant":
            uv = cv.fisheye.projectPoints(xyz[:, None], np.zeros(3), np.zeros(3), k, d)[0][:, 0]
        else:
            uv = cv.projectPoints(xyz, np.zeros(3), np.zeros(3), k, d)[0][:, 0]
        if not np.isfinite(uv).all():
            raise ValueError("Projection failed")
        return uv

    def rays(self, pixels):
        """N×3 rays with Z=1. Multiply each row by optical depth in the chosen unit."""
        uv = _points(pixels, 2)
        k, d = self.K, self.distortion
        if self.model == "fov":
            p = (uv - k[:2, 2]) / k.diagonal()[:2]
            omega = d[0]
            if omega:
                r = np.linalg.norm(p, axis=1, keepdims=True)
                if (r * abs(omega) >= np.pi / 2).any():
                    raise ValueError("FOV pixel beyond the forward hemisphere")
                p = p * _ratio(np.tan(omega * r), _fov_factor(omega) * r)
        elif self.model == "equidistant":
            p = cv.fisheye.undistortPoints(uv[:, None], k, d)[:, 0]
        else:
            from .diagnostics import _rays

            p = _rays(uv, k, d)
            return np.c_[p, np.ones(len(p))]
        xyz = np.c_[p, np.ones(len(p))]
        if (
            not np.isfinite(xyz).all()
            or np.max(np.linalg.norm(self.project(xyz) - uv, axis=1)) > 0.2
        ):
            raise ValueError("Lens inversion failed on these pixels")
        return xyz

    def rectification(self, *, size=None, K=None):
        """Return an OpenCV remap, its valid pixel mask and the new pinhole Camera.

        The default output keeps the stored resolution, principal point and
        local scale. Supply a new K to trade peripheral coverage for resolution.
        """
        if self.size is None:
            raise ValueError("Supply the source image size")
        if K is None:
            K = self.K.copy()
            K[0, 0], K[1, 1] = self.focal
            if size is not None:
                scale = np.asarray(size) / self.size
                K[:2, :2] *= scale[:, None]
                K[:2, 2] = (K[:2, 2] + 0.5) * scale - 0.5
        dest = Camera(K, np.zeros(5), self.size if size is None else size)
        w, h = dest.size
        grid = np.empty((h, w, 2), np.float32)
        for top in range(0, h, 128):
            y, x = np.mgrid[top : min(top + 128, h), :w]
            p = (np.stack([x, y], axis=-1).reshape(-1, 2) - dest.K[:2, 2]) / dest.focal
            grid[top : top + 128] = self.project(np.c_[p, np.ones(len(p))]).reshape(*x.shape, 2)
        valid = np.all((grid >= 0) & (grid <= np.subtract(self.size, 1)), axis=-1)
        return grid, valid, dest
