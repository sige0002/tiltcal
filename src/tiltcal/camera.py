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


def _size(size):
    try:
        values = tuple(size)
    except TypeError as exc:
        raise ValueError("Expected positive camera dimensions") from exc
    if len(values) != 2 or any(
        isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0 for n in values
    ):
        raise ValueError("Expected positive camera dimensions")
    return tuple(map(int, values))


def _ratio(a, b):
    return np.divide(a, b, out=np.ones_like(b), where=b != 0)


def _fov_factor(omega):
    # At this scale the linear limit is exact to float64 precision. It
    # also avoids rounding a subnormal omega to zero in the half-angle.
    return omega if abs(omega) < 1e-8 else 2 * np.tan(omega / 2)


def _angular_inverse(uv, k, d):
    """Invert the first increasing branch, up to but excluding grazing rays.

    The distorted radius can exceed pi/2 even at a forward incidence angle.
    Clipping that radius before inversion gives incorrect edge directions.
    """
    xy = (uv - k[:2, 2]) / k.diagonal()[:2]
    rho = np.hypot(*xy.T)
    end = np.arctan(_radial_limit("equidistant", d))

    def project_angle(t):
        u = t * t
        return t * (1 + u * (d[0] + u * (d[1] + u * (d[2] + u * d[3]))))

    bound = project_angle(end)
    valid = rho < bound - 8 * np.spacing(bound)
    low = np.zeros_like(rho)
    high = np.full_like(rho, end)
    for _ in range(58):
        mid = 0.5 * (low + high)
        lower = project_angle(mid) < rho
        low = np.where(lower, mid, low)
        high = np.where(lower, high, mid)
    factor = _ratio(np.tan(mid), rho)
    factor[~valid] = np.nan
    return xy * factor[:, None]


def _radial_limit(model, distortion):
    """First stationary point or pole on the central radial branch, in ray units."""
    if model == "fov":
        return np.inf
    # Write distorted radius as r P(t)/Q(t), t=r². For fisheye r is the
    # incidence angle. A positive slope at a sample alone cannot rule out
    # a second fold or pole between that sample and the optical axis.
    if model == "equidistant":
        p = np.r_[1.0, distortion]
        q = np.ones(1)
    else:
        d = np.zeros(8)
        d[: min(8, len(distortion))] = distortion[:8]
        p, q = np.r_[1.0, d[[0, 1, 4]]], np.r_[1.0, d[5:8]]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            # Numerator of the derivative, (P + 2tP')Q - 2tPQ'.
            slope = np.convolve(p * (1 + 2 * np.arange(len(p))), q) - np.convolve(
                p, q * (2 * np.arange(len(q)))
            )
            # Ascending coefficients give roots in 1/t with leading coefficient 1.
            roots = np.r_[np.roots(slope), np.roots(q)]
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        raise ValueError("Unstable lens distortion") from exc
    if not np.isfinite(roots).all():
        raise ValueError("Unstable lens distortion")
    positive = roots.real[(roots.real > 0) & (abs(roots.imag) <= 1e-8 * roots.real)]
    if not len(positive):
        return np.inf
    radius = 1.0 / np.sqrt(positive.max())
    if model == "equidistant":
        return np.tan(radius) if radius < np.pi / 2 else np.inf
    return radius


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
            object.__setattr__(self, "size", _size(self.size))
        K.setflags(write=False)
        D.setflags(write=False)
        object.__setattr__(self, "K", K)
        object.__setattr__(self, "distortion", D)

    @staticmethod
    def _source(camera):
        if not isinstance(camera, (str, Path)):
            return camera
        path = Path(camera)
        if path.name.lower() in ("cameras.txt", "cameras.bin"):
            from .colmap import read_colmap

            return read_colmap(path)
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    @classmethod
    def read(cls, camera, distortion=None):
        """Read a TiltCal result, ROS YAML, COLMAP cameras.txt/.bin, Camera or OpenCV K and D."""
        camera = cls._source(camera)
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
                if len(v) != {"plumb_bob": 6, "fov": 5, "equidistant": 8}.get(model):
                    raise ValueError("Invalid TiltCal parameter count or model")
                fx, fy, cx, cy, *d = v
                return cls(
                    [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                    [*d, 0, 0, 0] if model == "plumb_bob" else d,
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
            with np.errstate(over="ignore"):
                effective = f * (_fov_factor(omega) / omega)
            if not np.isfinite(effective).all():
                raise ValueError("Nonfinite FOV focal derivative")
            return effective
        return f.copy()

    def project(self, xyz):
        """Map an N×3 array of camera-frame points with Z > 0 to N×2 pixels."""
        xyz = _points(xyz, 3)
        if (xyz[:, 2] <= 0).any():
            raise ValueError("Expected forward-facing points")
        uv = self._project(xyz)
        if not np.isfinite(uv).all():
            raise ValueError("Projection failed")
        return uv

    def _project(self, xyz):
        k, d = self.K, self.distortion
        if self.model == "fov":
            p = xyz[:, :2] / xyz[:, 2:3]
            omega = d[0]
            if omega:
                r = np.hypot(p[:, :1], p[:, 1:])
                p = p * _ratio(np.arctan(r * _fov_factor(omega)), r * omega)
            uv = p * k.diagonal()[:2] + k[:2, 2]
        elif self.model == "equidistant":
            uv = cv.fisheye.projectPoints(xyz[:, None], np.zeros(3), np.zeros(3), k, d)[0][:, 0]
        else:
            uv = cv.projectPoints(xyz, np.zeros(3), np.zeros(3), k, d)[0][:, 0]
        return uv

    def _inverse(self, uv):
        k, d = self.K, self.distortion
        if self.model == "fov":
            p = (uv - k[:2, 2]) / k.diagonal()[:2]
            omega = d[0]
            if omega:
                r = np.hypot(p[:, :1], p[:, 1:])
                p = p * _ratio(np.tan(omega * r), _fov_factor(omega) * r)
                p[r[:, 0] * abs(omega) >= np.pi / 2] = np.nan
        elif self.model == "equidistant":
            p = _angular_inverse(uv, k, d)
        else:
            from .diagnostics import _undistort

            p = _undistort(uv, k, d)
        return p

    def rays(self, pixels):
        """N×3 rays with Z=1. Multiply each row by optical depth in the chosen unit."""
        uv = _points(pixels, 2)
        p = self._inverse(uv)
        if self.model == "fov" and not np.isfinite(p).all():
            raise ValueError("FOV pixel beyond the forward hemisphere")
        if self.model == "equidistant" and not np.isfinite(p).all():
            raise ValueError(
                "Fisheye inversion outside the forward hemisphere or beyond a radial fold"
            )
        # Multiple roots can reproject to the same pixel. Reject an inverse
        # beyond the first radial turning point even if its residual is zero.
        if self.model != "fov" and np.any(self.distortion):
            limit = _radial_limit(self.model, self.distortion)
            if np.any(np.hypot(*p.T) >= limit):
                raise ValueError("Lens inversion crossed a radial fold or pole")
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
        Invalid entries are (-1, -1). A valid map entry must be in bounds, stay
        on the central radial branch and round-trip within 0.2 pixels in both
        images. Use the mask even when OpenCV uses a nonconstant border mode.
        """
        if self.size is None:
            raise ValueError("Supply the source image size")
        if size is not None:
            size = _size(size)
        # cv.remap requires both source and destination dimensions < SHRT_MAX.
        if max(self.size + (size or ())) >= np.iinfo(np.int16).max:
            raise ValueError("OpenCV remap requires camera dimensions below 32767")
        if K is None:
            K = self.K.copy()
            K[0, 0], K[1, 1] = self.focal
            if size is not None:
                scale = np.asarray(size) / self.size
                K[:2, :2] *= scale[:, None]
                K[:2, 2] = (K[:2, 2] + 0.5) * scale - 0.5
        dest = Camera(K, np.zeros(5), self.size if size is None else size)
        w, h = dest.size
        limit = _radial_limit(self.model, self.distortion)
        grid = np.full((w * h, 2), -1, np.float32)
        valid = np.zeros(w * h, bool)
        # OpenCV also allocates projection Jacobians. Bound the number of
        # temporary points independently of the output width and height.
        block = 16384
        for start in range(0, len(grid), block):
            indices = np.arange(start, min(start + block, len(grid)))
            pixels = np.column_stack((indices % w, indices // w))
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                ids, source = self._remap(pixels, dest, limit)
            grid[start + ids] = source
            valid[start + ids] = True
        return grid.reshape(h, w, 2), valid.reshape(h, w), dest

    def _remap(self, pixels, dest, limit):
        """Validate each float32 mapping independently, including nonradial terms."""
        rays = (pixels - dest.K[:2, 2]) / dest.focal
        ids = np.flatnonzero(np.hypot(*rays.T) < limit)
        if not len(ids):
            return ids, rays[:0]
        source = self._project(np.c_[rays[ids], np.ones(len(ids))])
        bound = np.subtract(self.size, 1)
        inside = ((source >= -1e-8) & (source <= bound + 1e-8)).all(axis=1)
        ids = ids[inside]
        # Test the actual values supplied to cv.remap, including map rounding.
        uv = np.clip(source[inside], 0, bound).astype(np.float32).astype(float)
        if not len(ids):
            return ids, uv
        back = self._inverse(uv)
        error = (back - rays[ids]) * dest.focal
        ok = np.isfinite(back).all(axis=1) & (np.hypot(*error.T) <= 0.2)
        ids, uv = ids[ok], uv[ok]
        if not len(ids):
            return ids, uv
        restored = self._project(np.c_[back[ok], np.ones(len(ids))])
        ok = np.hypot(*(restored - uv).T) <= 0.2
        return ids[ok], uv[ok]
