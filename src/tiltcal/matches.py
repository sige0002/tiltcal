"""Select moving image pairs with distributed evidence. All positions use pixel centers."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import cv2 as cv
import numpy as np

from .frames import _area, _feature, _indices, _read
from .solver import Insufficient


@dataclass
class Pair:
    i: int
    j: int
    a: np.ndarray
    b: np.ndarray
    cover: float
    planar: float
    motion: float

    @property
    def quality(self):
        return (
            self.cover
            * np.sqrt(len(self.a))
            * min(1.0, self.motion / 0.14)
            * max(0.12, 1 - self.planar)
        )


def _clip(path, maximum, start, duration):
    if not path.is_file():
        raise ValueError("A timed window needs a video or a bag")
    video = cv.VideoCapture(str(path))
    try:
        video.set(cv.CAP_PROP_ORIENTATION_AUTO, 0)
        n = int(video.get(cv.CAP_PROP_FRAME_COUNT))
        fps = video.get(cv.CAP_PROP_FPS)
        if n < 1 or not fps > 0:
            raise ValueError("Cannot read video duration")
        begin = int(np.ceil(start * fps))
        end = n if duration is None else min(n, int(np.ceil((start + duration) * fps)))
        if end <= begin:
            raise Insufficient("No images in this time window")
        selected = set(begin + _indices(end - begin, maximum))
        for i in range(end):
            if not video.grab():
                break
            if i in selected:
                ok, image = video.retrieve()
                if not ok:
                    raise ValueError("Could not decode video frame")
                yield str(i), cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    finally:
        video.release()


def inputs(path, maximum, start, duration, topic):
    if not 8 <= maximum <= 80:
        raise ValueError("Select 8 to 80 frames")
    if (
        not np.isfinite(start)
        or start < 0
        or (duration is not None and (not np.isfinite(duration) or duration <= 0))
    ):
        raise ValueError("Check start and duration in seconds")
    if topic:
        from .bag import frames

        return frames(path, topic, maximum, start=start, duration=duration)
    if isinstance(path, (str, Path)):
        if start or duration is not None:
            return _clip(Path(path), maximum, start, duration)
        return _read(Path(path), maximum)
    if start or duration is not None:
        raise ValueError("Slice a frame iterator before analysis")
    return islice(path, maximum)


def sample(stream, *, native_size=None):
    """Use the pre-stretch aspect ratio for fitting and retain the input frame size."""
    if native_size is not None:
        if (
            not isinstance(native_size, (list, tuple))
            or len(native_size) != 2
            or any(
                not isinstance(n, (int, np.integer)) or not 96 <= n <= 10**6 for n in native_size
            )
        ):
            raise ValueError("native_size must be a positive (width, height) in pixels")
    images = []
    names = []
    for name, im in stream:
        if im is None or im.dtype != np.uint8 or im.ndim != 2:
            raise ValueError("Expected decodable uint8 grayscale frames")
        if not images:
            h, w = im.shape
            if min(w, h) < 96:
                raise ValueError("Images too small")
            a, b = (w, h) if native_size is None else native_size
            r = min(1.0, 960 / max(a, b))
            target = (round(a * r), round(b * r))
            if native_size is not None and min(target) < 48:
                raise ValueError("Insufficient working resolution after restoring aspect ratio")
        if im.shape != (h, w):
            raise ValueError("Camera stream changed resolution")
        names.append(str(name))
        images.append(cv.resize(im, target, interpolation=cv.INTER_AREA))
    if len(images) < 8:
        raise Insufficient("Record at least eight views")
    return images, names, (w, h)


def _features(im):
    p, d = _feature(im)
    if d is None:
        return p, d
    return p[:1600], d[:1600]


def _pair(i, j, features, shape):
    w, h = shape
    length = max(w, h)
    p, d = features[i]
    q, f = features[j]
    if d is None or f is None:
        return None, None
    raw = cv.BFMatcher().knnMatch(d, f, k=2)
    ids = sorted(
        (a.distance / b.distance, a.queryIdx, a.trainIdx)
        for a, b in raw
        if a.distance < 0.78 * b.distance
    )
    seen = set()
    indices = []
    for _, u, v in ids:
        key = tuple(q[v].round().astype(int))
        if key in seen:
            continue
        indices.append((u, v))
        seen.add(key)
    if len(indices) < 28:
        return None, None
    u, v = np.asarray(indices).T
    a, b = p[u], q[v]
    displacement = np.linalg.norm(a - b, axis=1)
    stable = displacement < max(1.4, 0.002 * length)
    if stable.sum() >= 14 and _area(a[stable], (h, w)) > 0.17 and stable.mean() > 0.38:
        return None, True
    median = float(np.median(displacement) / length)
    if median < 0.014:
        return None, False
    F, good = cv.findFundamentalMat(a, b, cv.USAC_MAGSAC, 1.65, 0.999, 1500)
    if F is None or good is None or good.sum() < 26 or good.mean() < 0.35:
        return None, False
    mask = good.ravel().astype(bool)
    a, b = a[mask], b[mask]
    cover = float(min(_area(a, (h, w)), _area(b, (h, w))))
    if cover < 0.075:
        return None, False
    _, ok = cv.findHomography(a, b, cv.USAC_MAGSAC, 2.4, maxIters=600, confidence=0.995)
    planar = float(ok.mean()) if ok is not None else 0.0
    if len(a) > 120:
        # Distribute the retained set across the image.
        occ = {}
        order = []
        for idx, cell in enumerate((a / [w, h] * [10, 8]).astype(int)):
            key = tuple(cell)
            order.append((occ.get(key, 0), idx))
            occ[key] = occ.get(key, 0) + 1
        ind = [u for _, u in sorted(order)[:120]]
        a, b = a[ind], b[ind]
    return Pair(i, j, a, b, cover, planar, median), False


def pairs(images, size, stats=None):
    h, w = images[0].shape
    n = len(images)
    features = [_features(im) for im in images]
    found = []
    stationary = valid = 0
    for gap in sorted({1, 2, 4, max(5, n // 4)}):
        if gap > 1 and valid >= n * 0.5 and stationary / valid > 0.85 and not found:
            break
        for i in range(n - gap):
            pair, still = _pair(i, i + gap, features, (w, h))
            if still is not None:
                valid += 1
                stationary += int(still)
            if pair is None:
                continue
            for coords in [pair.a, pair.b]:
                coords[:] = (coords + 0.5) * np.array(size) / [w, h] - 0.5
            found.append(pair)
    facts = {"compared_pairs": valid, "stationary_pairs": stationary, "moving_pairs": len(found)}
    if stats is not None:
        stats.update(facts)
    if (valid and stationary / valid > 0.65) or (stationary >= 3 and len(found) < 6):
        raise Insufficient(
            "Most matches belong to a stationary background. Move the camera around a static scene, or record a tilted planar target separately."
        )
    if len(found) < 6:
        raise Insufficient(
            "Too few overlapping pairs. Slow down, shorten the window or add texture across the image."
        )
    facts["homography_support"] = float(np.median([p.planar for p in found]))
    # Favor coverage, parallax and different parts of the clip.
    selected = []
    use = np.zeros(n)
    while found and len(selected) < 36:

        def rank(x):
            return x.quality / (1 + 0.45 * (use[x.i] + use[x.j]))

        idx = max(range(len(found)), key=lambda i: rank(found[i]))
        p = found.pop(idx)
        selected.append(p)
        use[[p.i, p.j]] += 1
    facts["participating_frames"] = int((use > 0).sum())
    return sorted(selected, key=lambda p: (p.i, p.j)), facts
