"""Image and video sampling, feature matching, and planar consensus."""

from pathlib import Path

import cv2 as cv
import numpy as np

from .solver import Insufficient, fit

_EXT = {".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".png", ".webp"}


def _indices(n, maximum):
    return np.rint(np.linspace(0, n - 1, min(maximum, n))).astype(int)


def _read(path, maximum):
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in _EXT and p.is_file())
        for i in _indices(len(files), maximum):
            yield (
                files[i].name,
                cv.imread(str(files[i]), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION),
            )
        return
    if not path.is_file():
        raise ValueError(f"Not a local file or directory: {path}")
    video = cv.VideoCapture(str(path))
    try:
        if hasattr(cv, "CAP_PROP_ORIENTATION_AUTO"):
            video.set(cv.CAP_PROP_ORIENTATION_AUTO, 0)
        n = int(video.get(cv.CAP_PROP_FRAME_COUNT))
        if not video.isOpened() or n < 1:
            raise ValueError("Video has no known frame count. Extract images to a directory")
        chosen = set(_indices(n, maximum))
        for i in range(n):
            if not video.grab():
                break
            if i in chosen:
                ok, image = video.retrieve()
                if not ok:
                    raise ValueError(f"Cannot read frame {i}")
                yield str(i), cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    finally:
        video.release()


def _feature(im):
    sift = cv.SIFT_create(nfeatures=2200, contrastThreshold=0.018, enable_precise_upscale=True)
    kp, descr = sift.detectAndCompute(im, None)
    if len(kp) < 32:
        return np.empty((0, 2)), None
    desc = descr / np.maximum(1.0, descr.sum(axis=1, keepdims=True))
    return np.array([p.pt for p in kp]), np.sqrt(desc)


def _match(x, y, size):
    p, d = x
    q, f = y
    if d is None or f is None:
        return None
    search = cv.BFMatcher()
    matches = search.knnMatch(d, f, k=2)
    pairs = sorted(
        (a.distance / max(0.01, b.distance), a.queryIdx, a.trainIdx)
        for a, b in matches
        if a.distance < 0.78 * b.distance
    )
    if len(pairs) < 18:
        return None
    used = set()
    ij = []
    for _, i, j in pairs:
        key = tuple(np.rint(q[j]).astype(int))
        if key not in used:
            used.add(key)
            ij.append((i, j))
    if len(ij) < 18:
        return None
    a, b = p[np.array(ij)[:, 0]], q[np.array(ij)[:, 1]]
    h, inliers = cv.findHomography(
        a, b, cv.USAC_MAGSAC, max(3.0, size * 0.008), maxIters=1500, confidence=0.998
    )
    if h is None or inliers.sum() < 16 or inliers.mean() < 0.25:
        return None
    mask = inliers.ravel().astype(bool)
    return a[mask], b[mask], h


def _refine(im, other, match):
    a, b, h = match
    rows, cols = im.shape
    # Warp before LK so a steep change of viewing angle need not look
    # like a translation in the original sensor coordinates.
    aligned = cv.warpPerspective(
        other, h, (cols, rows), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    )
    aa = a.astype(np.float32).reshape(-1, 1, 2)
    guess = cv.perspectiveTransform(b.astype(np.float32).reshape(-1, 1, 2), np.linalg.inv(h))
    opts = dict(
        winSize=(17, 17),
        maxLevel=1,
        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 20, 0.01),
        flags=cv.OPTFLOW_USE_INITIAL_FLOW,
    )
    into, ok, _ = cv.calcOpticalFlowPyrLK(im, aligned, aa, guess.copy(), **opts)
    back, ok2, _ = cv.calcOpticalFlowPyrLK(aligned, im, into, aa.copy(), **opts)
    reproj = cv.perspectiveTransform(into, h).reshape(-1, 2)
    keep = (
        (ok & ok2).ravel().astype(bool)
        & (np.linalg.norm((aa - back).reshape(-1, 2), axis=1) < 0.65)
        & (np.linalg.norm(reproj - b, axis=1) < 2.0)
    )
    if keep.sum() >= 20 and keep.mean() > 0.45:
        a, b = a[keep], reproj[keep]
    # Round-robin over occupied cells rather than taking a single
    # high-contrast cluster of matches.
    cell = (a / np.array([cols, rows]) * [12, 9]).astype(int)
    order = []
    bins = {}
    for i, c in enumerate(cell):
        count = bins.get(tuple(c), 0)
        order.append((count, i))
        bins[tuple(c)] = count + 1
    ids = [i for _, i in sorted(order)[:180]]
    return a[ids], b[ids]


def _area(p, shape):
    return cv.contourArea(cv.convexHull(p.astype(np.float32))) / np.prod(shape)


def observations(path, *, frames=20, long_edge=1120):
    """Return pixel matches in original, unrotated sensor coordinates."""
    if frames < 5 or frames > 80:
        raise ValueError("Choose 5 to 80 frames")
    images = []
    names = []
    stream = _read(Path(path), frames) if isinstance(path, (str, Path)) else iter(path)
    for name, im in stream:
        if im is None:
            raise ValueError(f"Unreadable image {name}")
        if not images:
            h, w = im.shape
            if min(w, h) < 96:
                raise ValueError("Frames are too small")
            scale = min(1.0, long_edge / max(w, h))
            small = round(w * scale), round(h * scale)
        if im.shape != (h, w):
            raise ValueError("All frames must have the same stored dimensions")
        images.append(cv.resize(im, small, interpolation=cv.INTER_AREA))
        names.append(name)
    if len(images) < 5:
        raise Insufficient("Need at least five frames")
    features = [_feature(im) for im in images]
    choices = sorted(range(len(images)), key=lambda i: -len(features[i][0]))
    anchors = [choices[0], *list(_indices(len(images), 5))]
    anchors = list(dict.fromkeys(anchors))
    # Reduced descriptor sets make the overlap search inexpensive.
    quality = {}
    for i in anchors:
        p, d = features[i]
        if d is None:
            continue
        score = 0.0
        for j in _indices(len(images), min(10, len(images))):
            if j == i:
                continue
            _, f = features[j]
            if f is not None:
                pairs = cv.BFMatcher().knnMatch(d[:500], f, k=2)
                score += np.sqrt(sum(x.distance < 0.73 * y.distance for x, y in pairs))
        quality[i] = score

    def sensor(p):
        return (p.astype(float) + 0.5) * [w / small[0], h / small[1]] - 0.5

    candidates = []
    for i in sorted(quality, key=quality.get, reverse=True)[:3]:
        pairs = []
        ids = []
        for j in range(len(images)):
            if i == j:
                continue
            m = _match(features[i], features[j], max(small))
            if m is None:
                continue
            p, q = _refine(images[i], images[j], m)
            if min(_area(p, images[i].shape), _area(q, images[i].shape)) < 0.018:
                continue
            pairs.append((sensor(p), sensor(q)))
            ids.append(j)
        candidates.append((i, ids, pairs))
        if len(pairs) >= 0.65 * (len(images) - 1) and len(pairs) >= 5:
            break
    if not candidates or max(len(c[1]) for c in candidates) < 4:
        raise Insufficient("Too few overlapping views. Keep a large, flat textured surface in view")
    i, ids, pairs = max(candidates, key=lambda c: len(c[1]))
    return (w, h), names, i, ids, pairs


def calibrate(path, *, frames=12, square=True, centered=True, pinhole=False):
    """Estimate intrinsics from a video or an image directory."""
    size, names, i, ids, pairs = observations(path, frames=frames)
    out = fit(pairs, size, square=square, centered=centered, pinhole=pinhole)
    out.update(
        schema="tiltcal.v1",
        reference=names[i],
        skipped=[v for j, v in enumerate(names) if j not in ids and j != i],
    )
    w, h = size

    def samples(p):
        return np.round(p, 2).tolist()

    out["reference_points"] = samples(np.vstack([p for p, _ in pairs]))
    for v, j, (p, q) in zip(out["views"], ids, pairs):
        v["id"] = names[j]
        v["pixels"] = samples(q)
        v["coverage"] = float(_area(q, (h, w)))
    out["coverage"] = float(_area(np.vstack([p for pair in pairs for p in pair]), (h, w)))
    if out["coverage"] < 0.45:
        out["flags"].append("Little border coverage. Fill more of the frame at several angles.")
    if len(pairs) < len(names) * 0.5:
        out["flags"].append("Fewer than half the frames matched the reference.")
    return out
