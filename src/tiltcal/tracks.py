"""Sparse, cycle-consistent correspondences for shared-lens bundle adjustment."""

from __future__ import annotations

import cv2 as cv
import numpy as np

from .frames import _area
from .solver import Insufficient


def _sift(gray):
    sift = cv.SIFT_create(nfeatures=2300, contrastThreshold=0.018, enable_precise_upscale=True)
    k, desc = sift.detectAndCompute(gray, None)
    if desc is None or len(desc) < 15:
        return None
    # Several orientations of one keypoint share a track node.
    order = np.argsort([-v.response for v in k], kind="stable")[:1750]
    xy = np.array([v.pt for v in k])[order]
    _, first, rev = np.unique(
        xy.round().astype(int), axis=0, return_index=True, return_inverse=True
    )
    d = desc[order]
    return xy[first], rev.ravel(), np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1.0))


def _unique(left, right, matcher, quick):
    if left is None or right is None:
        return None
    p, pi, pd = left
    q, qi, qd = right
    if quick:
        m = matcher.knnMatch(pd[:400], qd[:650], k=2)
        if sum(a.distance < 0.78 * b.distance for a, b in m) < 7:
            return None
    m = matcher.knnMatch(pd, qd, k=2)
    raw = sorted(
        (a.distance / b.distance, pi[a.queryIdx], qi[a.trainIdx])
        for a, b in m
        if a.distance < 0.8 * b.distance
    )
    used_p = set()
    used_q = set()
    unique = []
    for ratio, i, j in raw:
        if i in used_p or j in used_q:
            continue
        used_p.add(i)
        used_q.add(j)
        unique.append((i, j, ratio))
    if len(unique) < 18:
        return None
    ix = np.array(unique)
    a, b = p[ix[:, 0].astype(int)], q[ix[:, 1].astype(int)]
    return a, b, ix


def _match(left, right, matcher, shape, quick):
    raw = _unique(left, right, matcher, quick)
    if raw is None:
        return None
    a, b, ix = raw
    motion = np.linalg.norm(a - b, axis=1)
    static = motion < max(1.4, 0.002 * max(shape))
    if static.mean() > 0.55 and static.sum() > 15 and _area(a[static], shape) > 0.22:
        return False
    # Keep potentially useful short baselines to seed longer tracks.
    try:
        F, ok = cv.findFundamentalMat(a, b, cv.USAC_MAGSAC, 2.2, 0.999, 1200)
    except cv.error:
        # OpenCV 4.13 sometimes fails to decompose a degenerate minimal sample.
        return None
    if F is None or ok is None or ok.sum() < 16 or ok.mean() < 0.23:
        return None
    mask = ok.ravel().astype(bool)
    if _area(a[mask], shape) < 0.035:
        return None
    return ix[mask]


def _assemble(features, links, n):
    # Edges with repeated third-view support are joined first.
    graph = {}
    for _, a, b in links:
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    edges = sorted(((-len(graph[a] & graph[b]), cost, a, b) for cost, a, b in links))
    roots = {}
    members = {}
    for _, _, a, b in edges:
        i, j = roots.get(a, a), roots.get(b, b)
        if i == j:
            continue
        g = members.get(i, {a[0]: a[1]})
        h = members.get(j, {b[0]: b[1]})
        if g.keys() & h.keys():
            continue
        if len(h) > len(g):
            i, j, g, h = j, i, h, g
        for node in h.items():
            roots[node] = i
        g.update(h)
        members[i] = g
        members.pop(j, None)
    groups = sorted((v for v in members.values() if len(v) >= 3), key=lambda v: -len(v))
    xy = np.full((n, len(groups), 2), np.nan)
    for j, track in enumerate(groups):
        for frame, key in track.items():
            xy[frame, j] = features[frame][0][key]
    return xy


def build(images, facts=None):
    if facts is None:
        facts = {}
    n = len(images)
    shape = images[0].shape
    features = [_sift(im) for im in images]
    matcher = cv.BFMatcher()
    links = []
    still = good = tested = 0
    for gap in range(1, n):
        for i in range(n - gap):
            j = i + gap
            tested += 1
            match = _match(features[i], features[j], matcher, shape, gap > 2)
            if match is False:
                still += 1
            elif match is not None:
                good += 1
                links.extend((float(d), (i, int(a)), (j, int(b))) for a, b, d in match)
        if gap == 2 and still >= n and good < 3:
            break
    facts.update(stationary_pairs=still, moving_pairs=good, compared_pairs=tested)
    if still > good and (still >= n or still > 3 * good):
        raise Insufficient(
            "Stationary background dominates the clip. Trim to camera motion or move around a static scene."
        )
    if good < 4:
        raise Insufficient("Not enough pair overlap. Try slower motion or a shorter section.")
    xy = _assemble(features, links, n)
    if xy.shape[1] < 35:
        raise Insufficient("Need more tracks visible in at least three views.")
    facts["tracks"] = xy.shape[1]
    return xy, facts
