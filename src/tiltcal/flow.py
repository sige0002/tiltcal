"""Recover short tracks from nearby frames when descriptors cannot link views."""

from __future__ import annotations

import cv2 as cv
import numpy as np

from .solver import Insufficient


def _follow(im, next_im, points):
    h, w = im.shape
    params = dict(
        winSize=(19, 19),
        maxLevel=3,
        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 22, 0.01),
    )
    ahead, ok, err = cv.calcOpticalFlowPyrLK(im, next_im, points, None, **params)
    back, rev, _ = cv.calcOpticalFlowPyrLK(next_im, im, ahead, None, **params)
    keep = ok.ravel().astype(bool) & rev.ravel().astype(bool) & (err.ravel() < 23)
    keep &= ((ahead > 4) & (ahead < np.array([w, h]) - 5)).all(1)
    keep &= np.linalg.norm(back - points, axis=1) < 0.7
    if keep.sum() >= 15:
        try:
            _, inlier = cv.findFundamentalMat(
                points[keep], ahead[keep], cv.USAC_MAGSAC, 1.8, 0.998, 700
            )
        except cv.error:
            inlier = None
        if inlier is not None:
            keep[keep] = inlier.ravel().astype(bool)
    if keep.sum() < 12:
        keep[:] = False
    return ahead, keep


def flow_tracks(images):
    # Periodic new features cover disocclusions and avoid very long drift chains.
    size = max(images[0].shape)
    groups = []
    for i in range(0, len(images) - 2, 2):
        p = cv.goodFeaturesToTrack(images[i], 370, 0.007, max(7, 0.016 * size), blockSize=5)
        if p is None:
            continue
        p = p[:, 0]
        group = np.full((len(images), len(p), 2), np.nan)
        group[i] = p
        ids = np.arange(len(p))
        for j in range(i + 1, min(i + 9, len(images))):
            ahead, keep = _follow(images[j - 1], images[j], p)
            if not keep.any():
                break
            ids, p = ids[keep], ahead[keep]
            group[j, ids] = p
        group = group[:, np.isfinite(group[:, :, 0]).sum(0) >= 3]
        if group.shape[1]:
            groups.append(group)
    if not groups:
        raise Insufficient("No stable flow tracks. Use a shorter part of the recording.")
    return np.concatenate(groups, axis=1)
