# Geometry and diagnostics

[Herrera C., Kannala and Heikkilä, WACV 2016](https://users.aalto.fi/~kannalj1/publications/wacv2016.pdf) describe calibration from an unknown plane. [Ding et al., CVPR 2025](https://arxiv.org/abs/2501.07499) derive minimal solvers for focal recovery from three views. TiltCal fits one shared camera over an entire set of plane observations. It combines ordinary feature matching, a homography-based initializer, robust pixel refinement, refits and diagnostics. There is no learned prior or target detector.

## From frames to pixels

The [image front end](src/tiltcal/frames.py) samples frames uniformly and limits the working long edge to 1120 pixels. It computes RootSIFT descriptors, shortlists reference frames by match overlap and uses ratio filtering and MAGSAC homography consensus. Pyramidal Lucas–Kanade tracking after a preliminary warp can refine matches. When refinement has too few survivors the SIFT locations are retained. Matches are spread over occupied grid cells, with at most 180 per view. All coordinates are mapped back to original pixels.

Pass known matches directly to [the solver](src/tiltcal/solver.py) to use another front end.

```python
from tiltcal import observations, fit

size, names, anchor, other, pairs = observations("demo/frames", frames=12)
model = fit(pairs, size, centered=True, square=True, pinhole=False)
print(model["params"])
```

`size` is (width, height). Each pair contains two finite N × 2 NumPy arrays of corresponding original pixels. The first array is always in the **same reference image**. Matched features may differ across views. Each other image needs at least eight matches at the API boundary. Use more in practice. At least four other views are required and six enable split refits.

## Model

For a front-facing reference plane choose its distance gauge so that a point X on the plane satisfies nᵀX = 1, with the third component of n fixed to 1 by the scene scale. A reference ray a = (x, y, 1)ᵀ intersects the plane at a / (nᵀa). In view i its image ray is proportional to

```text
(Rᵢ + tᵢ nᵀ) a
```

Here Rᵢ maps from reference to view i. Translation has no physical unit. For normalized pinhole coordinates x, y, the forward model is

```text
r² = x² + y²
g = 1 + k₁ r² + k₂ r⁴
u = cx + fx x g
v = cy + fy y g
```

The principal point defaults to ((width − 1)/2, (height − 1)/2). Pixel centers have integer coordinates. The inverse radial mapping uses bounded Newton steps on the first increasing branch. Exported parameters use OpenCV ordering. A crop subtracts its origin from the principal point. A resize scales each focal entry by s and sends each principal coordinate c to (c + 0.5)s − 0.5.

## Fit

1. Normalize pixels by the long edge. Alternate radial fitting with weighted homography estimation. The initial distortion center is the image center.
2. In the tangent plane perpendicular to n, the calibrated homography acts as a rotation up to scale. Constrain two transformed orthogonal basis vectors to have equal length and remain perpendicular. Try several starting focal lengths and plane tilts. Recover initial relative poses by orthogonalization.
3. Minimize a robust log loss of one-way pixel transfer residuals across all views. The reference pixels are treated as measurements with fixed locations. Damped least squares eliminates each view's six pose variables via a Schur complement. Optimize shared camera parameters and the two plane components jointly with poses.
4. Refit from initialization three times. Each run omits one interleaved third of the non-reference views. The anchor and matching stage remain shared. These checks measure sensitivity to data selection. Common biases can persist across every split.

## Read the report critically

- **Coverage** is the area fraction of the convex hull of observed pixels across views. Empty regions inside that hull can still have little evidence. Inspect the map.
- **Transfer** measures residuals in the original sensor pixels. It depends on resolution, texture, planarity and feature localization. It cannot validate focal length by itself.
- **Turn** is optical-axis change relative to the reference. With only roll and translation, multiple focal lengths can fit exactly. A regression test exercises this ambiguity.
- **Warnings** include inadequate optical-axis change, narrow tilt variation, low coverage, poor matching, heavy residual tails, large split changes, invalid radial inversions and unphysical depths. Thresholds are heuristics. See [the implementation](src/tiltcal/solver.py) for exact definitions.
- **Preview** uses the fitted K as the rectified output K and nearest-neighbor resampling at display scale. For actual image processing, use full-resolution OpenCV undistortion with a chosen output matrix.

Freeing the principal point can help for a crop. It also weakens the constraints. A printed target with an independent test set is preferable when errors near the image border matter. For perspective on bias and uncertainty, see [Hagemann et al., Inferring bias and uncertainty in camera calibration](https://arxiv.org/abs/2107.13484).
