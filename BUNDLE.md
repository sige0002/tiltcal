# Estimating a lens from a moving camera

[Browse the real examples](https://sige0002.github.io/tiltcal/bundle.html) · [Results and reproduction](bench/bundle/README.md) · [Command and Python API](WORK.md)

Use this when you have a short RGB recording and no reliable intrinsics for the stored image mode. A moving wrist looking at a textured workspace is a good starting point. Keep a validated factory calibration for that exact resolution, crop and focus if you have one.

```sh
tiltcal work wrist.mp4 --geometry bundle --check-gray --out lens
tiltcal work wrist.mp4 --geometry bundle --repeat second.mp4 --budget-mm 10 --out repeat
```

Open `lens/report.html`. A candidate is provisional. Verify against a separate target or trusted calibration before using it for geometry. With a fixed camera, moving fingers and tools can mimic camera motion. Try [tilting a textured plane](METHOD.md) instead.

## What the fit can recover

Each recording gets a single, fixed central pinhole projection. The solver assumes square pixels at the working resolution, zero skew and zero tangential distortion. It compares a centered pinhole against two alternatives with an adjustable principal point and either one or two radial terms. It cannot estimate absolute scale. The left and right cameras in a recording have to be separated before use. A multi-input command processes them independently.

The solver sees grayscale pixels, dimensions and their order. It needs no robot model, camera pose, IMU, focal metadata, learned weights or calibration target. A reference passed to `--compare` only enters the ray comparison after fitting. The selected parameters remain the same even if the reference changes the warning status.

## Reconstruction and refinement

1. **Build tracks.** [Feature matching](src/tiltcal/tracks.py) runs on the CPU with the long edge capped at 960 pixels. RootSIFT descriptor ratios, one-to-one matches and a MAGSAC fundamental matrix filter produce pairwise links. A short descriptor check skips unlikely distant pairs. Links supported by common third views get priority. A component can contain at most one keypoint per view. An open three-view chain is allowed.
2. **Check motion.** The pair test looks for stationary matches spread across the image. A majority of stationary pairs with enough support stops estimation. Tracks must span at least three images and their 2D position standard deviation must exceed 0.9% of the long edge. This discounts objects attached to the camera, including grippers. It can also discard useful slow motion.
3. **Initialize geometry.** [Rank pairs](src/tiltcal/reconstruct.py) by coverage, motion, count and the fraction poorly explained by a homography. Test five coarse radial shapes on the same pairs using soft Sampson support. A nonzero warp must improve support by more than 4%. Try initial focal lengths of 0.45, 0.8 and 1.4 times the long edge. Score essential matrix solutions using positive depth, parallax and support.
4. **Grow each reconstruction.** Triangulate by intersecting world-space rays in least squares. Remove inconsistent observations and require angular spread. Add new cameras with robust PnP, then alternate joint refinement and triangulation. Each pass can readmit tracks previously rejected. Poses and landmarks use the arbitrary scale of the initial baseline.
5. **Select a component.** Sum robust reprojection support. Weight each landmark by its image motion, discount long tracks by the square root of their observation count and exclude tracks supported by fewer than three registered views from this score. This avoids favoring a small, very clean submodel or a long static feature. Inspect all three starts in the viewer.
6. **Compare lens models.** [Reserve every fifth eligible track](src/tiltcal/bundle.py) after initialization. For each model, refine the cameras and remaining 3D points, then fit only the reserved point positions with cameras frozen. Rank by mean `log(1 + squared reprojection distance)` in working pixels plus `0.35 × (lens DOF − 1) × log(reserved observations) / training observations`. Geometry filters, point admission, pose initialization and the starting focal length use the complete track set. Reserved observations are reused to estimate their own 3D locations. **This is an internal model comparison.** The independent accuracy measurements use other recordings with external references.
7. **Refit and inspect.** Refit the selected lens on all admitted observations. The report uses multi-view tracks for coverage and the reprojection median. An observation can help optimize poses with just two registered views. The frame trace counts landmarks seen in at least three registered views. The reported used-frame count requires at least 12 admitted observations per frame. A frame below that threshold can still affect a fit.

### Numerical details

[Bundle adjustment](src/tiltcal/adjust.py) minimizes a robust Cauchy reprojection loss with damped Gauss–Newton steps. Analytic Jacobians cover a left pose update, the shared intrinsics and the 3D landmarks. The Schur complement eliminates the point blocks before solving for camera and lens increments. The first active pose is anchored. Damping handles scale ambiguity. Principal point offsets and distortion have soft zero-centered penalties. The focal length is optimized in log space with bounds of 0.23 to 3.5 times the long edge. Soft penalties and bounds affect the answer in weak scenes.

Write `p = f (X/Z, Y/Z)` in camera coordinates, `L` for the working long edge and `u = ‖p‖² / L²`. The prediction is `c + p (1 + a u + b u²)`. Optimizing `a,b` in image units separates the radial shape scale from the focal initialization. For OpenCV export use `k1 = a (f/L)²` and `k2 = b (f/L)⁴`. Each native-resolution scale factor `s` uses `f′ = s f` and `c′ = s (c + 0.5) − 0.5`. Integer rounding during resizing can yield a small difference between exported fx and fy.

### What can trigger review

* Too few views or multi-view landmarks, weak sensor coverage, narrow angular motion, conflicting initializations, extreme parameters, large residuals, radial folding, or invalid inverse rays.
* `focal_noise_gain_pct` estimates local relative focal sensitivity under an assumed one-working-pixel independent isotropic noise model. It projects out point, pose and other fitted lens directions in the linearized normal equations without lens priors. Missing or high sensitivity triggers review. The estimate ignores outliers, pixel correlation and bias.
* Four local refits omit successive quarters of the well-supported views. Each begins at the full solution and retains the same track graph and model. An optimizer that accepts no step contributes no refit. Stability can reflect a shared local minimum.
* Optional `--check-gray` reruns a returned estimate with the lowest grayscale bit cleared. It retains the original result, reports any disagreement and can withhold YAML. On a one-shot Python iterator the sampled frames are buffered. This check costs roughly another fit.
* A user budget is evaluated over the available 63-point ray grids. A 10 mm grid budget does not establish 10 mm positioning accuracy. See the [failure examples](bench/bundle/README.md#where-it-breaks).

## Research behind the choices

| Source | Use in this implementation | Important difference |
| --- | --- | --- |
| [RayCal, December 2026 preprint](https://arxiv.org/abs/2612.16551) | Revisit the set of usable multi-view points after geometry improves. | RayCal estimates a continuous camera ray field. TiltCal keeps a constrained OpenCV model and retries existing sparse matches. |
| [Robust Multi-view Camera Calibration from Dense Matches](https://arxiv.org/abs/2512.15608) | Coverage and parallax matter when choosing initial and subsequent views. | The paper studies dense matches. This solver uses sparse RootSIFT. |
| [Joint Global Camera Calibration and Gravity Refinement from Learned Priors](https://arxiv.org/abs/2612.33626) | Separate the radial shape parameterization from focal scale. | TiltCal has no gravity term, learned prior or global view-graph solver. |
| [Kocur et al. on sampled distortion](https://arxiv.org/abs/2505.00866) and [their code](https://github.com/kocurvik/rd) | Test discrete undistortion hypotheses before pinhole initialization. | Here a clip shares a small polynomial grid and one selected warp. |
| [COLMAP](https://github.com/colmap/colmap) and [its principal point guidance](https://colmap.github.io/faq.html#principal-point-refinement) | Incremental reconstruction, late adjustment of the principal point and a strong experimental control. | TiltCal targets a single shared lens, explicit diagnostics and ROS export. |
| [Pixel-Perfect SfM](https://github.com/cvg/pixel-perfect-sfm) | Motivated checking whether subpixel feature alignment helps the final calibration. | A nonlearned patch-alignment prototype reduced some pixel residuals but worsened focal error on some development clips. It was left out. This was not a run of PixSfM. |

The numerical solver is a separate implementation. We did not run RayCal, learned image matchers or neural calibration systems in the benchmark. The comparison supports claims about the named CPU controls and clips only.
