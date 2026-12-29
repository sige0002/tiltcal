# Check two fixed cameras on new views

[Inspect the example](https://sige0002.github.io/tiltcal/pair.html) · [Print a board](https://sige0002.github.io/tiltcal/checker.html) · [Comparison and perturbations](../bench/target/PAIR.md)

Use this when two cameras stay rigidly mounted and can see the same face of a flat checkerboard. One command estimates both lenses and a right-from-left transform. It then predicts where the board should appear in the other camera, on images excluded from calibration. This can reveal a bad pairing that two separate low lens residuals would miss.

Two independently moving wrist cameras need a time-dependent transform. A camera moving relative to the robot base also needs a separate hand–eye or base calibration. The fixed pair fit does not solve either problem.

## Capture

1. Keep resolution, orientation, focus, zoom and crop constant on each camera. The two image dimensions can differ.
2. Take corresponding stills with both cameras. Hold the board motionless for each pair or synchronize exposures. Use varied tilts and distances, with sharp corners across the overlap. Avoid grazing angles and include new board poses throughout the capture.
3. Save separate folders. Use identical file stems such as `0001.png` in each, or unique trailing integer IDs such as `left01.jpg` and `right01.jpg`. Keep every ID paired. Unique numeric suffixes sort by integer ID. Otherwise the stems must match and sort lexicographically. Matching IDs alone cannot establish timing.
4. Collect about 30 pairs. The default samples up to 40 uniformly and reserves the last fifth, including failed detections. When fitting the lenses, each needs at least nine distinct detected placements before the split. With supplied lenses, the transform needs at least five consistent paired development views and a strict majority among usable ones.

```sh
tiltcal pair left/ right/ --grid 9 6 --out rig
```

With existing calibrations, skip both lens fits. Use a measured square pitch for a metric translation. These example values assume 20 mm squares and a 2 px transfer budget.

```sh
tiltcal pair left/ right/ --cameras left.yaml right/result.json \
  --grid 9 6 --square-mm 20 --budget-px 2 --strict --out checked
```

The two camera inputs can also be single-camera [COLMAP tables](colmap.md). Prefer a separate recording for validation. Saved calibration hashes can exclude identical sampled pixels from the reserved set. Re-encoding, unsampled frames or external calibrations without history can defeat that check.

## Read the output

Open `report.html` offline. The cyan points are detections in the right camera. The orange segments show magnified differences between those points and predictions from the left pose and the fixed transform. The scale is reported for each image. View-level errors are in destination pixels. The overall distribution pools both directions. Compare directions separately in `pair.json` if resolutions differ.

`left.json` and `right.json` hold the two intrinsic calibrations. The homogeneous matrix in `pair.json` satisfies `X_right = R @ X_left + t`, with X right, Y down and Z forward. The translation and baseline use millimeters only with a measured pitch. Otherwise they use one square as the unit. Use a matching unit for 3D points. The inverse transform is the matrix inverse.

```python
import json
from pathlib import Path

import numpy as np

from tiltcal import Camera

result = json.loads(Path("rig/pair.json").read_text())
if result["status"] != "candidate":
    raise RuntimeError(result["warnings"])
T = np.asarray(result["right_from_left"])
right = Camera.read("rig/right.json")
# Here depth is in board squares, as in the first command.
left_xyz = np.array([[0.0, 0.0, 14.0]])
right_xyz = left_xyz @ T[:3, :3].T + T[:3, 3]
print(right.project(right_xyz))
```

Use aligned RGB or grayscale arrays directly with `calibrate_pair(left_frames, right_frames, grid=(9, 6))`. Both sequences must have the same length. Array positions determine the pairing, even when frames have names. For OpenCV BGR use `color_order="bgr"`. Pass `cameras=(camera_a, camera_b)` to hold intrinsics fixed. Write the dictionary and report with `save_pair(result, "rig")`.

The command exits with 1 for invalid input or an unusable fit, 2 for no measured checks or a point exceeding the pixel budget. With `--strict`, warnings also produce 2. An unflagged result still needs independent verification.

## Geometry and limits

Each detected board gives a pose in each camera. We enumerate two corner orders on rectangular grids and four on square grids. Every relative pose hypothesis predicts corner locations in both directions. The hypothesis with the lowest median across pairs supplies a consistency test. The gate is its median plus the larger of 1.25 px or 4.5 times the unscaled median absolute deviation. We use the retained correspondences in [OpenCV stereoCalibrate](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html) with intrinsics fixed. FOV and equidistant observations first map to virtual pinhole images for fitting, with a limit of roughly 78° off axis. Checks use the original pixel geometry.

Each reserved prediction uses a board pose from one image. Correspondence scoring resolves the small set of possible in-plane rotations using the detections, without adjusting the camera transform. This makes it unsuitable for identifying a physical origin marked on the board. A test point is part of a planar pattern, so errors include detection and pose error. Low transfer error alone does not establish 3D accuracy, clock alignment or accuracy in a robot base frame.

Hold the board still for **each** pair. A one-frame delay during rotation by the same angle per frame around a fixed axis can look exactly like a different camera placement. Viewing opposite faces of a symmetric pattern can also produce plausible, wrong results. Vary depth and the axis of tilt, use the same printed face and compare the estimated baseline with a physical measurement. A consistent timing or orientation error can pass a tight pixel budget.

For multiple cameras with more complicated overlap, time offsets, or coded targets, consider [Kalibr](https://github.com/ethz-asl/kalibr/wiki/multiple-camera-calibration) and [Multical](https://github.com/oliver-batchelor/multical).

## Ambiguous pairing

The report tests whether pairing the right image one sampled position earlier or later can explain the development set, too. This is a warning about the observations. TiltCal never changes your supplied image IDs or claims the cameras are synchronized.

For each offset with at least five retained adjacent pairs, we sample up to seven pairs evenly to propose transforms, enumerating the in-plane rotations. Each proposal predicts the *other* shifted pairs. A failed transfer counts as infinite error. If at least 80% of the other pairs have median symmetric transfer error at most 1.25 px for some proposal, the status becomes `review`. The threshold is a heuristic at the stored resolutions. `shift_tests` gives the nearest-rank 80th percentile and the baseline of the best seed. These alternative transforms have no final refinement. They never affect the fit or use the reserved images. Offsets count sampled rows, which may be further apart than one video frame. Array names have no role in pairing.

A [rendered example](../bench/target/ROLL.md#two-ways-a-low-error-can-mislead) shifts a board moving 5° per frame. With 25 mm squares the estimated baseline jumps from about 37.5 to 70.2 mm, while every reserved reprojection stays below 1 px. Both the original and the delayed sequence trigger the warning. Reordering the same pairs hides it, and small timing offsets can go undetected. Check exposure timestamps, pause the board, vary its poses and verify the physical baseline.

## Solver initialization

A camera mounted upside down can make rotation-vector averaging unstable. We run the normal OpenCV initialization and also try the best development-pair hypothesis as an initial transform. Keep the default unless it fails or the second fit lowers stereo RMS by over 0.000001 working pixels. See [the near-180° study](../bench/target/ROLL.md) for 250 noise/rotation cases, four transformations of the public sample rig and equally effective alternative initializations. OpenCV's rational, thin-prism and tilted-sensor models stay enabled when supplied as fixed intrinsics.
