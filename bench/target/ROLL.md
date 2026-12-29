# Stereo calibration near a half turn

[Capture guide](../../docs/stereo.md) · [Pairing tests](PAIR.md) · [Experiment](roll.py) · [All 1,022 rows](roll.csv)

An upside-down camera can make stereo optimization start near the wrong rotation. In a controlled test concentrated around 180°, OpenCV's default initialization lost all reserved predictions in 32 of 250 runs. Trying a second starting pose recovered all 32. **Two simpler choices for the second pose worked equally well.** On the public photographs all four methods tied, including when the right images were rotated by 180°.

## What changes between runs

All four methods use the same detections, lenses, [consensus](PAIR.md), corner orders and retained development pairs. Only the initialization of OpenCV's fixed-intrinsics stereo optimization changes.

| Method in the CSV | Additional starting pose |
| --- | --- |
| `opencv` | None. Run the default optimizer once. |
| `first_pose` | Relative transform of the first retained pair |
| `rotation_mean` | [Chordal mean](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.mean.html) of the retained rotations and component-wise median translation |
| `tiltcal` | The relative pose selected by consensus on the development pairs |

The last three methods each run two optimizations, one default and one with `CALIB_USE_EXTRINSIC_GUESS`. They keep the finite fit with lower development RMS, favoring the default within 0.000001 px. Reserved images never decide between solutions. For the rotation average see [Hartley et al., section 5.5](https://users.cecs.anu.edu.au/~hartley/Papers/PDF/Hartley-Trumpf%3ARotation-averaging%3AIJCV.pdf#page=19).

[OpenCV 4.13.0](https://github.com/opencv/opencv/blob/4.13.0/modules/calib3d/src/calibration.cpp#L741-L821) initializes each rotation-vector component separately. Near a half turn, two almost identical rotations can have vectors pointing in opposite directions. Averaging the middle entries can then give a poor starting pose. For an even sample count the code uses the midpoint entry after partitioning and its preceding neighbor. [C++ partitioning](https://eel.is/c%2B%2Bdraft/alg.nth.element) leaves the lower partition unordered, so that neighbor can vary between implementations.

## Synthetic corners with known geometry

This is a regression test designed after observing a failure at 180°. The ten angles deliberately oversample that neighborhood. They cannot estimate the failure rate of typical rigs.

Each run uses 15 placements of a 9 × 6 grid and two 640 × 480 pinhole cameras with a known 400 px focal length and centered principal points. The right-from-left rotation is about the optical axis. Translation is (1.4, 0.1, 0.2) in board squares. The simulation projects corners directly, adding independent Gaussian noise with 0.2 px standard deviation per coordinate. The same 25 noise seeds and board poses recur at every angle. All four methods retained all 12 development pairs.

Each cell counts **complete runs out of 25**. A complete run predicts all 54 corners in both directions on each of three reserved views. These 324 pixel distances are correlated. In the 32 incomplete runs the optimizer returned a transform but no reserved pair could be projected in both directions.

| Roll | Default | First pose | Rotation mean | TiltCal |
| ---: | ---: | ---: | ---: | ---: |
| 0° | 25 | 25 | 25 | 25 |
| 90° | 25 | 25 | 25 | 25 |
| 179° | 25 | 25 | 25 | 25 |
| 179.9° | 24 | 25 | 25 | 25 |
| 179.99° | 13 | 25 | 25 | 25 |
| 180° | 15 | 25 | 25 | 25 |
| 180.01° | 16 | 25 | 25 | 25 |
| 180.1° | 25 | 25 | 25 | 25 |
| 181° | 25 | 25 | 25 | 25 |
| 270° | 25 | 25 | 25 | 25 |

For every control, run-level transfer p95 matched TiltCal to six decimals whenever both methods finished. Across the 250 TiltCal runs the largest p95 was 0.564395 px, the largest Euclidean translation error was 0.012009 square and the largest rotation error was 0.045599°. The CSV records transform errors even for finite solutions with zero checks. Empty pixel fields mean no measurements.

## Rotated photographs

We decoded the 13 [OpenCV stereo pairs](https://github.com/opencv/opencv/blob/fe38fc608f6acb8b68953438a62305d8318f4fcd/samples/data/stereo_calib.xml) and rotated the right pixels clockwise by whole quarter turns without interpolation. For each orientation we repeated corner detection and [lens estimation](README.md) on both sides, keeping the first ten positions for fitting. All four methods produced these same results. The rotation column is the angle of the fitted 3D rotation relative to identity, in the range 0–180°.

| Image turn | Rotation | Baseline in squares | Reserved pairs | Distances | Median px | p95 px |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0° | 0.331° | 3.323 | 3/3 | 324 | 0.248 | 0.633 |
| 90° | 89.777° | 3.322 | 3/3 | 324 | 0.240 | 0.624 |
| 180° | 179.780° | 3.320 | 3/3 | 324 | 0.222 | 0.616 |
| 270° | 90.223° | 3.320 | 2/3 | 216 | 0.241 | 0.676 |

At 270° the SB detector missed the last reserved board, `right14.jpg` at zero-based index 12. That row reports only the two measurable poses and the public API flags the run for review. All four orientations reuse one capture. The physical transform is unknown, so these figures measure transfer consistency.

## Two ways a low error can mislead

The last six rows run the public `calibrate_pair` API with a 1 px budget on rendered checkerboards and known 470 px pinhole lenses. The center stays 15 squares in front of the left camera as the board rotates about its vertical axis by 5° per frame. All three cases returned `candidate` before we saw these counterexamples. We then added a [one-sample shift check](../../docs/stereo.md#ambiguous-pairing) to the public API. All three now return `review` in time order, including the correctly synchronized one. This diagnoses an ambiguity. It cannot identify which camera moved or whether the clock was wrong.

| Input | True baseline in squares | Estimated baseline | Rotation error | Largest transfer error |
| --- | ---: | ---: | ---: | ---: |
| Same face and same instant | 1.500 | 1.499 | 0.010° | 0.555 px |
| Right exposure one step later | 1.500 | 2.809 | 5.002° | 0.532 px |
| Right camera sees the reverse of a two-sided pattern | 30.037 | 1.489 | 179.962° | 0.571 px |

Each case was run again with a fixed permutation of the first 12 pairs, keeping all pair identities and reserved views unchanged. All three reordered sets return `candidate`, including the two with incorrect baselines. Shuffling disrupts the adjacent-step test and leaves the same calibration ambiguity. These cases illustrate a limitation even after the warning was added.

The last two cases violate capture assumptions. At constant angular speed, a fixed time offset adds the same rigid motion to every pair. The solver can absorb that motion into the estimated camera transform. A symmetric board seen from behind can also support the wrong correspondence. Keep the same face visible, pause for each pair or synchronize exposures, vary the tilt axes and distance, and compare the recovered baseline with an independent measurement.

## Reproduce

Use the environment and pinned OpenCV images from the [target instructions](README.md#reproduce-from-the-repository-root). From the repository root, with the two folders under `$work/opencv`, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python bench/target/roll.py "$work/opencv" > "$work/roll.csv"
diff -u bench/target/roll.csv "$work/roll.csv"
```

We used Python 3.12.12, NumPy 2.6.0, SciPy 1.18.1 and opencv-python-headless 4.13.0.92 on Linux ARM64 with one OpenCV thread. Detection coverage, convergence and numerical results can vary across builds.
