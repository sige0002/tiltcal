# When does a short RGB clip give a useful camera?

[Interactive comparison](https://sige0002.github.io/tiltcal/compare.html) · [Reproduce](REPRODUCE.md) · [Per-input results](release/errors.csv) · [Summary](release/summary.csv) · [Region and camera splits](release/regions.csv) · [Independent board checks](release/board-errors.csv)

A focal estimate can look good while rays at the edge miss the intended point. In 25 even-numbered MonoVO recordings, COLMAP FOV with a final adjustment was within 5% of the reference focal length **25 times**. Only **8** passed the full-grid position test. TiltCal's adaptive solver got **23** focal successes and **11** grid successes.

The strongest reason to use the tool is to test this on **your own camera**. [Compare two calibrations on a new board recording](../../docs/guide.md#verify-on-a-new-board-capture), inspect [the effect of preprocessing](../preprocessing/REAL.md), or [check a stereo transform](../target/PAIR.md). No reference calibration is required for these operations.

For a policy that returns image locations, [measure the effect of rounding coordinates](QUANTIZE.md) on these two TUM cameras or on a separate board capture of your own.

## What we counted

* Use 32 images per clip, 207 inputs in total. These are repeated uses of a small number of cameras. The data include rectified images, strong fisheyes, robotic wrists and RGB-D cameras. This is an internal comparison with public reference values. We did not submit poses to a leaderboard.
* Take a 9 × 7 grid from 10% to 90% of each stored image axis. For each pixel, unproject with the estimated and reference models, normalize both bearings to Z = 1 and take the Euclidean distance between their XY components times 500 mm. The main count requires **every one of the 63 distances to be at most 10 mm**. No external calibration enters the TiltCal image estimators.
* Exclude only the DROID RAD wrist from ray scoring because of an unresolved image-orientation question. Keep it for focal scoring. A failed estimate, failed inversion or invalid forward hemisphere misses the threshold. Counts include `review` estimates. A `candidate` means no internal warning. The [decisions](release/decisions.csv) list actual reasons. The denominators are 206 for rays and 207 for focal length.
* Report medians over available results, and wins on common valid grids. Median angle means the median of the per-recording median angular separation of the 63 **unit** rays. Focal error uses the relative error of the mean central focal scale, including the FOV projection derivative and the UCM center derivative. An intrinsics comparison excludes depth, motion, synchronization and camera-to-robot errors.
* Whole-grid validity is required even when displaying the exploratory center 5 × 3 or outer 48 points. The lens subsets and the central region were inspected after seeing the main results. No independence assumption or confidence interval is attached to these window counts.

## Scene splits

Each row is one paired comparison. The two entries in a cell follow the method order. The last column counts strictly smaller maximum errors for the first method, with ties contributing to neither side. Numbers in the maximum column are medians of per-clip maxima in mm. Availability can change the population in each median.

| Set | TiltCal / COLMAP | Valid grids | Within 10 mm | Median maximum | First method wins |
| --- | --- | ---: | ---: | ---: | ---: |
| ETH3D test | Adaptive / LOW_BA | 26 / 25 | 17 / 14 | 6.80 / 8.88 | 21 of 25 |
| ETH3D test | Adaptive / LOWG_BA | 26 / 28 | 17 / 15 | 6.80 / 9.31 | 22 of 26 |
| MonoVO even | Adaptive / FOV_BA | 25 / 25 | 11 / 8 | 14.42 / 24.37 | 18 of 25 |
| TUM VI rooms 4–6 | Fisheye / FISH4_BA | 18 / 18 | 0 / 0 | 849 / 1,607 | 15 of 18 |
| TUM VI rooms 4–6 | Fisheye / FISHR_BA | 18 / 18 | 0 / 0 | 849 / 1,734 | 13 of 18 |
| TUM VI rooms 4–6 | Fisheye / FISHG_BA | 18 / 18 | 0 / 0 | 849 / 1,485 | 12 of 18 |

**ETH3D.** Coverage matters. The guided-matching COLMAP control produced two more grids. Across all 35 inputs, 12 met the limit with both, 5 only with TiltCal, 3 only with COLMAP, and 15 with neither. One of the three COLMAP-only successes had no TiltCal estimate. Only 5 of 35 TiltCal results had no warning. All five met the 10 mm criterion. Nine clips had no estimate. The test and development scenes share hardware and calibration. A leave-one-out lookup of other published labels at the same resolution gives 35/35. Use a verified calibration for that exact stream if you have one.

**MonoVO.** The initial FOV comparison underestimates what COLMAP can achieve with higher-resolution features. Its full-size FOV control with BA reached 10/25. Adding guided matching to the full-size run yielded 6/25. All 11 adaptive successes came from the 15 inputs with the narrower lens. On the 10 wider-lens inputs it achieved **0/10** on the complete grid. A threshold on the focal length alone hides this. The separately developed fisheye mode got 12/25 in an exploratory replay.

**TUM VI.** The adaptive solver had 0.219° median angular error on rooms 1–3, versus 0.149° for FISH4_BA. We developed a separate option on those rooms, then tested it on rooms 4–6 with the same two devices. For these later rooms the planned angular comparison was **0.089° against 0.138°**, with 12/18 lower angles. Stronger checks after seeing that result gave 0.135° for FISHR_BA and 0.148° for FISHG_BA. TiltCal won 11/18 and 14/18 angles respectively. The adaptive setting reached 0.104°. Every explicit fisheye result in the later rooms was flagged for review.

Why can 0.089° coexist with 849 mm? The extreme reference rays in the two cameras reach roughly 13.5 m and 17.3 m from the axis on the Z = 500 mm plane. Almost grazing rays amplify small angular changes. On the center 15 points, the median of maxima fell to 1.38 mm for TiltCal fisheye, 2.58 mm for FISH4_BA and 2.17 mm for FISHR_BA. All three passed 18/18 there. The change of region alters the practical conclusion.

### Development and repeated hardware

| Inputs | Adaptive within 10 mm | Comparison | What the result leaves open |
| --- | ---: | --- | --- |
| ETH3D train, 61 | 31 | LOW_BA 23 | A subset informed the principal-point prior |
| MonoVO odd, 25 | 9 | FULL_BA 10 | We used these scenes to develop the FOV solver |
| TUM VI rooms 1–3, 18 | 0 | FISH4_BA 0 | Used to develop the optional fisheye model |
| DROID wrists, 13 | 6 of 12 scored | LOW_BA 3, family prior 6 | 13/13 focal errors below 5%. 11 candidates, 10 with ray references |
| TUM RGB-D, 6 | 1 | OPEN_BA 3 | The competing threshold result is stronger |
| EuRoC, 6 | 6 | FISH_BA 4 | Two lenses across three flights |

On the even MonoVO clips three of fourteen unflagged adaptive estimates missed the threshold. One different counterexample uses the explicit fisheye replay on sequence 36. Internal refits changed the grid by up to 7.02 mm and tracking splits by 5.04 mm, both below the 10 mm comparison threshold. The external maximum reached 11.59 mm. This run used no budget at fit time. Internal stability measures sensitivity to the chosen changes. It cannot bound shared bias.

### A second test on measured board corners

We held lens parameters fixed from four TUM RGB-D clips and tested on separate board images from the same devices. Each pose uses half the 48 corners. Measure the remaining 24 on the board plane in square lengths. The columns below give p95 over the measured corners. Direct homography fits XY from the same pose inputs without using the camera estimate. A planar comparison can hide lens errors that matter at other distances.

| Lens estimated from | Measured points | Adaptive | OPEN_BA | Direct homography |
| --- | ---: | ---: | ---: | ---: |
| freiburg1_room | 1,560 | 0.03305 | 0.03115 | 0.03281 |
| [freiburg1_xyz](https://sige0002.github.io/tiltcal/verify.html) | 1,560 | 0.03386 | 0.03890 | 0.03281 |
| freiburg2_pioneer_360 | 1,536 | 0.02030 | 0.03825 | 0.01702 |
| freiburg2_xyz | 1,536 | 0.01701 | 0.02447 | 0.01702 |

These are two cameras. The first recording set contributed 65 of 65 board images and the second 64 of 66. The two estimates from a device reuse the same test board images. We excluded Freiburg 3 because its provided images use a different processing mode. [Every comparison](release/board-errors.csv) includes detections and usable poses. We omit GeoCalib radial from this board test because its inverse series differs from the Brown camera model used by the board checker.

## Controls

[COLMAP settings](controls.py) · [GPU settings](networks.py) · [Scoring code](score.py) · [Reconstruction starts](SEED.md)

Use COLMAP 4.2.1 CPU, shared intrinsics, SIFT, exhaustive matching, incremental mapping, one configured worker per stage and a fixed random seed. Use the component with most registered images, breaking ties by point count then component index. We report its number of registered images even if it is small. The mapper refines focal length while keeping the principal point fixed. A suffix `_BA` adds a final joint refinement including the principal point. The earlier `RADIAL` column already includes that step. Default inputs are downsampled to at most 960 pixels on the long edge for both systems. The FULL variants retain input resolution. Runtimes are not compared.

| Name | Camera model | Start as a fraction of the long edge | Other settings |
| --- | --- | ---: | --- |
| SIMPLE_PINHOLE, SIMPLE_RADIAL | As named | COLMAP default | [Original runner](../work/colmap_control.py) |
| RADIAL | RADIAL | 0.8 | [Original additional BA](../work/colmap_radial_ba.py) |
| LOW, LOWG | SIMPLE_PINHOLE | 0.8 | Minimum angle 3°, 50 initial inliers |
| OPEN, OPEN5 | OPENCV | 0.8, 0.5 | Standard 16° and 100 initial inliers |
| FOV, FULL, FULLG | FOV | 0.5 | Omega 0.9, standard initialization |
| RELAX | FOV | 0.4 | Omega 0.9, 3°, 50 inliers |
| FISH | OPENCV_FISHEYE | 0.5 | Standard initialization |
| FISH4, FISHG | OPENCV_FISHEYE | 0.4 | 3°, 50 inliers |
| FISHR | RADIAL_FISHEYE | 0.4 | 3°, 50 inliers, two angular coefficients |

LOWG, FULLG and FISHG enable guided feature matching. These three and FISHR are extra controls added after the initial comparisons. The FOV and fisheye families receive explicit camera parameters. Early runs using a default focal factor alone failed to supply the prior expected by [COLMAP two-view verification](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/estimators/two_view_geometry.cc). The reported controls correct this. A review also caught a missing pair of higher-order coefficients in the FISHG export. We reran all 36 FISHG inputs and reject incomplete fits at collection time. All COLMAP model parameters are converted to the convention where the top-left pixel center is at (0, 0).

**Learned cameras.** [AnyCalib](https://github.com/javrtg/AnyCalib) uses the authors' general model per frame. Show the first frame and an elementwise median across usable estimates. Additional variants use the pinhole checkpoint on ETH3D and DROID, and the unified camera model with general and distorted checkpoints on MonoVO. [GeoCalib](https://github.com/cvg/GeoCalib) runs with shared intrinsics across all 32 frames. These controls get a per-dataset model family. They are direct predictions without joint structure refinement. We also tested an [additional learned start for geometric estimation](SEED.md). It kept exactly the same 41 passing clips out of 102 with ray references.

**Failure accounting.** A failed grid means the scorer could not validate all required inverses with the selected model and implementation. Brown distortion uses iterative OpenCV inversion with a forward residual check of 0.2 px. Alternative numerical methods may recover some grids. The GeoCalib radial model uses its own approximate inverse series. The angular model checks the forward, monotone branch. These models have different numerical domains. The direct network results only measure these specific configurations on this strict geometry task. They do not characterize single-image usability, gravity estimation or inference throughput.

## Where the algorithms came from

* [Solonets et al., WACV 2026](https://openaccess.thecvf.com/content/WACV2026/papers/Solonets_Global_Focal_and_Radial_Distortion_Averaging_from_Radial_Fundamental_Matrices_WACV_2026_paper.pdf) and [Joint Global Camera Calibration and Gravity Refinement](https://arxiv.org/abs/2612.33626) discuss how focal length and radial distortion interact across views. Here a low-dimensional curvature search tests correspondences before metric reconstruction. We do not use gravity or global radial fundamental matrix averaging.
* [RayCal](https://arxiv.org/abs/2612.16551) studies progressive retracking under strong distortion. Our [guided pipeline](../../src/tiltcal/guided.py) obtains additional tracks after provisional dewarping and can retry sparse inputs with optical flow. The [FOV path](../../src/tiltcal/fov.py) profiles curvature on original feature matches. It switches in adaptive mode at curvature at least 1.35 and support gain at least 4%. Initial focal ratios are 0.45, 0.8 and 1.4 for guided and 0.42, 0.65 and 0.95 for FOV. Alternating pose recovery, triangulation and joint robust adjustment refine the lens.
* [Kannala and Brandt](https://pubmed.ncbi.nlm.nih.gov/16886867/), [TUM VI](https://arxiv.org/abs/1804.06120) and [TUM MonoVO](https://arxiv.org/abs/1607.02555) motivate the wide-angle tests. The separate [fisheye solver](../../src/tiltcal/fisheye.py) seeds from FOV, revisits discarded peripheral matches and refines an angular polynomial with three free coefficients. See [the development choices](FISHEYE.md).
* [Inferring bias and uncertainty in camera calibration](https://arxiv.org/abs/2107.13484) motivates checking model bias separately from internal variation. We publish track splits, flags, [external lens errors](release/errors.csv), and independent observations on a plane. A small residual can coexist with poor accuracy elsewhere.
* [CalibAnyView](https://arxiv.org/abs/2605.14615), [DroidCalib](https://github.com/boschresearch/DroidCalib), [GenSfM](https://github.com/Ivonne320/GenSfM) and RayCal are relevant alternatives we have **not** benchmarked here. The TiltCal code implements its own solver. There is no claim of reproducing those papers or establishing state of the art.

## Audit trail

The experiments were staged. [Initial protocol](PROTOCOL.md) · [Center regularization](OFFSET.md) · [Wide-angle split](WIDE.md) · [TUM VI](VI.md) · [Fisheye follow-up](FISHEYE.md) · [Fourth start](SEED.md) · [Pinned revisions and commands](REPRODUCE.md)

[Inputs and hashes](release/references.csv) · [Camera parameters](release/fits.csv) · [Branches and warnings](release/decisions.csv) · [All per-input metrics](release/errors.csv) · [Summary](release/summary.csv) · [Paired subsets](release/regions.csv) · [Physical plane observations](release/board-errors.csv)
