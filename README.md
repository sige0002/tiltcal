# TiltCal

[**Compare 207 clips**](https://sige0002.github.io/tiltcal/compare.html) · [Check a work surface](https://sige0002.github.io/tiltcal/verify.html) · [Inspect a stereo rig](https://sige0002.github.io/tiltcal/pair.html) · [日本語](README.ja.md) · [Guide](docs/guide.md)

**Estimate a camera from video, then check what a pixel means on your work surface.** Start with a moving wrist camera, a fixed camera looking at a board, or an existing calibration. TiltCal runs locally on CPU. The core needs no trained weights, camera database, robot poses or ROS installation.

```sh
python -m pip install git+https://github.com/sige0002/tiltcal.git
tiltcal solve demo --frames 12 --out example
```

Open `example/report.html`. The built-in example includes a simulated moving camera and a stationary control. Expect a lens for one and insufficient motion for the other. Use Python 3.10+ and a separate empty output folder per run.

[![Interactive comparison on the same ETH3D frames, including estimates, warnings, and sensor position errors](docs/compare-preview.png)](https://sige0002.github.io/tiltcal/compare.html)

## Start with what you have

| Input | Command | What to inspect |
| --- | --- | --- |
| Moving camera, static background with depth variation | `tiltcal solve wrist.mp4 --out lens` | Intrinsics, distortion, coverage and sensitivity to changed views |
| Two clips from one unchanged camera | `tiltcal solve a.mp4 --repeat b.mp4 --out repeat` | Disagreement at 63 sensor positions |
| Fixed camera watching an arm | `tiltcal target board.mp4 --grid 9 6 --out fixed` | Move the [printed board](https://sige0002.github.io/tiltcal/checker.html). Check unused views and the OpenCV comparison |
| Existing COLMAP or ROS calibration | `tiltcal verify cameras.bin fresh.mp4 --grid 9 6 --out check` | Errors on points excluded from fitting the board pose |
| Two rigidly mounted cameras | `tiltcal pair left/ right/ --grid 9 6 --out rig` | Both lenses, a right-from-left transform and transfer errors on reserved pairs |
| Model predicts pixels after crop and resize | [Use the actual preprocessing](docs/preprocessing.md) | Reject padding and recover rays or [XY on a checked plane](docs/pixels.md) |

For a wrist clip, move sideways and change pitch and yaw. Keep focus, crop and zoom fixed. The default takes 32 overlapping images. With a known fisheye, try `--geometry fisheye`. For a fixed camera the arm's motion alone is usually inadequate. A checkerboard with ten by seven squares has nine by six inner corners. [Capture instructions, time windows, arrays and bags](docs/guide.md)

## Already have a calibration?

Keep your current pipeline. Read [COLMAP camera tables](docs/colmap.md), ROS camera_info YAML or TiltCal JSON. Test two calibrations on the **same new images** with a measured square size. Here the pitch is 20 mm and the tolerance is 2 mm.

```sh
tiltcal verify lens/cam-01/result.json fresh.mp4 --against cameras.bin \
  --grid 9 6 --square-mm 20 --budget-mm 2 --strict --out paired
```

Open `paired/report.html` to see both coverage and error. Select one view and click a pixel to get its lookup command. Each lens has its own pose fit using the same alternating board corners. The remaining corners measure XY errors in the board plane. A pose can absorb some lens error. Use another recording if you choose a model from this comparison.

**Try one point now.** Download `checks.json` from the [sample report](https://sige0002.github.io/tiltcal/verify.html). The center of the padded model input maps to (319.5, 239.5) in the original image. The two corresponding plane estimates differ by 0.0061 board squares. Moving by one model pixel shifts the primary estimate by up to 0.1581 squares in the four directions tested.

```sh
tiltcal points checks.json --view 4 --letterbox 224 224 --uv 111.5 111.5
```

**Should you keep fractional coordinates?** On two TUM cameras, rounding to a 224 × 224 grid moved the estimated point more than switching between the two `xyz` calibrations on 1,427/1,560 and 1,489/1,536 held-out corners. A plain homography also worked well on these planes. [Test your own output grid and compare all three methods](bench/indoor/QUANTIZE.md).

For Python, keep the image transform alongside the camera. This example matches OpenPI's PIL resize with padding. A padded pixel has no ray.

```python
import numpy as np
from tiltcal import reframe

view = reframe("lens/cam-01/result.json", letterbox=(224, 224))
uv = np.array([[111.5, 111.5], [20, 14]])
valid = view.contains(uv)
if valid.any():
    print(view.to_source(uv[valid]))
    print(view.rays(uv[valid]))  # camera directions with Z = 1
```

The [real-image test](bench/preprocessing/REAL.md) redetected the same 48 corners before and after resizing on 105 of 131 images. With an odd crop, the median transverse change at optical depth 500 mm fell from 1.34 and 1.23 mm using continuous symmetric padding to 0.27 and 0.31 mm using the actual pixel geometry. The exact manual calculation agreed. This measures preprocessing and corner detection.

## What beat COLMAP, and what lost?

[Explore every result, including losses](https://sige0002.github.io/tiltcal/compare.html) · [Method, data, papers and rerun commands](bench/indoor/README.md) · [CSV](bench/indoor/release/summary.csv)

The test below requires **all 63** sampled rays to land within 10 mm of the published calibration at optical Z = 500 mm. Missing and invalid fits count as misses. Counts include estimates flagged for review. Each method starts with the same 32 images. Each COLMAP column is one fixed 4.2.1 configuration with final bundle adjustment.

| Scene set | Adaptive | COLMAP | Important qualification |
| --- | ---: | ---: | --- |
| ETH3D test | **17/35** | 15/35 guided pinhole | TiltCal returned 26 usable grids, COLMAP 28. Only 5 TiltCal estimates were unflagged, all 5 within 10 mm |
| MonoVO even | **11/25** | 10/25 full-size FOV | All 11 successes were on the narrower lens. [More controls](bench/indoor/README.md) |
| DROID wrists, development | **6/12** | 3/12 pinhole | A prior from the same camera family also got 6/12 |
| TUM RGB-D, development | 1/6 | **3/6** OpenCV model | COLMAP led on the threshold |
| EuRoC, development | **6/6** | 4/6 fisheye | Two cameras across three flights |

On [TUM VI rooms 4–6](https://sige0002.github.io/tiltcal/compare.html#TUM-VI-later/fisheye/FISH4_BA), the **opt-in fisheye** solver had median angular error 0.089° versus 0.138° for the planned COLMAP fisheye control, winning 12/18 windows. At the extreme grid positions the rays approach 88° off axis. Both methods had **0/18** inside 10 mm on the whole grid. All 18 TiltCal results carried warnings. The same lenses recur across scenes. These scores cannot establish a general lead or robot positioning accuracy.

A [GPU prior experiment](bench/indoor/SEED.md) added a focal estimate from AnyCalib to the geometric solver. Of 102 clips with a ray reference, both methods returned 93 usable grids and met the threshold on the same 41 clips. CPU-only estimation remains the default.

## Before using a result

* A `candidate` cleared the internal checks. A `review` has warnings. An `insufficient` result has no lens. A stable candidate can still be wrong. Check a separate recording, the actual field of use and a known dimension.
* Intrinsics give rays. Depth, timing and the camera-to-robot transform need other measurements. A board mapping is local to one fixed view and plane.
* For [stereo](docs/stereo.md), use the same board face and stop the board for each pair or synchronize exposures. [Wrong baselines can pass](bench/target/ROLL.md) even when each checked corner is within one pixel.
* Results and HTML files can contain filenames, hashes and pixel coordinates. Board previews include images when requested. Inspect files before sharing.

[Python and CLI](docs/guide.md) · [Printable target](https://sige0002.github.io/tiltcal/checker.pdf) · [Target comparisons](bench/target/README.md) · [Earlier book and plane workflows](LEGACY.md) · [MIT license](LICENSE)
