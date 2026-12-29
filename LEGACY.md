# TiltCal

[**Explore 82 inputs**](https://sige0002.github.io/tiltcal/bundle.html) · [日本語](LEGACY.ja.md) · [Methods](BUNDLE.md) · [Benchmarks](bench/bundle/README.md) · [ROS and Python](WORK.md) · [Book demo](https://sige0002.github.io/tiltcal/)

**Recover camera intrinsics from a moving wrist video.** Give TiltCal a short clip or a folder of images. It estimates focal length, principal point and radial distortion, then shows how much the camera rays change when you remove frames or perturb the pixels. Runs locally on CPU without a checkerboard, trained weights, robot poses or camera metadata.

```bash
python -m pip install git+https://github.com/sige0002/tiltcal.git
tiltcal work wrist.mp4 --geometry bundle --check-gray --out lens
```

Open `lens/report.html`. Inspect the frames that supported the fit, compare the lens models and set a working depth. Every camera gets JSON. Only a result without warnings gets a provisional ROS `candidate.yaml`. Use Python 3.10 or newer and a fresh output directory. To try a simulated moving camera and a fixed control, replace `wrist.mp4` with `demo --frames 12`.

[![An unflagged wrist estimate with 26.56 mm maximum XY disagreement against an external reference](docs/bundle-preview.png)](https://sige0002.github.io/tiltcal/bundle.html)

## When it helps

| What you have | What to try |
| --- | --- |
| Moving camera, textured objects at different depths | `--geometry bundle` with translation and changes in pitch and yaw |
| Fixed camera, only the arm moves | Tilt a closed book or printed poster in front of the camera and use `--geometry plane` |
| Trusted intrinsics for this exact crop, resolution and focus | Keep them. Use `--compare camera.yaml` to investigate a mismatch |
| Two independent takes of one setup | Add `--repeat other.mp4` to compare the ray grids |
| Strong distortion and sparse viewpoint overlap | Try [COLMAP RADIAL and final global BA](bench/work/COLMAP_TRANSFER.md) as well |

The existing `tiltcal work` default stays `scene` for compatibility. Select `bundle` explicitly for the new multi-view solver. Multiple sources are calibrated independently. The report does not estimate extrinsics, synchronization or hand–eye calibration.

```bash
tiltcal work wrist.mp4 --geometry bundle --start 3 --duration 8 --out window
tiltcal work left.mp4 right.mp4 --geometry bundle --depth-mm 500 --budget-mm 10 --strict --out rig
tiltcal work cover.mp4 --geometry plane --repeat take2.mp4 --out book-check
tiltcal work wrist.mp4 --geometry bundle --compare camera.yaml --out compare
```

## How it compared

On 13 additional [DROID wrist recordings](bench/work/DROID_EXTRA.md), **12/13** estimates were within 5% of the reference focal length. Ten passed the default internal checks, two raised warnings and one clip had insufficient evidence. Median error over the 12 estimates was **0.60%**. COLMAP SIMPLE_PINHOLE returned all 13, with **8/13** below 5% and a **3.29%** median. TiltCal had the lower error on 7 of 12 common returns. A subsequent [initialization study](bench/work/COLMAP_MULTISTART.md) raised COLMAP's best fixed-ratio count to 9/13.

[![DROID, TUM and EuRoC comparison using the same 32 frames per stream](docs/bundle.svg)](bench/bundle/README.md)

The wrists share similar fields of view. Scaling a known wrist calibration by width achieved a better **0.16%** median and 10/13 below 5%. COLMAP led the focal comparison on TUM and EuRoC. See [all scores and losses](bench/bundle/README.md), including the earlier scene mode and the [post-hoc check](bench/bundle/posthoc.csv).

**A candidate still needs independent verification.** The opening example has a stable refit but a maximum XY difference of **26.56 mm** at an assumed depth of 500 mm. Clearing one grayscale bit shifts its focal estimate by 99%. The optional `--check-gray` catches this case and withholds the YAML. The grid excludes robot, extrinsic and depth errors. [Read the diagnostics](WORK.md) before using the output.

## Calibrate with a flat target

A closed book works if its cover is rigid and textured. Leave its dimensions unknown. The original plane command can also estimate separate horizontal and vertical focal lengths, export a crop and preview an undistorted image. [Try the crop experiment](https://sige0002.github.io/tiltcal/crop.html) or render a simulated poster locally.

```bash
tiltcal demo --out demo
```

Open `demo/report.html` and choose `demo/frames/view-02.png` with **Open photo**. This demo uses a simulated 685 px focal length. Images stay local.

## Capture a lens in about a dozen views

1. Choose a rigid book cover, a flat poster or a printed map. Avoid glossy reflections, repeated patterns and pages curling near a spine. Keep the same plane visible throughout.
2. Lock the camera mode, zoom, resolution and focus. Turn off digital stabilization. Use short exposures.
3. Start near front-on. Move to the left, right, above and below the surface. Aim for roughly 20–35° of tilt in both directions. Keep plenty of overlap, with features reaching the corners across the set.
4. Make a second recording. Compare the focal lengths, view coverage and straight edges near the frame boundary before using the calibration.

```bash
tiltcal book.mp4 --out lens
tiltcal ./photos --frames 16 --out second
```

Stills are read in lexicographic order. The default takes up to 12 evenly spaced samples including both endpoints. Store all frames at the same resolution and orientation. Sensor coordinates ignore display rotation and EXIF orientation. A short clip with deliberate motion generally gives better overlap than a long walk through a room.

## Read the result

| File | Purpose |
| --- | --- |
| `report.html` | Inspect feature coverage, distortion grid, measured vs predicted pixels, view-split sensitivity and a local rectification preview |
| `result.json` | Native-resolution `params = [fx, fy, cx, cy, k1, k2]`, reference frame, view names, matches, residuals and warnings |
| `camera.yaml` | ROS `plumb_bob` model with `D = [k1, k2, 0, 0, 0]` and identity rectification |
| `candidate.yaml` | Alternate YAML filename for a fit with warnings |

Use `--strict` in pipelines. It suppresses YAML and exits 2 on a warning. Invalid input or inadequate overlap exits 1. The report includes basenames and pixel coordinates. It contains no raw photographs.

### Crops, resizing and rectified inputs

```bash
tiltcal full-hd.mp4 --crop 320 180 1280 720 --resize 640 360 --out wrist
tiltcal rectified.mp4 --pinhole --out rectified
tiltcal ./cropped-images --frames 20 --free-center --out cropped
```

`--crop X Y W H` and `--resize W H` transform **only the exported YAML**, in that order. The crop must fit inside the input. Use `--free-center` if the **input itself** is asymmetrically cropped and `--free-aspect` for non-square pixels. Free parameters require more pose variation. Defaults assume a centered principal point and equal focal lengths. `--pinhole` fixes distortion to zero.

### ROS 1 and ROS 2

```bash
python -m pip install "tiltcal[bag] @ git+https://github.com/sige0002/tiltcal.git"
tiltcal ./my_bag --image-topic /wrist/image_raw --start 6 --duration 12 --out bag-fit
```

Use a directory or bag file supported by [rosbags](https://ternaris.gitlab.io/rosbags/topics/highlevel.html). Supported streams include mono8, 8UC1, RGB, BGR, RGBA, BGRA and JPEG/PNG compressed images. The optional interval is in seconds from the first header timestamp. No ROS installation is required.

### Python

```python
import numpy as np
from tiltcal import calibrate, camera_info

fit = calibrate("demo/frames", frames=12)
if fit["flags"]:
    raise RuntimeError(fit["flags"])
info = camera_info(fit, resize=(400, 300))
K = np.array(info["camera_matrix"]["data"]).reshape(3, 3)
D = np.array(info["distortion_coefficients"]["data"])
```

Already have feature tracks? Pass pairs of corresponding pixel arrays to [`tiltcal.fit`](METHOD.md). Use the YAML with [GyroAlign](https://github.com/sige0002/gyroalign) when the camera is rigidly paired with a gyro.

## How it compares

We kept two camera IDs for development and evaluated the remaining **13 IDs** in [HomoTT Book](https://doi.org/10.5281/zenodo.14638904). Every method saw the same 12 views per camera. The reference was a released checkerboard calibration with the same centered, equal-focal assumptions. One TiltCal warning is included.

| Method | Median absolute focal difference | Within 5% |
| --- | ---: | ---: |
| TiltCal | **0.717%** | **13/13** |
| TiltCal with no distortion | 2.459% | 12/13 |
| [Ding et al.](https://github.com/kocurvik/hf) with RootSIFT, median over valid triples | 3.882% | 7/13 |
| [GeoCalib](https://github.com/cvg/GeoCalib) shared simple radial | 17.599% | 3/13 |

These are **close-ups of one book**, a favorable case for multi-view plane geometry. Ding's three-view solver used different matching and aggregation from its paper. It won on SonyTelescopic. GeoCalib accepts a single ordinary image, where TiltCal cannot run. In two [TUM desk sweeps](bench/DATA.md) TiltCal produced a flagged 6.30% difference and one refusal. See the [complete comparison](bench/README.md) for projection errors, alternate configurations, transfer tests, CSVs and scripts.

### Beyond the book

With the same settings and the same camera IDs, we tried all 62 available recordings of floors, building façades, boats, papers and asphalt. **59/62** were within 5%. Of 61 estimates, 19 had warnings. The largest error without a warning was **7.85%**. One recording had insufficient overlap. This [additional test](bench/TRANSFER.md) changes the scene, with no new hardware. External methods were only compared on the book and desk sets.

## Limits and alternatives

TiltCal estimates a pinhole model with two radial terms. It cannot determine physical scale, focus changes, rolling-shutter timing or fisheye coefficients. A low transfer error or a stable refit can coexist with an incorrect calibration. Roll alone leaves focal length ambiguous. A known target and independent validation remain useful for precision work.

The unknown-plane approach has [published precedent](https://users.aalto.fi/~kannalj1/publications/wacv2016.pdf). See [PlaneCalib](https://github.com/plumonito/planecalib) for the original research implementation and [OpenCV](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html) for target-based calibration. We did not benchmark those two packages.

## Development

```bash
python -m pip install -e '.[test,bag]'
python -m pytest -q
ruff check .
ruff format --check .
```

[MIT license](LICENSE) for the code. External images, published calibrations and comparison software retain their own terms. [Data and credits](bench/DATA.md).
