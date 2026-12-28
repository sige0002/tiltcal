# TiltCal

[**Work videos**](https://sige0002.github.io/tiltcal/work.html) · [**Crop test**](https://sige0002.github.io/tiltcal/crop.html) · [Book fits](https://sige0002.github.io/tiltcal/) · [日本語](README.ja.md) · [Benchmarks](bench/README.md) · [Method](METHOD.md)

**Use a closed book as your calibration target.** Estimate focal length and radial distortion from overlapping photos, a video or a ROS bag. You only need a flat, richly textured surface and several different viewing angles. You can leave the ruler, checkerboard and GPU at home.

TiltCal runs locally on CPU. It exports an OpenCV camera model, ROS camera_info YAML and an interactive report. It can also fit the principal point and separate horizontal and vertical focal lengths.

[![Matched feature positions, estimated intrinsics and refit sensitivity on a real book recording](docs/preview.png)](https://sige0002.github.io/tiltcal/)

## Start in two commands

Use Python 3.10 or newer in a fresh environment. The package pins the [tested OpenCV release](bench/work/README.md#why-video-and-png-scores-differed) because feature matching can vary across builds. Each output directory should be new or empty.

```bash
python -m pip install git+https://github.com/sige0002/tiltcal.git
tiltcal demo --out demo
```

Open `demo/report.html`. The demo renders 12 views of a flat poster through a simulated lens with a **685 px** focal length, then fits the camera from the images. Select **Open photo** with `demo/frames/view-02.png` to compare the raw and rectified views. The browser keeps images local.

## Check a camera before using its intrinsics

A crop can move the principal point. An intrinsics estimate can also look stable and still miss your working area by centimeters. `tiltcal work` compares camera models, refits subsets, suggests another capture and shows how far the estimated rays move at a depth you choose. It can compare a second recording or a reference ROS YAML.

```bash
tiltcal work demo --frames 16 --out check
tiltcal work cover.mp4 --geometry plane --repeat take2.mp4 --out lens-check
tiltcal work wrist.mp4 left.mp4 right.mp4 --depth-mm 500 --budget-mm 10 --out rig
tiltcal work wrist.mp4 --compare camera.yaml --start 3 --duration 8 --out compare
```

Open `rig/report.html`. Each stream is independent. A candidate gets a provisional `candidate.yaml`. Warnings and refusals withhold YAML. Use `--strict` to return a nonzero exit code on any warning or refusal. Multi-camera extrinsics and synchronization are outside scope.

[![Freiburg 3 example with a small refit spread and a larger reference discrepancy](docs/work-preview.png)](https://sige0002.github.io/tiltcal/work.html)

| Situation | Measured outcome |
| --- | --- |
| Unknown crop, textured plane | On 15 [HomoTT Book camera IDs](https://sige0002.github.io/tiltcal/crop.html) with the left fifth removed, automatic selection freed the center in all 15. With matched features held fixed, median focal difference fell from 4.46% to 1.18%. A manual free center also gave 1.18%. |
| Original book views | Fixing the center kept all 15 within 5%. Automatic selection kept 13 within 5%. A known camera model can help. |
| Everyday wrist video | **Experimental.** On 12 evaluation DROID wrist recordings, the scene default returned 11 warnings and one refusal. Median focal difference was 8.25% among estimates. COLMAP SIMPLE_PINHOLE reached 6.48% across all 12. |
| Fixed external camera | The scene solver declined all 24 evaluation views of moving arms. Use a separate capture with a tilted planar target. |

The [57-input report](https://sige0002.github.io/tiltcal/work.html) opens on a case that passed internal 10 mm checks but differed from the reference by 11.54 mm at 500 mm. The displays measure sensitivity and disagreement. Verify independently before using a result. See the [work guide](WORK.md) and [full benchmark including failures and input-pipeline changes](bench/work/README.md).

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
