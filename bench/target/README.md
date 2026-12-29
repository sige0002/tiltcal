# Fixed-camera calibration with a moving chessboard

[日本語](README.ja.md) · [Evaluation plan](PROTOCOL.md) · [TUM results](results.csv) · [OpenCV samples](extra.csv) · [Synthetic cases](synthetic.csv)

Use `tiltcal target` when the camera stays on a stand and you can move a rigid chessboard. One run returns a lens, scores it on reserved views, and runs a conventional OpenCV fit on the same development images. On the two TUM sets the conventional fit had lower median error at the default sample count. The report lets you see this tradeoff on your own capture before using the lens.

## Capture and check

1. Count **interior intersections**. A 10 × 7 square pattern has `--grid 9 6`. Check the count yourself. A repeated pattern can allow a smaller grid to be detected by mistake.
2. Keep focus, zoom, crop, resolution and image processing fixed. Pause at each pose, keeping the whole flat board in view. Vary distance and tilt in different directions throughout the recording. Include the edges of the image. Aim for 20–40 distinct views, including varied poses at the end.
3. Give the command a video with a known frame count or a folder of photos in filename order. It samples up to 40 by default, up to 80 with `--frames 80`. EXIF rotation is ignored. For Python arrays, use a sequence of gray or RGB `uint8` frames or pass `color_order="bgr"`. A frame iterator supplies its first `frames` images.

```sh
tiltcal target board.mp4 --grid 9 6 --out lens
tiltcal verify lens/result.json another-recording/ --grid 9 6 --out independent
```

The default error unit is one square side. A value of 0.03 means 3% of that length. If you measured 24.0 mm between adjacent intersections, add `--square-mm 24` to both commands. A threshold such as `--budget-mm 1` flags a single measured point exceeding 1 mm. Pitch and budget never enter lens fitting or model selection.

```python
from tiltcal import Camera, calibrate_board

run = calibrate_board("photos/", grid=(9, 6))
print(run["status"], run["warnings"])
if "K" in run:
    lens = Camera.read(run)
    print(run["holdout"]["error"])
    if run["opencv"].get("same_views"):
        print(run["opencv"]["error"])
```

`result.json` records the assignment of each sampled frame and each model's selection history. When a lens exists, `checks.json` and `report.html` show the reserved checks. Keep the output directory empty before running. The records include filenames or frame labels, grayscale digests and corner coordinates. Review them before sharing.

| Status | CLI exit | Reading the result |
|---|---:|---|
| `candidate` | 0 | A lens is available. Review the measured errors and verify separately in the working volume. |
| `review` | 2 | A lens is available with warnings. Check for missing views, a narrow range of poses, unstable focal estimates, ambiguity or a missed budget. |
| `insufficient` | 2 | No lens. See `warnings` and `selection[].reason` before retaking. |

Input or file errors use exit 1. A good score can reflect compensation between pose and focal length. The check covers locations on a plane under the tested conditions. Board warp, lens changes, motion during exposure and shared detection bias can invalidate the result. No robot extrinsic transform or 3D accuracy guarantee is provided.

## How views and points are separated

- **Assignment.** The last fifth of sampled frames, rounded up, is reserved before checking which detections succeeded. The rest need at least nine distinct complete board observations, so at least 12 total frames are required. The SB detector runs once per sampled frame. Exact gray repeats and placements whose four extreme corners lie within 0.4% of the image diagonal of an earlier placement are skipped. This uses symmetric nearest distances with a one-pixel floor. Missing checks stay missing.
- **Model selection.** Three contiguous validation blocks rotate within development. Each model trains on the other two blocks. Candidates estimate independent `fx, fy, cx, cy` and use zero distortion, `k1` only, `k1 k2 p1 p2` or all five Brown coefficients including `k3`. Each fit uses OpenCV with QR and removes views whose mean pixel residual exceeds twice the median of those means, with a 0.0001 px floor. Each model gets up to three rounds of rejection and refitting. Each fit needs at least six surviving views.
- **Scoring.** In a validation view the even parity of board coordinates determines the pose. Rays through the remaining corners intersect the board plane. Euclidean distances to known grid positions give a per-view RMS in square lengths. Rank by median view RMS plus 0.25 times the 90th percentile of view RMS. Choose the simplest candidate within 1% of the lowest score among models passing all fits. Refit on development only. The selection scores in `result.json` describe model choice.
- **Checks.** The final group first enters scoring with the lens frozen, using the same corner split. The summary reports median, 95th percentile and maximum over individual unused corners. Each model needs its own pose estimates. `opencv.same_views` indicates whether both methods could score the same reserved views. A single recording can have highly correlated frames even across this split. Verify on another recording after deciding which lens to use.

Each training fit requires at least three views tilted by 10° or more and at least 15° between a pair of unoriented board normals. The principal point must be inside the frame, each focal length between 0.15 and 8 times the longer image dimension, and rays must pass inversion checks on a 7 × 5 pixel grid. A final corner hull below 30% of image area, focal spread above 5% across folds, fewer than two usable final poses, or any missed final view raises a warning. Focal spread is the larger of the two axis ranges divided by their respective final focal lengths. These heuristics can reject valid captures, especially when only one section contains tilted views.

## Results on public boards

The [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats) raw RGB calibration archives contain 65 Freiburg 1 images and 66 Freiburg 2 images. The detector found the complete 8 × 6 grid in 65 and 64 images respectively. We used the [same protocol](PROTOCOL.md) across methods. Every default comparison covers eight final poses with 24 check corners each. Smaller errors are better. All values below are in **square side lengths**.

| Set | Fit | Retained / development | Median | p95 | Maximum |
|---|---|---:|---:|---:|---:|
| fr1 | OpenCV | 32 / 32 | 0.009559 | 0.030285 | 0.050001 |
| fr1 | Target, Brown 5 | 23 / 32 | 0.009858 | 0.029157 | 0.049828 |
| fr2 | OpenCV | 30 / 30 | 0.006203 | 0.018240 | 0.035332 |
| fr2 | Target, Brown 4 | 28 / 30 | 0.006368 | 0.018087 | 0.032185 |

Both medians favored the direct fit. Both p95 values slightly favored Target. On fr1, training RMS fell from 0.379 to 0.223 px after dropping nine views. This drop on a smaller set failed to predict the direction of the median change on unseen views.

[All paired runs](results.csv) include four methods. `opencv` uses one default [OpenCV calibration](https://github.com/opencv/opencv/blob/4.13.0/samples/python/calibrate.py). `filtered` applies the same five-coefficient model with Target's QR solver and median filter. `hu-control` implements the order comparison in [Hu's preprint](https://arxiv.org/abs/2609.10082) on the common detections. Every fifth development detection is reserved to compare filtered four- and five-coefficient fits using all corners for pose. The fifth coefficient is accepted only if both mean and worst per-view mean reprojection error are no larger, then the chosen model is filtered and refit on development. This control shares our detector and numerical settings. `target` follows the procedure above. The `_sq` suffix denotes square lengths, `_px` denotes pixels.

| Pooled p95 | Checks | OpenCV | Filtered | Hu control | Target |
|---|---:|---:|---:|---:|---:|
| fr1 | 1,560 | 0.030119 | 0.029948 | 0.029948 | 0.029948 |
| fr2 | 1,536 | 0.015215 | 0.015253 | 0.015392 | 0.015253 |

`pooled` rotates the outer split over five contiguous blocks of the complete archives. Each detected image is scored once. Training sets overlap. Target matched the filtered fixed-order fit in both pooled rows and lost to ordinary OpenCV on fr2 p95. Even in `perturbed`, which shifts one corner horizontally by 8 px in every sixth detected development image, the p95 change is mixed. It goes from 0.031460 to 0.029741 on fr1 and from 0.017665 to 0.017957 on fr2. These sets offer no evidence for consistent accuracy gains from model selection.

[OpenCV's left and right samples](https://github.com/opencv/opencv/blob/fe38fc608f6acb8b68953438a62305d8318f4fcd/samples/data/stereo_calib.xml) provide 13 images per camera. We fit each independently on ten views and checked three, yielding 81 check points per camera. Target slightly improved median and p95 and slightly worsened maximum error on both sides. [The extra runs](extra.csv) also exercise video decoding on MJPEG copies of the same stills. The copies add no independent camera data.

## When a low residual misleads

[The simulation](synthetic.py) projects 20 views of a flat grid at 640 × 480 with 0.12 px standard deviation per coordinate. Each row below aggregates eight noise seeds on two lenses, one undistorted and one with barrel and tangential distortion. The conventional fit uses the first 16 detections, including repeats. Target gets the same sequence and runs its usual checks. A simple guard applies the same tilt, normal span, focal and principal point bounds to the conventional fit once.

| Motion | OpenCV worst-axis focal error above 5% | Simple guard rejected | Target supplied no lens |
|---|---:|---:|---:|
| Static | 13 / 16 | 16 | 16 |
| Front-facing translation and range | 16 / 16 | 16 | 16 |
| Also rotate within the image plane | 16 / 16 | 16 | 16 |
| One constant tilted normal | 6 / 16 | 16 | 16 |
| Only first three views tilted | 0 / 16 | 0 | 16 |
| Varied tilts throughout | 0 / 16 | 0 | 0 |

Across the first four rows the median OpenCV training RMS was **0.166 px**, yet 51 of 64 estimates missed by over 5% in focal length. The simple guard caught all four setups too. With just three tilted views at the start, Target declined 16 useful calibrations because one training fold lacked tilt. All varied cases returned `review` for limited image coverage. [These trials](synthetic.csv) use known corner coordinates with synthetic noise and bypass image detection.

For live pose guidance see [Calibration Wizard](https://arxiv.org/abs/1811.03264). For projection uncertainty and cross-validation across captures see [mrcal](https://mrcal.secretsauce.net/how-to-calibrate.html) and [Hagemann et al.](https://arxiv.org/abs/2107.13484). Here the blocked checks are empirical measurements of observed points. They do not estimate an uncertainty distribution.

## Reproduce from the repository root

We ran Python 3.12.12 on Linux ARM64 with OpenCV 4.13.0.92. Numerical results and codecs can vary by build. Use a fresh environment. The scripts verify archive or image digests, use one OpenCV thread and save no source imagery in this repository.

```sh
python -m pip install . 'numpy==2.6.0' 'scipy==1.18.1'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
base=https://cvg.cit.tum.de/_media/data/datasets/rgbd-dataset/file_formats
for file in fr1_rgb_calibration.tgz fr2_rgb_calibration.tgz
do
    curl -fsSL --retry 3 "$base/$file" -o "$work/$file"
done
python bench/target/run.py "$work" > "$work/results.csv"
python bench/target/synthetic.py > "$work/synthetic.csv"

commit=fe38fc608f6acb8b68953438a62305d8318f4fcd
base=https://raw.githubusercontent.com/opencv/opencv/$commit/samples/data
for side in left right
do
    mkdir -p "$work/opencv/$side"
    for n in 01 02 03 04 05 06 07 08 09 11 12 13 14
    do
        curl -fsSL --retry 3 "$base/$side$n.jpg" -o "$work/opencv/$side/$side$n.jpg"
    done
done
python bench/target/extra.py "$work/opencv" > "$work/extra.csv"
```
