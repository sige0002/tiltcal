# Does a checkerboard corner keep its ray after OpenPI preprocessing?

On 131 real RGB frames from two [TUM RGB-D cameras](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats), the detector recovered the full board in **105 images at both resolutions** after the standard 224 × 224 resize. With the published lens parameters, the median difference between the two detections was **0.103 and 0.120 output pixels** for the two cameras using `reframe`. At an assumed optical depth of 500 mm, those differences correspond to median transverse shifts of 0.281 and 0.324 mm.

**An exact manual update of K matched `reframe` throughout.** On the full frames, a simple aspect-preserving resize formula with centered padding and the correct half-pixel shift also matched. An odd crop shows when integer truncation and asymmetric padding matter.

[Run the code](real.py) · [All metrics and counts](real.csv) · [Use the API](../../docs/preprocessing.md)

## What changes when the crop is odd?

The [OpenPI client PIL helper](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/packages/openpi-client/src/openpi_client/image_tools.py#L15-L58) resized every image with bilinear sampling. We ran it twice per frame, once on the entire 640 × 480 RGB image and once after a fixed crop. The crop uses `(left, top, width, height) = (11, 9, 619, 457)` in the original frame. A white image of each input size passed through the same helper to measure the content rectangle independently.

| Input | Content inside 224 × 224 | Rows above / below |
| --- | --- | --- |
| Full frame | 224 × 168 | 28 / 28 |
| Odd crop | 224 × 165 | 29 / 30 |

Each entry below is the **median transverse difference in mm at Z = 500 mm** over all paired corners for that camera and crop. Every method receives the same crop, detections, original K and five Brown distortion coefficients.

| Camera | Input | Direct K scaling | Ideal letterbox | Actual rectangle without half-pixel shift | Exact manual K | `reframe` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fr1 | Full | 13.792 | 0.281 | 1.252 | 0.281 | 0.281 |
| fr2 | Full | 13.978 | 0.324 | 1.158 | 0.324 | 0.324 |
| fr1 | Odd | 14.744 | 1.341 | 1.183 | 0.274 | 0.274 |
| fr2 | Odd | 15.043 | 1.234 | 1.105 | 0.308 | 0.308 |

- **Direct** scales each axis independently to fill the square. It ignores the black bars.
- **Ideal** uses a common continuous scale, symmetric fractional padding and a half-pixel shift.
- **Integer** uses the measured content size and top-left offset. It scales the principal point without a half-pixel shift.
- **Manual** also uses the measured rectangle and updates each axis using pixel centers. For horizontal scale `s`, crop origin `x` and left padding `p`, the equations are `fx' = s fx` and `cx' = (cx − x + 0.5) s + p − 0.5`. The vertical update uses its own scale.
- **`reframe`** receives the crop and target size. It computes the rectangle, maps the detected policy pixel back to the source image and applies the source lens. Its valid mask matched the white-image measurement. Its rays and the manually updated K agreed within 10⁻⁹ mm at 500 mm across all 10,224 paired corners.

## What the detector recovered

OpenCV detected an 8 × 6 inner-corner grid independently in each original and each 224 × 224 image. We converted RGB to gray and ran `findChessboardCornersSB` with `CALIB_CB_NORMALIZE_IMAGE`. No board pose, previous corners or lens parameters guided detection.

| Camera | Input | Frames | Missed only at 224 | Missed at both | Paired boards | Both axes reversed | Paired corners |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fr1 | Full | 65 | 19 | 0 | 46 | 1 | 2,208 |
| fr2 | Full | 66 | 5 | 2 | 59 | 5 | 2,832 |
| fr1 | Odd | 65 | 17 | 0 | 48 | 2 | 2,304 |
| fr2 | Odd | 66 | 4 | 2 | 60 | 4 | 2,880 |

A checkerboard has no unique corner labels. Cropping and resizing preserve direction, so the sign of the dot product of mean neighbor vectors identifies whether to reverse the rows or columns. We reject ambiguous directions if the absolute cosine is at most 0.5 or either vector vanishes. We also reject a whole pair if a source corner falls outside the crop or an output corner lies outside the content. There were zero ambiguous pairs, single-axis reversals, out-of-bounds pairs or misses confined to the original. Both-axis reversals are included after reordering. The pairing rule uses no method's error.

## How large were the residuals?

For each method, the pixel error is the Euclidean distance between a transformed original detection and a fresh 224 × 224 detection. Angular error compares the corresponding rays. For rays normalized to Z = 1, transverse difference is `500 × ‖ray_xy − source_ray_xy‖₂` in millimeters.

| Camera | Input | Median px | Median angle | Median mm | 95th percentile mm | Max mm |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fr1 | Full | 0.103 | 0.031° | 0.281 | 0.740 | 3.361 |
| fr2 | Full | 0.120 | 0.036° | 0.324 | 0.923 | 6.862 |
| fr1 | Odd | 0.104 | 0.030° | 0.274 | 0.668 | 2.541 |
| fr2 | Odd | 0.117 | 0.034° | 0.308 | 0.862 | 5.587 |

The table shows `reframe`. All 48 corners contribute for each paired board, including outliers. A coordinate offset can sometimes cancel localization error. For example, on full fr2 images the largest error was 5.759 mm without the half-pixel shift and 6.862 mm with it.

These measurements cover preprocessing and corner localization. Both detections have uncertainty. Missed boards have no score, and each crop can pair a different subset. Corners within a frame are correlated and both crops reuse the same photographs. The published lens is shared across comparisons on its own calibration images. We estimate no new intrinsics. The 500 mm plane is illustrative. We measured neither scene depth nor robot positioning accuracy.

## Reproduce

Use both original archives [fr1_rgb_calibration.tgz](https://cvg.cit.tum.de/_media/data/datasets/rgbd-dataset/file_formats/fr1_rgb_calibration.tgz) and [fr2_rgb_calibration.tgz](https://cvg.cit.tum.de/_media/data/datasets/rgbd-dataset/file_formats/fr2_rgb_calibration.tgz) in one directory. The script reads every PNG directly from each archive. It uses the `freiburg1_xyz` and `freiburg2_xyz` rows of [references.csv](../indoor/references.csv) for the published color-camera intrinsics. It checks the SHA-256 digests of both archives and the OpenPI helper.

From the TiltCal root, with an OpenPI checkout at `215abfb217dbac7d5f1273282331b9b1866c0479`, run

```sh
python -m pip install . "Pillow==13.0.0" "numpy==2.6.0"
PYTHONPATH=/path/to/openpi/packages/openpi-client/src \
  python bench/preprocessing/real.py /path/to/archives --verbose > comparison.csv
```

The recorded run used CPython 3.12.12, OpenCV 4.13.0, NumPy 2.6.0 and Pillow 13.0.0. OpenCV ran on one CPU thread. The optional `--verbose` flag reports every unpaired frame on standard error.
