# Sensitivity to the initial focal length

**This is a post-hoc test.** We designed it after seeing the first DROID and TUM comparisons. The [primary protocol](../bundle/PROTOCOL.md) and [original controls](COLMAP_TRANSFER.md) remain separate. These recordings were already in use when we designed the check.

Does COLMAP's shared `SIMPLE_PINHOLE` fit change when given the same three initial focal lengths as [TiltCal's bundle solver](../../src/tiltcal/bundle.py)? The [driver](colmap_multistart.py) starts each clip at 0.45, 0.8 and 1.4 times the longer image dimension, in that order. It runs CPU COLMAP 4.2.1 in a new database for every start. Each invocation uses one thread, CPU SIFT, 496 image pairs, seed zero, a centered principal point and the same 32 PNGs with a 960 px long-edge limit. The model fixes distortion to zero.

The [full CSV](colmap_multistart_1t.csv) contains 75 runs for 25 streams. Within each run, the driver keeps the model with the most registered frames, then the most 3D points, then the smallest model ID. Across the three starts, it selects the most registered frames, then the most 3D points, then the earliest start. It reads no reference calibration. A failed reconstruction ranks below every returned estimate. If all three runs fail, the first failure stays selected.

Use `dataset` and `sequence` to identify a stream. `start_index` starts at zero. `initial_factor` gives the multiplier and `initial_f_px` the actual initialization in original-resolution pixels. Exactly one row per stream has `selected=1`. Its `total_s` covers only that run. The selection requires all three runs.

## Results

A hit requires absolute relative error strictly below 5% for the mean of the two focal lengths. Hits and returns use all streams in each set as their denominator. Median errors refer to returned estimates. Each individual start uses the same factor across the set. The selected rows use the registration rule above.

| Set | Start | Returned | Below 5% | Median error |
| --- | --- | ---: | ---: | ---: |
| extra | 0.45 | 13/13 | 7/13 | 3.96% |
| extra | 0.8 | 13/13 | 7/13 | 3.29% |
| extra | 1.4 | 13/13 | 9/13 | 3.15% |
| extra | selected | 13/13 | 5/13 | 13.34% |
| tumnew | 0.45 | 6/6 | 5/6 | 1.57% |
| tumnew | 0.8 | 6/6 | 6/6 | 0.85% |
| tumnew | 1.4 | 6/6 | 6/6 | 1.50% |
| tumnew | selected | 6/6 | 6/6 | 0.88% |
| euroc | 0.45 | 6/6 | 0/6 | 106.91% |
| euroc | 0.8 | 6/6 | 0/6 | 138.70% |
| euroc | 1.4 | 6/6 | 0/6 | 138.16% |
| euroc | selected | 6/6 | 0/6 | 104.43% |

The number of registered frames and reconstructed 3D points can favor an inaccurate focal estimate. On the additional AUTOLab wrist clip each start registered 12 views. The 0.45 start produced 272 points with a 46.06% focal error, while the 0.8 start produced 217 points with a 0.02% error. The selection rule picked 0.45.

The most extreme DROID case was IRIS at 1.4. Six of 32 views registered. Its estimated focal length was 10,896 px on a 672 px wide image. A separate verification reran this case unchanged and used COLMAP's `model_converter` to read the camera from the reconstruction. The official text export reproduced the same value. The original run remains in the table.

The three factors match TiltCal. The feature tracks, initialization procedure, distortion models and selection scores still differ. Any gap can reflect several parts of the pipelines. Focal accuracy alone does not validate deprojection or task performance.

## Reproduce

Use the same `cache` and environment as the [main comparison](COLMAP_TRANSFER.md#reproduce). Prepare the `extra`, `tumnew` and `euroc` inputs. Run these commands alongside `colmap_control.py`. The first command only reads the PNG folders. We ran up to eight independent clips concurrently. Lower `--jobs` for a smaller host.

```sh
mkdir -p "$cache/rerun"
python colmap_multistart.py "$cache" --jobs 8 --logs "$cache/rerun/logs/multistart" \
    > "$cache/rerun/colmap_multistart_1t.csv"
python droid_extra.py references --root "$cache/extra"
python colmap_multistart_score.py "$cache" "$cache/rerun/colmap_multistart_1t.csv"
```

The [scorer](colmap_multistart_score.py) verifies the three starts and the selected row using only the result columns. It then joins [DROID](DROID_EXTRA.md), [TUM](tum/EXTRA.md) and [EuRoC](euroc/README.md) references to produce the table. The driver's SHA-256 was `1065bc5f95966fbf83e660a4f9811e9804eb25e9988fafd65335cd0c8f628977`. The published file omits one blank line after `import cv2` for repository formatting. Its SHA-256 is `7174dae896eb7a2908680ad157a07a695ba0ad292e70008c54ec2c4981d5c1a2`.
