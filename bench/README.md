# Camera benchmark

For moving cameras see the [32-frame bundle evaluation](bundle/README.md), including COLMAP controls, failures and [all interactive results](https://sige0002.github.io/tiltcal/bundle.html).

This page separates a book close-up test from transfer checks. Compute the first table using `python bench/summary.py` from a checkout. It uses the checked-in CSV files and Python's standard library.

## HomoTT Book

The [public archive](https://doi.org/10.5281/zenodo.14638904) contains 15 camera IDs with a Book folder and calibration data. DellWide and SamsungGlossyFront were development cases. Matching, model choices and thresholds were fixed before evaluating the other 13 IDs. Front and rear cameras sometimes belong to the same device. The photos show the same object across cameras.

Each method gets the same 12 evenly spaced views, including the first and last. The long edge is capped at 1120 pixels before processing. The checkerboard references do not enter the estimator. [Exact image selection, caveats and credits](DATA.md) and [upstream versions and options](BASELINES.md) accompany the measurements.

The primary metric is 100 × |estimated focal / reference focal − 1|. The reference used a centered principal point and square pixels. This experiment cannot validate unknown principal points or non-square pixels. All methods returned values for all 13 test IDs. We retained every value, including a TiltCal warning for SamsungGlossyBack and GeoCalib's iteration-limit case.

| Fit | Median % | Maximum % | Within 5% | Median grid RMS, px |
| --- | ---: | ---: | ---: | ---: |
| TiltCal | 0.717 | 2.519 | 13/13 | 5.623 |
| Initializer before joint refinement | 0.808 | 2.569 | 13/13 | — |
| TiltCal with distortion fixed at zero | 2.459 | 5.087 | 12/13 | — |
| 0.8 × long edge | 14.011 | 66.673 | 4/13 | — |
| PoseLib-hf Case I + RootSIFT, triplet median | 3.882 | 78.862 | 7/13 | 31.583 |
| GeoCalib simple radial, shared | 17.599 | 63.655 | 3/13 | 167.231 |
| GeoCalib simple radial, independent median | 15.864 | 71.417 | 4/13 | 85.801 |
| GeoCalib pinhole, shared | 16.966 | 63.737 | 0/13 | 130.577 |
| GeoCalib pinhole, independent median | 16.373 | 70.957 | 3/13 | 95.051 |

The initializer explains much of the result. Joint refinement improved focal agreement in 9 of 13 cases. Against the adapted geometric solver TiltCal had smaller focal deviations for 12 of 13 IDs. SonyTelescopic went the other way, about 1.80% for TiltCal and 0.85% for PoseLib-hf. A user with a single scene image can still use GeoCalib where this plane-based pipeline cannot run.

**Grid RMS** compares the estimated and published projection models on 21 × 17 rays spanning the central 80% of width and height in the reference pinhole image. Project each ray through both models with their respective distortion coefficients. Take the root mean squared Euclidean displacement in original pixels per camera, then the median across IDs. This is a model discrepancy. No new image was used for this metric. Pixel counts vary with resolution and the largest TiltCal grid RMS reached 30.20 px. A small focal percentage alone cannot certify edge accuracy.

The [Ding et al. solver](https://github.com/kocurvik/hf) was called through the authors' PoseLib fork. We used RootSIFT in place of SuperPoint + LightGlue and took a median across valid results from 220 candidate triples. This is our 12-view adaptation. The comparison measures complete pipelines and cannot isolate the contribution of a particular solver. The [GeoCalib](https://github.com/cvg/GeoCalib) models were used with the published checkpoints and no lens priors. Their ordinary single-image use case is very different. We make no speed comparison.

## Desk sweeps

[TUM RGB-D Freiburg 3](DATA.md) provides an adverse case with low overlap and weak changes in optical axis. We sampled 12 frames across each entire sequence. The same rectified camera has mean reference focal length 537.3 px. GeoCalib uses pinhole mode in this table.

| Sequence | TiltCal default | TiltCal pinhole | GeoCalib shared | PoseLib-hf median |
| --- | ---: | ---: | ---: | ---: |
| far | 571.16 px, flagged | 573.59 px | 483.58 px | 1456.62 px |
| near_withloop | insufficient overlap | insufficient overlap | 476.18 px | 1223.44 px |

The far result used only seven matched views. Its median transfer error was 0.33 px even though focal differed by 6.30%. The warning is worth acting on. Only two triples on near_withloop passed the geometric control's track filter.

## Five additional scenes

A [separate transfer check](TRANSFER.md) uses all 62 available camera/scene pairs across the other five non-calibration scenes. The same camera references recur. Of the 61 fits, 19 triggered a warning. Median absolute focal difference was 1.34% and the 90th percentile was 3.93%. Counting the refusal against the denominator, 59/62 were within 5%. The simple image-size prior reached 17/62. No learned or three-view baseline was evaluated on this extension.

## Reproduce

Install this checkout with `python -m pip install -e .`. The recorded environment used Python 3.12, NumPy 2.5.5, SciPy 1.18.1 and OpenCV 4.13 on Linux ARM64. Robust match selection can vary across OpenCV builds. Use the same environment for an exact rerun.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python bench/prepare.py --split all --output cache
python bench/evaluate.py cache --output cache/results.csv --reports cache/reports
diff -u bench/results.csv cache/results.csv
python bench/summary.py
```

[results.csv](results.csv) contains the development, test and desk estimates. [controls.csv](controls.csv) records all competing estimates. [projection.csv](projection.csv) stores individual grid results. To regenerate the latter with the downloaded checkerboard calibration, run `python bench/summary.py --references cache/HomoTT/calib_data.json`. See [BASELINES.md](BASELINES.md) for the raw rows and independent environments needed for both external methods.

To rebuild the interactive example, run `tiltcal demo --out demo` followed by `python bench/site.py cache/reports demo/result.json`. It embeds derived measurements for a book, a second camera with warnings, the weak desk sweep and synthetic images. No original camera images are distributed.

### Attribution

Book results are derived from [Viktor Kocur and Zuzana Haladová, HomoTT](https://doi.org/10.5281/zenodo.14638904), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived data include feature positions, fitted parameters and comparisons. The desk data are from [Sturm et al., TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset). The optional PlaneCalib video is qualitative only. The calibration code and tests do not require any of these downloads.
