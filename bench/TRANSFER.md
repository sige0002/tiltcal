# Transfer across five additional planar scenes

We ran this check after the Book experiment. We froze TiltCal and applied its defaults to every other non-calibration scene in [HomoTT](https://doi.org/10.5281/zenodo.14638904). All 15 camera IDs also appear in the Book experiment. Seven available sequences reuse the two development IDs, `DellWide` and `SamsungGlossyFront`. The other 55 reuse the 13 Book test IDs. The scene changes while the camera IDs and checkerboard references overlap. These sequences therefore measure transfer across scenes with familiar cameras. They provide no independent test on new devices.

## Results

| Scene | All slots | Available | Failed | Warned | Clear | Median error | P90 error | Within 5% / available | Fixed median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Boats | 15 | 15 | 0 | 1 | 14 | 1.02% | 3.11% | 14/15 | 14.10% |
| Floor | 15 | 14 | 0 | 6 | 8 | 1.33% | 4.48% | 13/14 | 14.30% |
| Facade | 15 | 11 | 0 | 8 | 3 | 1.88% | 3.19% | 11/11 | 14.01% |
| Papers | 15 | 11 | 0 | 1 | 10 | 1.84% | 4.04% | 11/11 | 14.01% |
| Asphalt | 15 | 11 | 1 | 3 | 7 | 0.82% | 2.51% | 10/11 | 14.01% |
| All | 75 | 62 | 1 | 19 | 42 | 1.34% | 3.93% | 59/62 | 14.01% |

Each row weights every camera and scene combination equally. Cameras with more available scenes contribute more to the overall row. The 75 possible combinations comprise 62 captured sequences and 13 absent folders. We distinguish missing data from solver failures. The percentage error is `100 * abs(estimated_f - reference_f) / reference_f`. Median and 90th percentile errors include flagged estimates. The fixed baseline predicts `0.8 * max(width, height)` without looking at the image. The JSON also includes its error on exactly the combinations for which TiltCal returned an estimate. All counts use the same threshold of at most 5% for the corresponding success metric.

TiltCal returned 61 estimates and had a smaller focal error than the fixed baseline in 54 of those comparisons. The fixed baseline was within 5% on 17 of 62 available sequences. Among the 42 estimates without warnings, 41 were within 5%. The largest returned error was 18.76% on `SonyTelescopic` in Floor. The largest error without a warning was 7.85% on `Olympus` in Boats. The following sequences produced no estimate.

- `SonyTelescopic` in Asphalt

[Per-sequence results](transfer.csv) include every slot, selected indices, errors, flags and failure messages. [Summary metrics](transfer.json) also separate the groups defined by the original Book split. `clear` means no built-in warning fired. Check the geometric assumptions and inspect the data before trusting any estimate.

## Reproduce

Install this version of TiltCal and download the original 4.96 GB `HomoTT.zip` from [Zenodo record 14638904](https://zenodo.org/records/14638904). Leave it compressed. Run the following command from the directory containing [transfer.py](transfer.py).

```sh
python transfer.py /path/to/HomoTT.zip --jobs 2 --output transfer-results
```

The evaluator runs offline. It sorts the filenames in each `sym_scenes/<camera>/<scene>` folder and selects `np.rint(np.linspace(0, n - 1, min(12, n))).astype(int)`. Every available sequence has at least 12 frames. There is no manual filtering, cropping, resizing or undistortion before calling `tiltcal.calibrate(folder, frames=12)`. The script decodes color JPEGs with OpenCV, rotates portrait images 90° clockwise following the [authors' loader](https://github.com/kocurvik/hf/blob/7050477177f2d500725252caeed38e2440efad77/utils/images.py), and writes full-resolution lossless PNGs to a temporary directory. It checks dimensions against the published metadata. `source_sha256` hashes the concatenated binary SHA-256 digests of the selected original JPEGs, in order. The ZIP reader checks the CRC of each accessed member.

For the recorded run, we fetched the corresponding ZIP byte ranges and read the same members via the central directory. We used Python 3.12.12, OpenCV 4.13.0, NumPy 2.5.5 and SciPy 1.18.1 with two worker processes and two OpenCV threads per process. Small differences between library versions and platforms are possible. The JPEG decoder reported `Invalid SOS parameters for sequential JPEG` on 72 source images from `SamsungFront` and `SamsungBack`. All 72 decoded at the expected size. We retained them and counted model warnings separately.

The reference is `focal` from the original `sym_scenes/calib_data.json`. Its [checkerboard calibration](https://github.com/kocurvik/hf/blob/7050477177f2d500725252caeed38e2440efad77/dataset_utils/calibrate.py) fixes the principal point at the image center and assumes square pixels. TiltCal uses the same two assumptions by default. The [CVPR 2025 paper by Ding et al.](https://arxiv.org/abs/2501.07499) evaluates sampled triplets. These 12-view sequences use a different protocol and cannot establish superiority over that method.

HomoTT is by Viktor Kocur and Zuzana Haladová, 2025, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The result files contain derived measurements. Images stay local.
