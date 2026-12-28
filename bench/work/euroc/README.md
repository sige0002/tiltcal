# EuRoC MAV grayscale transfer set

These six monocular inputs test whether an RGB workflow also works on **a different camera model with monochrome sensors**. We fixed the [selection](manifest.csv) before downloading the recordings. Taking the first `easy` sequence from each EuRoC flight environment covers one machine hall and both Vicon rooms without selecting frames by appearance or outcome.

| Recording | Selected inputs | ETH archive |
| --- | --- | --- |
| `MH_01_easy` | `MH_01_easy-cam0`, `MH_01_easy-cam1` | [Machine Hall](https://www.research-collection.ethz.ch/bitstreams/7b2419c1-62b5-4714-b7f8-485e5fe3e5fe/download) |
| `V1_01_easy` | `V1_01_easy-cam0`, `V1_01_easy-cam1` | [Vicon Room 1](https://www.research-collection.ethz.ch/bitstreams/02ecda9a-298f-498b-970c-b7c44334d880/download) |
| `V2_01_easy` | `V2_01_easy-cam0`, `V2_01_easy-cam1` | [Vicon Room 2](https://www.research-collection.ethz.ch/bitstreams/ea12bc01-3677-4b4c-853d-87c7870b8c44/download) |

All three flights use the same type of stereo rig. The [ETH sensor description](https://www.research-collection.ethz.ch/server/api/core/bitstreams/d861e63b-cfa9-4411-85a5-5ad6b3526e44/content) identifies the sensors as Aptina MT9V034 global-shutter cameras at 20 Hz. The six inputs share **two camera calibration profiles on three flights**. The 32 sampled timestamps coincide across both cameras on each flight, so paired inputs share motion and scenes. [ETH reports](https://projects.asl.ethz.ch/datasets/euroc-mav/) independent automatic exposure for each camera. This small, easy-only set cannot characterize aggressive motion, independent rigs, or stereo calibration accuracy.

## Data terms

The [ETH Research Collection record](https://doi.org/10.3929/ethz-b-000690084) labels the dataset [In Copyright – Non-Commercial Use Permitted](https://rightsstatements.org/page/InC-NC/1.0/). Review the [ETH terms](https://www.research-collection.ethz.ch/info/terms-of-use) and the rights statement before downloading. For uses outside those permissions, obtain appropriate rights. The repository license applies to the preparation code. ETH hosts all images, original calibration files and recordings.

Please cite Michael Burri et al., [The EuRoC micro aerial vehicle datasets](https://doi.org/10.1177/0278364915620033), *International Journal of Robotics Research*, 2016, and the [dataset](https://doi.org/10.3929/ethz-b-000690084).

## Reproduce

Use Python 3.10 or newer with NumPy and PyYAML, both included in TiltCal’s dependencies. From this directory run the following commands for a permitted non-commercial evaluation. Allow 4 GB of free disk space.

```sh
CACHE="$HOME/.cache/tiltcal-euroc"
python prepare_euroc.py "$CACHE" --download
python audit_euroc.py "$CACHE" > "$CACHE/sampling.csv"
diff -u sampling.csv "$CACHE/sampling.csv"
```

For a single recording append `--sequence MH_01_easy` to the first Python command. The audit covers the full six-input set.

The downloader requests only the compressed byte ranges for the three ASL sequence ZIPs, about 3.60 GB total. [sources.json](sources.json) pins each parent URL and length, the nested member path, its raw DEFLATE offset and size, and the resulting sequence ZIP’s CRC-32 and SHA-256. Each offset comes from the member’s ZIP local header offset plus 30 bytes and the lengths of the file name and extra field. The downloader checks the server’s range reply and verifies the decompressed member before opening the sequence ZIP.

For offline use, or if the server no longer supports those ranges, obtain the parent ZIPs listed above. Copy each nested `<sequence>.zip` file unchanged to `$CACHE/archives/` and omit `--download`. This alternative transfers the full parent archives. A checksum mismatch stops preparation.

## Inputs and references

Use one `$CACHE/inputs/<recording>-<camera>/` directory per run. It contains only `000.png` through `031.png`. For each camera separately, read all N timestamped rows in `mav0/<camera>/data.csv` in increasing order, require a one-to-one match with the PNGs and select zero-based indices with `np.rint(np.linspace(0, N - 1, 32)).astype(int)`. This includes both endpoints and spaces images by frame index. The preparer checks the 752 × 480, 8-bit grayscale PNG headers and copies the original bytes. It performs no decoding, rectification, color conversion, resizing or quality filtering.

Keep the other camera, timestamps, calibration, depth, IMU and trajectory information outside the estimator inputs. Retain failures and abstentions for each clip. [sampling.csv](sampling.csv) reports the temporal spacing and the SHA-256 of the 32 PNG byte streams concatenated in ascending order. Median intervals are 5.95 s for Machine Hall, 4.70 s for Vicon Room 1 and 3.70 s for Vicon Room 2. This is a sparse-image test. Such intervals can reduce overlap and penalize methods designed for dense video.

Score against `$CACHE/refs/<recording>-<camera>.json`. The preparer reads each recording’s own `mav0/<camera>/sensor.yaml`. It stores pinhole intrinsics in pixels as `fx, fy, cx, cy` and the four radial-tangential coefficients as `k1, k2, p1, p2`. The JSON also records the exact source index, nanosecond timestamp and SHA-256 of each selected PNG. Refer to [ETH’s ASL dataset loader](https://github.com/ethz-asl/dataset_tools) and [Kalibr camera models](https://github.com/ethz-asl/kalibr/wiki/supported-models) for format and model conventions. The publisher’s calibration is a reference estimate with finite accuracy.
