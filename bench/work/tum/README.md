# Recover camera intrinsics from everyday RGB footage

These five handheld recordings test self-calibration on ordinary 3D scenes. Two clips include people moving near a desk. All inputs are original color PNGs from the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset). The experiment uses [32 fixed frames per sequence](PROTOCOL.md) and keeps reference information in separate files.

## Run locally

Use Python 3.10 or newer from this directory. The scripts use only the standard library. The complete download is 6.92 GB including depth images that remain inside the archives. Allow 8 GB free. A first run on the development recording needs about 0.36 GB.

```sh
CACHE="$HOME/.cache/tiltcal-tum"
python prepare_tum.py "$CACHE" --download --sequence freiburg1_desk
python prepare_tum.py "$CACHE" --download
python audit_tum.py "$CACHE" > "$CACHE/motion.csv"
```

Pass **only one** `$CACHE/inputs/<sequence>/` folder at a time to an estimator. The folder contains `000.png` through `031.png` in chronological order. The files are copied byte for byte. There is no decoding, re-encoding, resizing, cropping or extra lens correction during extraction. For scoring, read `$CACHE/refs/<sequence>.json`. It records the reference parameters, source URL, archive digest, frame indices, timestamps and per-image hashes.

For offline use, place the original TGZs in `$CACHE/archives/` with the exact names linked below and omit `--download`. The preparer validates the complete archive before extraction and checks any existing 32-frame export against it. The checksums were measured on files downloaded from TUM. Keep raw recordings and generated image folders outside the source repository.

## Recordings

| Split | TUM sequence and download | Scene |
| --- | --- | --- |
| Development | [freiburg1_desk](https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz) | Sweeps over four office desks |
| Test | [freiburg2_desk](https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_desk.tgz) | Loop around two desks and office equipment |
| Test | [freiburg2_desk_with_person](https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_desk_with_person.tgz) | A person handles objects while the camera moves |
| Test | [freiburg3_long_office_household](https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_long_office_household.tgz) | A loop through a furnished household and office scene |
| Test | [freiburg3_sitting_halfsphere](https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_sitting_halfsphere.tgz) | Two seated people gesture as the camera moves along an arc |

[Sturm et al., IROS 2012](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf) identify two distinct Microsoft Kinect units for Freiburg 1 and 2. The [TUM descriptions](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) identify the Freiburg 3 camera as an ASUS Xtion. The five sequence IDs therefore cover **two device models and three RGB calibration profiles**. The four test clips share two profiles. Treat clips from a shared camera as related observations. These are separate recordings. They do not evaluate simultaneous multi-camera synchronization, extrinsics or stationary-camera self-calibration from object motion alone.

## Which parameters apply to the supplied images?

The primary reference is [TUM's color-camera table](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats). Focal lengths and principal point coordinates are in pixels at 640 × 480. Distortion uses the OpenCV order `k1, k2, p1, p2, k3`. The profile links give the corresponding publisher calibration archives.

| RGB profile | fx | fy | cx | cy | Distortion coefficients for the released PNGs |
| --- | ---: | ---: | ---: | ---: | --- |
| [Freiburg 1](https://cvg.cit.tum.de/_media/data/datasets/rgbd-dataset/file_formats/fr1_rgb_calibration.tgz) | 517.3 | 516.5 | 318.6 | 255.3 | 0.2624, −0.9531, −0.0054, 0.0026, 1.1633 |
| [Freiburg 2](https://cvg.cit.tum.de/_media/data/datasets/rgbd-dataset/file_formats/fr2_rgb_calibration.tgz) | 520.9 | 521.0 | 325.1 | 249.7 | 0.2312, −0.7849, −0.0033, −0.0001, 0.9172 |
| [Freiburg 3](https://cvg.cit.tum.de/_media/data/datasets/rgbd-dataset/file_formats/fr3_rgb_calibration.tgz) | 535.4 | 539.2 | 320.1 | 247.6 | 0, 0, 0, 0, 0 |

The metadata's `full_precision` field provides a cross-check from TUM's `ost.txt`. For Freiburg 1 and 2 the relevant values come from the color camera matrix and distortion block. TUM undistorted Freiburg 3 before release. Its output geometry uses the projection matrix and zero residual distortion by convention. The original uncorrected Freiburg 3 calibration would put fx at 537.960322 px, while the released projection uses 535.433105 px. The published reference is a calibration estimate with finite precision.

For comparisons involving the principal point, [COLMAP's coordinates](https://colmap.github.io/faq.html#using-calibration-from-opencv-kalibr-or-other-tools) use pixel centers shifted by half a pixel relative to OpenCV. Subtract 0.5 from COLMAP's cx and cy before comparing with these values. This leaves the focal lengths unchanged. Keep the original fx and fy visible when comparing to a model that ties the two together.

The focal lengths cluster tightly in these recordings. For scale, the uncalibrated example on [TUM's file-format page](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats) uses fx = fy = 525 px. Applying that number without looking at a frame gives 0.78% relative error on Freiburg 2 and 2.29% on Freiburg 3 when the reference is (fx + fy) / 2. A small focal discrepancy here alone cannot establish generalization to different fields of view.

## What the motion audit checks

[The motion summary](motion.csv) reports frame spacing and motion independent of the estimator. For each selected timestamp, the audit uses the nearest optical-center pose in the publisher's `groundtruth.txt` within 20 ms. It computes displacement and the smaller 3D rotation angle only for adjacent sampled frames with two matches. Missing poses remain missing. These medians represent sampled changes in camera position and orientation. They do not measure the total trajectory length. Long sequences have wider intervals and potentially less image overlap under this fixed 32-frame budget.

## Related methods

[COLMAP](https://github.com/colmap/colmap) supports shared intrinsics during structure from motion. [DroidCalib](https://github.com/boschresearch/DroidCalib) performs video self-calibration through bundle adjustment in a learned SLAM system, as described in [Hagemann et al., ICCV 2023](https://ieeexplore.ieee.org/document/10377950/). [GeoCalib](https://github.com/cvg/GeoCalib#multi-image-calibration) supports shared intrinsics across multiple images and assumes a centered principal point. See the [ECCV 2024 paper](https://arxiv.org/abs/2409.06704). These links document overlapping capabilities. The input preparation and motion audit do not measure estimator performance.

## Attribution

Credit Jürgen Sturm, Nikolas Engelhard, Felix Endres, Wolfram Burgard and Daniel Cremers, [A Benchmark for the Evaluation of RGB-D SLAM Systems](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf), IROS 2012. See [TUM's dataset license](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license), which specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) unless indicated otherwise. This directory includes preparation code, calibration values and derived sampling statistics. The source images and trajectories remain with the publisher.
