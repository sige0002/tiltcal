# Reproducing the image sets

Run these commands from the directory containing `prepare.py` with Python, NumPy and OpenCV installed. Keep the cache outside version control. The default download is approximately 8.6 MB.

```sh
python prepare.py --split dev  --output cache
python prepare.py --split test --output cache
python prepare.py --split tum  --output cache
python prepare.py --split video --output cache
```

Use `--split all` to run all four. Allow about 12 GB for the full cache and temporary files on systems with sparse files. Downloads are checked against SHA-256 hashes before extraction. The HomoTT loader uses HTTP byte ranges. If a proxy disables them, download the original [HomoTT.zip](https://zenodo.org/records/14638904) and add `--homott-zip /path/to/HomoTT.zip`. The byte ranges in [ranges.json](ranges.json) are zero-based and exclude the stop offset.

## Common input rule

For each sequence, sort source filenames lexicographically. For TUM, this also orders images by timestamp. From all `N` frames, take the zero-based indices from `np.rint(np.linspace(0, N - 1, 12)).astype(int)`. This includes both endpoints. Every model gets the same 12 images, including blurry views and views of empty desk. No reference intrinsics are applied to the pixels. Each sample directory has a sibling CSV with the source filenames, indices and hashes of the prepared PNGs. Hashes of re-encoded PNGs may vary with library versions. The source archive hashes remain fixed.

## HomoTT Book

[Viktor Kocur and Zuzana Haladová, HomoTT, 2025](https://doi.org/10.5281/zenodo.14638904), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We use all 324 images under `sym_scenes/<camera>/Book` as the source pool. The two development camera IDs are `DellWide` and `SamsungGlossyFront`. The other 13 IDs form a separate test set. These 15 IDs occur in the released calibration JSON and each has a Book folder. The [paper](https://arxiv.org/abs/2501.07499) reports 14 cameras in its experiments. Count IDs here, since some are front and rear cameras on the same device. These are repeated observations of one target. A score on these data alone gives limited evidence for transfer to different objects and scenes.

- `cache/HomoTT/<camera>/*.png` has all frames. `cache/HomoTT12/<camera>/*.png` has the sample.
- Following the authors' [image loader](https://github.com/kocurvik/hf/blob/7050477177f2d500725252caeed38e2440efad77/utils/images.py), decode in OpenCV color mode, rotate portrait views 90 degrees clockwise and save full-resolution PNGs. Check dimensions against the published calibration.
- On some OpenCV builds the original 19 `SamsungFront` JPEGs emit `Invalid SOS parameters for sequential JPEG`. All 19 decoded at the expected size in our runs. The script preserves the original bytes in the cache and stops on any decode or size failure.
- `cache/HomoTT/calib_data.json` comes directly from the archive. The [reference calibration](https://github.com/kocurvik/hf/blob/7050477177f2d500725252caeed38e2440efad77/dataset_utils/calibrate.py) used an 8 × 5 chessboard corner grid with 30 mm spacing. OpenCV fixed the principal point at the image center and constrained the focal lengths to be equal. Treat `focal` as a checkerboard estimate in pixels. The reference cannot validate a method's ability to estimate unknown principal points.

In [Ding et al., CVPR 2025](https://arxiv.org/abs/2501.07499), Case I recovers a shared focal length from three views. Their protocol sampled triplets across six scenes and used SuperPoint with LightGlue. A 12-view Book result or a SIFT-based implementation should be labeled separately from that protocol. The [authors' implementation](https://github.com/kocurvik/hf) requires a PoseLib fork.

## TUM RGB-D Freiburg 3

[Sturm et al., TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download). The two sequences below use the same camera. Its [published RGB calibration](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats) is `fx = 535.4, fy = 539.2, cx = 320.1, cy = 247.6` pixels at 640 × 480, with zero distortion coefficients. The Freiburg 3 images have already been corrected. If a metric requires one focal length, the arithmetic mean is 537.3 px.

| Sequence suffix after `freiburg3_nostructure_texture_` | Frame count | Folder under cache | 12-view folder |
| --- | ---: | --- | --- |
| far | 465 | far | far12 |
| near_withloop | 1682 | near_withloop | near_withloop12 |

The two desk sweeps include periods of low overlap and low texture. Report rejection or failure on either sequence. For a study using shorter contiguous windows, specify window boundaries, stride, frame selection and number of rejected windows separately.

## PlaneCalib video

[Herrera C., Kannala and Heikkilä, WACV 2016](https://users.aalto.fi/~kannalj1/publications/wacv2016.pdf) already showed how to calibrate from an unknown planar texture. Their [implementation](https://github.com/plumonito/planecalib/tree/a55ea2fdc5ff05560e14ab66e9c7b8abb1ea3960) includes `datasets/Video1.mp4`. The script downloads this 1280 × 720 video to `cache/Video1.mp4` for qualitative testing only. We could not verify that the paper's calibration table applies to this file, so we do not score it against rescaled parameters. To sample it, decode sequentially and apply the same rule to the 426 frames.
