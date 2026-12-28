# Six additional TUM RGB-D recordings

The [selection manifest](extra_manifest.csv) was fixed before fetching any of these six archives using [TUM’s sequence descriptions](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download). Each of the three RGB profiles contributes an axial motion sequence and a second sequence with a different trajectory. All six are test recordings. Retain every clip, including failures and abstentions.

| Original archive | Intended camera motion | Scene |
| --- | --- | --- |
| [freiburg1_room](https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_room.tgz) | Handheld loop | Office with several desks |
| [freiburg1_xyz](https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz) | Axial translations | Office desk |
| [freiburg2_xyz](https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_xyz.tgz) | Slow axial translations | Industrial hall |
| [freiburg2_pioneer_360](https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_pioneer_360.tgz) | Mobile robot turning (see caveat below) | Industrial hall |
| [freiburg3_sitting_rpy](https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_sitting_rpy.tgz) | Roll, pitch and yaw | Two seated people gesturing at a desk |
| [freiburg3_walking_xyz](https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_walking_xyz.tgz) | Axial translations | People walking in an office |

The [motion audit](extra_motion.csv) pairs each timestamp with the nearest motion-capture pose within 20 ms. Medians use only adjacent pairs with both poses available. Of the 192 selected frames, 190 have matching poses. The two missing matches occur in different Freiburg 3 recordings. The audit covers 184 of 186 adjacent pairs. All 192 images remain in the estimator inputs. Median frame spacing ranges from 0.87 s to 3.94 s. This tests sparse image sets and can penalize methods designed for dense video.

**The manifest records intended motion.** Measured poses show both translation and rotation. Two examples illustrate why camera motion must be checked before interpreting a result.

* TUM describes `freiburg1_xyz` as a translation exercise. Across the selected adjacent pairs, the median rotation is 7.68°.
* The [TUM entry for `freiburg2_pioneer_360`](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download#freiburg2_pioneer_360) describes a turn in place and also lists a 16.118 m trajectory. The selected pairs show 0.6371 m median displacement. Treat this clip as a moving robot with substantial translation. The original manifest retains the catalog label for traceability.

## Reproduce

Run from this directory with Python 3.10 or newer. The six archives total 5.11 GB. Allow 6 GB of free space for the additional set. The scripts use only the standard library.

```sh
CACHE="$HOME/.cache/tiltcal-tum-extra"
python prepare_tum.py "$CACHE" --extra --download
python audit_tum.py "$CACHE" --extra > "$CACHE/extra_motion.csv"
diff -u extra_motion.csv "$CACHE/extra_motion.csv"
```

For a single clip, replace `--extra` with `--sequence freiburg2_pioneer_360` in the first two Python commands and skip the full-set diff. Omitting both options selects the original five recordings. For offline runs put each linked file under `$CACHE/archives/` and omit `--download`. The script checks each file against the SHA-256 values in [EXTRA_DIGESTS](prepare_tum.py).

Apply the [original sampling rule](PROTOCOL.md) separately to each recording. The extractor takes 32 chronologically ordered PNGs by index from `rgb.txt`, including both endpoints. The zero-based index is `(i * (N - 1) + 15) // 31` for `i = 0…31`. Copy each 640 × 480 RGB image byte for byte. Give an estimator only the contents of one `$CACHE/inputs/<sequence>/` directory at a time. Keep the archive, reference parameters, timestamps and motion audit outside its inputs.

## Scope and attribution

The six recordings reuse the three camera profiles in the [original set](README.md). Freiburg 1 and 2 each used a different Microsoft Kinect unit, as detailed in section IV of [Sturm et al., IROS 2012](https://cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf). TUM identifies the Freiburg 3 sensor as an ASUS Xtion. This tests transfer to new recordings on familiar devices. Scenes can also recur between recordings. The set cannot establish transfer to unseen hardware.

Each `$CACHE/refs/<sequence>.json` holds the [TUM color-camera reference](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats), full-precision calibration details, source URL, archive digest, and each frame’s source index, timestamp and SHA-256. Freiburg 1 and 2 retain lens distortion. TUM already undistorted Freiburg 3 and the release uses the projection matrix with zero distortion. These references are empirical calibration estimates.

Credit Jürgen Sturm, Nikolas Engelhard, Felix Endres, Wolfram Burgard and Daniel Cremers, *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012. [TUM’s license](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license) specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) unless indicated otherwise. The motion summary and selection metadata derive from the TUM RGB-D benchmark. Original images and trajectories remain with the publisher.
