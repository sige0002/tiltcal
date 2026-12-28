# Additional DROID wrist recordings

[The manifest](droid_extra.json) contains 13 previously unused episodes, one from each lab in the [original sample](DROID.md). All 13 episode IDs and MP4 hashes differ from the [original and repeat recordings](DROID_REPEAT.md).

There are **12 distinct wrist serials**. Only IPRL contributes a serial absent from the earlier samples, `12391924`. IRIS and TRI share `19824535`. The cohort tests new recordings, with limited evidence about transfer to previously unseen camera hardware. Retain both recordings of the shared camera in the per-episode denominator.

## Reproduce the input data

From the directory containing these scripts, use a separate root to keep the original and repeat inputs intact. No account or SDK is required.

```sh
python droid_extra.py prepare --root droid-extra
```

This downloads about 59 MB of MP4s and saves 416 PNGs. For each lab, the unchanged video is `cache/<lab>/wrist.mp4`. Its 32 sampled images appear in `inputs/<lab>-wrist/`. The script calls the [original decoder](droid_prepare.py), selecting zero-based frame indices by `np.rint(np.linspace(0, n - 1, 32)).astype(int)`. The CSV `frames-extra.csv` records those indices and PNG hashes. The script applies no rotation, crop, resizing or lens correction. IRIS and RAIL are 672 × 376. The other 11 recordings are 1280 × 720.

Fit using only images. Save predictions, warnings and failures before joining the SVO-derived intrinsics by the new episode UUID and wrist serial.

```sh
python droid_extra.py references --root droid-extra
```

This creates `droid-extra/references.json` using the same [pinned DROID table](droid_references.py) and rectified-camera conventions as the original benchmark. Reference values do not appear in the selection manifest or sampled images directory.

## Selection audit

For each lab, sort the metadata object paths under `gs://gresearch/robotics/droid_raw/1.0.1/<lab>/success/` lexicographically. Inspect the first 100 entries in reverse order. Exclude the earlier two episodes. Require a success flag, the matching single-view wrist MP4 and a usable wrist camera record. The structural checks require positive image dimensions and focal lengths, an in-frame principal point and zero reported distortion for the rectified stream. Discard the numeric intrinsics before ranking candidates.

Take the last eligible entry whose wrist serial differs from the lab's previous serial. If none exists, use the last eligible entry with the original serial. No frame content, predicted parameters, estimated errors, task labels or elapsed-time thresholds participate in selection.

| Decision | Count |
| --- | ---: |
| Metadata entries considered | 1,300 |
| Prior recordings excluded | 26 |
| No usable camera record | 79 |
| Missing video | 0 |
| Success flag false | 1 |
| Eligible with a different wrist serial | 94 |
| Eligible with the same wrist serial | 1,100 |

All 94 eligible entries with a different wrist serial came from IPRL. Twelve labs used index 99 (zero-based). The initial availability check found a camera record for WEIRD at index 99, but that record contained zero dimensions and zero focal length. Applying the structural checks to all labs moved WEIRD to index 98. No clip was removed because of an estimator's performance.

The [per-lab audit](droid_extra_audit.csv) includes a digest of all 100 decisions per lab. The following optional command checks the live catalog against this snapshot. It makes about 1,200 small metadata requests, writes a per-entry ledger to `droid-extra/droid_extra_details.csv` and reports changed selections. The audit and reference commands accept `--table /path/to/intrinsics.json` for a local copy.

```sh
python droid_extra_audit.py --root droid-extra
```

## Orientation check after selection

The [stereo comparison](droid_extra_stereo.csv) uses the same first, middle and last frame checks as [the original audit](droid_audit.py). In 11 recordings, including GuptaLab, the left half of the stereo export was closest. For **RAD**, the right half after a 180° rotation was closest on all three frames. Its mean absolute color difference was 1.34, compared with 83.64 for the unrotated left half. WEIRD had no stereo MP4 counterpart.

Keep all 13 recordings for focal length. A 180° rotation preserves focal length but changes the principal point. Treat RAD's orientation as unresolved for principal-point and ray comparisons. This discrepancy belongs to the episode, so the earlier sample's orientation labels cannot be transferred by camera serial. The check did not change the selection or any input pixels.

Install `h5py` for the shared audit module. This optional comparison downloads about 98 MB of stereo videos.

```sh
python droid_extra.py stereo --root droid-extra
```

Data credit goes to Khazatsky et al., [DROID](https://droid-dataset.github.io/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The videos and calibration table remain local.
