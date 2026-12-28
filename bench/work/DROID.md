# DROID wrist and external camera protocol

The [DROID project](https://droid-dataset.github.io/) records real Franka Panda tasks from a wrist-mounted ZED Mini and two adjustable external ZED cameras. The fixed sample in [droid_sequences.json](droid_sequences.json) covers 13 successful episodes in 13 lab folders, including pouring, picking up objects and placing them in containers. There are 39 single-view videos and 1,248 sampled images. The scripts retrieve the public originals without credentials.

## Reproduce

Run from the directory containing these files, with NumPy and OpenCV installed. Keep the working directory outside version control. Downloading all 39 MP4s takes about 251 MB. Allow at least 1.5 GB of disk for the videos and sampled images.

```sh
python droid_prepare.py --root droid --split dev
python droid_prepare.py --root droid --split test
```

The default split is `all`. Add `--roles wrist` to fetch just the moving views. Each file under `droid/cache/<lab>/<role>.mp4` is a byte-for-byte copy of the original single-camera video. Each folder under `droid/inputs/<lab>-<role>/` contains 32 lossless PNGs named by zero-based source frame number. A CSV in the working directory records the selected indices and PNG hashes. PNG encodings may vary with the installed codec versions.

Use only the contents of each input directory for estimation. Freeze settings after development and save predictions, warnings and failures before running the next command.

```sh
python droid_references.py --root droid
```

This separate step fetches a pinned 126 MB calibration table and writes `droid/references.json`, keyed by the input directory name. It also accepts `--table /path/to/intrinsics.json` for a local copy. The preparation step does not download calibration values. All video, trajectory, stereo and reference downloads use SHA-256 checks.

## Sampling and units of evaluation

- We enumerated the first 100 success metadata paths per lab in lexicographic order under `gs://gresearch/robotics/droid_raw/1.0.1/`. Each lab contributed the first episode with all three single-camera MP4s and three matching camera serials in the annotation table. PennPAL used index 3. Every other lab used index 0. Eligibility was independent of the estimated focal lengths, feature matches and image content.
- AUTOLab is the development episode. The other 12 episodes provide 12 moving views and 24 stationary controls. IPRL, IRIS and TRI share the same three serials. This leaves **10 unique wrist serials** and 20 unique external serials in the test set. No development serial recurs in the test set. Keep the three repeated recordings visible when reporting results.
- Each view uses `np.rint(np.linspace(0, n - 1, 32)).astype(int)`, including both endpoints. Decoding proceeds in storage order with automatic orientation disabled. The script applies no crop, resize, lens correction or frame-quality filter. The four wrist streams for IPRL, IRIS, RAIL and REAL are 672 × 376. All other streams are 1280 × 720.
- Each recording is a separate monocular input. A fixed external camera watching a moving arm tests whether a method rejects misleading motion. Report the number accepted, warned or rejected by role and keep failures in the denominator. For a single focal-length estimate, the reference is `(fx + fy) / 2` in stored-image pixels. Use `100 * abs(estimate - reference) / reference` for percentage error.

## Which intrinsics correspond to these pixels?

The [raw dataset guide](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/docs/the-droid-dataset.md) identifies `<serial>.mp4` as the left-eye stream. The [published SVO exporter](https://github.com/droid-dataset/droid/blob/33ae6a67274f36d2e29525b86f23a56616ef43a7/droid/postprocessing/util/svo2mp4.py#L17-L115) uses `sl.VIEW.LEFT` by default, disables automatic flipping and writes at the SDK image dimensions. The [ZED SDK documentation](https://docs.stereolabs.com/docs/development/zed-sdk/modules/camera/camera-calibration/) distinguishes these rectified pixels from native distorted sensor imagery. DROID's raw release can include face blurring. The names `ext1` and `ext2` identify two physical devices, each contributing one view.

The project's April 2025 announcement links to the [official supplemental annotations](https://huggingface.co/KarlP/droid/tree/bcb840c3b496533e0adf548a54b51f2f00057837). Their [calibration example](https://huggingface.co/KarlP/droid/blob/bcb840c3b496533e0adf548a54b51f2f00057837/CalibrationExample.ipynb) matches episode UUID and camera serial, then reads `cameraMatrix` in the order `[fx, cx, fy, cy]`. We use the same lookup for every view. All 39 records match the decoded dimensions and have zero distortion coefficients. We keep the original scale and avoid the notebook's later conversion to low-resolution RLDS coordinates.

These are SVO-derived rectified-camera references. The release supplies no per-image measurement uncertainty, and [ZED self-calibration](https://docs.stereolabs.com/docs/development/zed-sdk/modules/camera/camera-calibration/) can adjust parameters. The benchmark evaluates agreement with the release values. It does not validate distortion estimates for unrectified optics.

## Checks on view identity, motion and timing

[The per-camera audit](droid_audit.csv) can be repeated with `h5py` installed. It reads source metadata, HDF5 trajectories and the available stereo counterparts. This uses about 441 MB beyond the original videos.

```sh
python droid_audit.py --root droid
```

We compared the first, middle and last frames of each single-view MP4 against both halves of the corresponding stereo MP4, also testing 180° rotation. The score is mean absolute color difference in 8-bit units. All three comparisons agreed on the closest view in each of the 33 available pairs.

- For 32 streams, the unrotated left half was closest, with mean differences between 0.46 and 3.04.
- For **GuptaLab wrist**, the right half rotated 180° was closest, with a mean difference of 1.40. The unrotated left half scored 75.50. This indicates a discrepancy between released encodings. We retained the original single-view file. A 180° rotation preserves focal length but changes the principal point. Exclude this view from claims about principal-point accuracy unless its orientation is independently resolved.
- IPRL and WEIRD had no stereo MP4 counterparts for any of their three views. Their view assignment relies on the release metadata and exporter.

Wrist-camera translation varied in all 13 trajectories. All 26 external-camera translation logs were constant. The audit reports the diagonal of the logged translation bounding box in meters. Constant logged extrinsics alone cannot rule out physical vibration.

The three streams in each episode share a frame count and show the same task. The [DROID paper, Appendix B](https://arxiv.org/abs/2403.12945) describes nominal 15 Hz recording. Our MP4s report 60 fps while their HDF5 logs average about 14–15 Hz and contain one more row than the corresponding videos. Within each HDF5 row, we computed the range of the three estimated capture timestamps. Per-episode medians run from 5 to 17 ms, with a maximum of 72 ms across all rows. Frame indices support coarse correspondence only. These measurements do not establish hardware synchronization or a precise mapping between video frames and log rows.

Data credit goes to Khazatsky et al., [DROID](https://droid-dataset.github.io/), released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The repository includes the selection manifest, scripts and derived audit statistics. Videos and camera tables stay local.
