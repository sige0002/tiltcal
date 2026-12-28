# Second recordings from the same DROID wrist cameras

This sample checks how estimates change across two recordings of a shared camera. It adds 13 successful wrist recordings to the [original sample](DROID.md). Every repeat has a different episode UUID, the same camera serial and the same stored resolution as its partner. The 13 pairs cover 11 distinct wrist serials. IPRL, IRIS and TRI retain their shared serial. The manifest's `group` field describes the original split, including AUTOLab's development role. These recordings cannot measure performance on unseen camera models.

## Selection

For each lab we sorted the success metadata object paths in `gs://gresearch/robotics/droid_raw/1.0.1/<lab>/success/` lexicographically. Within the first 100 entries, starting immediately after the original, we used the first different successful episode with the same wrist serial, a corresponding single-camera MP4 and a matching resolution in the [DROID annotations](https://huggingface.co/KarlP/droid/tree/bcb840c3b496533e0adf548a54b51f2f00057837). No time-gap, task-content or estimator-based filtering was applied. The zero-based repeat indices are 2 for IPRL, 5 for PennPAL and 1 elsewhere. The [manifest](droid_repeat.json) pins the UUIDs, object paths and video hashes.

## Reproduce

Keep the repeat root separate from the first sample because the folder names match. Run alongside `droid_prepare.py`, `droid_sequences.json` and `droid_references.py`.

```sh
python droid_repeat.py prepare --root droid-repeat
```

The 13 original MP4s occupy about 48 MB under `cache/<lab>/wrist.mp4`. Each `inputs/<lab>-wrist/` directory contains 32 full-resolution PNGs sampled with the same endpoint-inclusive rule as the first run. `frames-repeat.csv` records the indices and hashes.

After saving predictions and failures, fetch the per-episode reference intrinsics separately.

```sh
python droid_repeat.py references --root droid-repeat
```

This writes `droid-repeat/references.json` using each new UUID and serial. To reuse a downloaded copy of the pinned camera table, pass `--table /path/to/intrinsics.json`. Treat the values as rectified-camera references and see the original protocol for orientation and measurement caveats.

Data credit goes to Khazatsky et al., [DROID](https://droid-dataset.github.io/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
