# Replaying the single-thread COLMAP comparison

We reused the [original COLMAP driver](colmap_control.py) from [the preceding benchmark](COLMAP.md). The [original AUTOLab wrist replay](colmap_smoke_1t.csv) reproduced both camera models in [colmap_1t.csv](colmap_1t.csv). All 29 non-timing fields matched for each model, including the fitted parameters, image registration counts and number of 3D points. This checks continuity on one development clip. Other hosts and software builds can vary.

| Recording set | Clips | SIMPLE_RADIAL and SIMPLE_PINHOLE | RADIAL with final adjustment |
| --- | ---: | ---: | ---: |
| Original AUTOLab wrist | 1 | [2 rows](colmap_smoke_1t.csv) | — |
| [Second DROID recordings](DROID_REPEAT.md) | 13 | [26 rows](colmap_repeat_1t.csv) | — |
| [Additional DROID recordings](DROID_EXTRA.md) | 13 | [26 rows](colmap_extra_1t.csv) | [13 rows](colmap_extra_radial_ba_1t.csv) |
| [Additional TUM recordings](tum/EXTRA.md) | 6 | [12 rows](colmap_tumnew_1t.csv) | [6 rows](colmap_tumnew_radial_ba_1t.csv) |
| [EuRoC MAV](euroc/README.md) | 6 | [12 rows](colmap_euroc_1t.csv) | [6 rows](colmap_euroc_radial_ba_1t.csv) |

Keep the five sets separate. The same DROID sequence names occur in several sets. Join records using the set and the sequence name together. The second DROID recordings reuse the original 11 wrist cameras. Only one of the 12 wrist serials in the additional DROID sample is new. The six TUM clips cover three camera profiles. EuRoC contains three flights. We calibrated each camera independently on each flight. No stereo correspondences, IMU measurements or factory calibrations enter the estimates. Retain every row when computing coverage and report any errors on returned estimates alongside that coverage.

## Fixed settings for the two original camera models

Each run received 32 uniformly sampled PNGs from one clip. It started with an empty database, a focal length of 1.2 times the long edge and zero distortion. The driver received no reference intrinsics, poses, timestamps or depth. The driver limits the long edge to 960 pixels, uses CPU SIFT, tries all 496 image pairs and runs incremental mapping. It reports the reconstruction with the most registered views, breaking ties by 3D point count and then lower model ID. `SIMPLE_RADIAL` and `SIMPLE_PINHOLE` each ran from scratch. Both share one camera within the clip and fix its principal point at the image center.

The CSVs report original-resolution focal lengths and principal points. `f_px` is the mean of `fx` and `fy`. The `cx` and `cy` columns use OpenCV pixel centers. `status=ok` indicates a finite result. Inspect `registered` for the number of frames used by that reconstruction. The [control notes](COLMAP.md) document registration thresholds, warning counts, distortion and timing fields. We configured each COLMAP stage with one thread and seed zero. Independent jobs ran concurrently on a shared host, so elapsed times are unsuitable for a speed ranking.

## Additional comparison with a free principal point

We also evaluated [a third camera configuration](colmap_radial_ba.py) on the additional recordings. The settings were fixed before checking these estimates. Report each method separately. Choosing a different method for each recording after seeing its reference would bias the comparison.

1. Initialize one shared [`RADIAL` camera](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/sensor/models.h#L474-L486) with one focal length of 0.8 times the long edge, a centered principal point and two zero radial coefficients. We selected this initialization for the additional comparison. Both original models use COLMAP's default of 1.2.
2. Run incremental mapping with a fixed principal point. The focal length and both radial terms are free. Apply the same reconstruction selection rule.
3. Following [COLMAP's guidance](https://colmap.github.io/faq.html#principal-point-refinement), allow the shared principal point to move in one final [global bundle adjustment](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/controllers/bundle_adjustment.cc#L58-L76). Fit all registered views of the selected model and their 3D points. Keep focal length and both radial terms free. We used CPU Ceres with the [parallelism threshold](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/estimators/bundle_adjustment_ceres.cc#L198-L206) set to 2,147,483,647 residuals to ensure a single solver thread.

Only estimates after that adjustment enter this comparison. `mapper_points3d` and `points3d` give point counts before and after. `k2` multiplies the fourth power of normalized image radius. The final step records duration in `ba_s`, warning count in `ba_warnings` and the solver's `ba_termination` text. A finite result after `NO_CONVERGENCE` stays in the output with that label. Failed steps leave the estimate blank. A short reconstruction may constrain these additional parameters poorly. Changing three settings at once prevents attributing an improvement or regression to any single change.

## Reproduce

Run from the directory containing `colmap_control.py` with the [COLMAP environment](COLMAP.md#reproduction). This run used Linux ARM64, Python 3.12.12, NumPy 2.5.5, OpenCV 4.13.0.92, conda-forge COLMAP 4.2.1 build `cpu_lgpl_h709a936_11` and Ceres 2.2.0 build `cpulgplh68b1b9b_11`. The SHA-256 of the original driver was `2f5559069a986ead698efe509354325fc292794bf52f29b4174b595ff054e491`.

The SHA-256 of the additional driver was `5095b3e604ccec13b6730423497b965b7d483cb773c660b3ad3f5d0832bfa9b8`. The published driver omits one blank line after `import cv2` for repository formatting. Its SHA-256 is `9ffb1cf14650f753dc4714cc13c6d3a1c7b9793d0aa230ce47852eaa97f9ef5d`. The EuRoC preparation script also needs PyYAML. Use a separate data directory for each set. Replace the example cache path with a writable location outside the repository.

```sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cache=/path/to/benchmark-cache
mkdir -p "$cache/rerun"
python droid_prepare.py --root "$cache/first" --roles wrist --split dev
python droid_repeat.py prepare --root "$cache/repeat"
python droid_extra.py prepare --root "$cache/extra"
python tum/prepare_tum.py "$cache/tumnew" --download --extra
python euroc/prepare_euroc.py "$cache/euroc" --download

python colmap_control.py --threads 1 --model BOTH --logs "$cache/rerun/logs/smoke" \
    "$cache/first/inputs/AUTOLab-wrist" > "$cache/rerun/colmap_smoke_1t.csv"
for name in repeat extra
do
    python colmap_control.py --threads 1 --model BOTH --logs "$cache/rerun/logs/$name" \
        "$cache/$name/inputs/"*-wrist > "$cache/rerun/colmap_${name}_1t.csv"
done
python colmap_control.py --threads 1 --model BOTH --logs "$cache/rerun/logs/tumnew" \
    "$cache/tumnew/inputs/"freiburg* > "$cache/rerun/colmap_tumnew_1t.csv"
python colmap_control.py --threads 1 --model BOTH --logs "$cache/rerun/logs/euroc" \
    "$cache/euroc/inputs/"* > "$cache/rerun/colmap_euroc_1t.csv"
for name in extra tumnew euroc
do
    python colmap_radial_ba.py --logs "$cache/rerun/logs/${name}_ba" \
        "$cache/$name/inputs/"* > "$cache/rerun/colmap_${name}_radial_ba_1t.csv"
done
```

The following check compares the single-thread replay against the original development rows. It deliberately excludes the five elapsed times.

```sh
python - "$cache/rerun/colmap_smoke_1t.csv" <<'PY'
import csv
import sys

def records(path):
    with open(path, newline="") as handle:
        return [
            {k: v for k, v in row.items() if not k.endswith("_s")}
            for row in csv.DictReader(handle)
            if row["sequence"] == "AUTOLab-wrist"
        ]

expected = records("colmap_1t.csv")
replay = records(sys.argv[1])
assert len(expected) == 2 and expected == replay
print("Both camera models reproduced the development run")
PY
```
