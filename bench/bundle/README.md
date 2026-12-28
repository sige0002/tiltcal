# How much calibration can 32 frames recover?

[Explore every input](https://sige0002.github.io/tiltcal/bundle.html) · [Protocol](PROTOCOL.md) · [Predictions and errors](results.csv) · [Summary](summary.csv) · [Additional starts](posthoc.csv) · [Stability](stability.csv) · [Method and related work](../../BUNDLE.md)

We tested the original `scene` and `plane` estimators, the new `bundle` estimator, three configurations of COLMAP 4.2.1 and simple camera-family priors. The strongest result for the new method is on **moving wrist cameras**. For sparse drone views we would start with COLMAP RADIAL and a final global bundle adjustment.

[![Fraction of clips below five percent absolute focal error](../../docs/bundle.svg)](https://sige0002.github.io/tiltcal/bundle.html)

## Additional recordings

The original evaluation clips became development data. This table uses different recordings. [DROID](../work/DROID_EXTRA.md) contributes 13 manipulation episodes from 12 wrist serials, only one previously unseen here. [TUM RGB-D](../work/tum/EXTRA.md) contributes two new recordings per existing camera profile. [EuRoC MAV](../work/euroc/README.md) adds a different camera type. Two monochrome cameras share three flights and sampling times. Treat these as three small studies. They do not represent 25 independent camera models.

Each cell gives **number below 5% / all inputs** followed by **median absolute focal error among returns**. A warning is a return. An abstention misses the threshold. All COLMAP models returned numbers on every additional stream. The [control procedure](../work/COLMAP_TRANSFER.md) retains finite solutions even when a final solve reports non-convergence.

| Method | DROID wrist | TUM RGB-D | EuRoC MAV |
| --- | ---: | ---: | ---: |
| TiltCal bundle | **12/13 · 0.60%** | 5/6 · 1.86% | 3/6 · 5.65% |
| TiltCal scene | 5/13 · 5.58% | 4/6 · 4.07% | 0/6 · 119.21% |
| TiltCal plane | 5/13 · 3.20% | 2/6 · 6.84% | 2/6 · 8.80% |
| COLMAP SIMPLE_PINHOLE | 8/13 · 3.29% | **6/6 · 1.00%** | 0/6 · 138.59% |
| COLMAP SIMPLE_RADIAL | 6/13 · 6.01% | 3/6 · 4.83% | 2/6 · 9.32% |
| COLMAP RADIAL + final BA | 7/13 · 4.54% | 5/6 · 2.00% | **6/6 · 1.03%** |
| Camera family, no images | 10/13 · **0.16%** | 6/6 · 1.57% | No prior used |

* **DROID.** Bundle returned 12 estimates, including two warnings, and refused IRIS. It had lower focal error on 7 of 12 paired clips against SIMPLE_PINHOLE and 11 of 12 against each radial control. On the 12 common returns, SIMPLE_PINHOLE's median was 3.05%. Taking each serial's median before aggregating gives 0.60% for bundle and 3.55% for SIMPLE_PINHOLE. The original AUTOLab focal length scaled by image width gives the lowest overall median. Many wrists have almost identical fields of view. That shortcut missed three episodes at the 5% threshold. It should be a serious option if the camera family is known.
* **TUM.** Bundle returned six estimates. SIMPLE_PINHOLE won four paired focal comparisons. The 525 px prior also beat bundle on median error.
* **EuRoC.** Bundle returned six estimates. The final-BA control won five paired focal comparisons and all six XY grid comparisons. Thirty-two uniformly sampled frames were 3.70–5.95 seconds apart at the median per flight. This is a difficult sparse-input case. We did not evaluate dense tracking.
* Plane returned 9, 5 and 6 estimates respectively. Scene returned all 25. Plane expects a tilted flat target and serves as a diagnostic comparison on these ordinary scenes.

## Does that help with positioning?

For each stream we compare the inverse-distorted rays of 63 pixels with the published camera model. At optical depth Z = 500 mm, measure XY distance and take the maximum across the central 80% of each image axis. The table gives the median of these per-stream maxima and the number of valid grids. Pose, depth, hand–eye and robot errors are outside this comparison.

| Method | DROID wrist | TUM RGB-D | EuRoC MAV |
| --- | ---: | ---: | ---: |
| TiltCal bundle | **9.25 mm** (11) | **11.59 mm** (6) | 61.81 mm (6) |
| TiltCal scene | 35.06 mm (12) | 20.69 mm (6) | 335.07 mm (6) |
| COLMAP SIMPLE_PINHOLE | 25.34 mm (12) | 17.65 mm (6) | 346.89 mm (6) |
| COLMAP SIMPLE_RADIAL | 27.57 mm (12) | 20.56 mm (6) | 95.91 mm (6) |
| COLMAP RADIAL + final BA | 30.97 mm (11) | 17.47 mm (6) | **17.12 mm** (6) |
| Camera family | 9.97 mm (12) | 14.31 mm (6) | — |

RAD's orientation is unresolved on this DROID cohort, so only its focal score is used. One additional RADIAL + BA grid failed inversion. Bundle won 7 of 11 paired XY comparisons against SIMPLE_PINHOLE on DROID and 4 of 6 on TUM. In DROID, bundle, the family prior and SIMPLE_PINHOLE had 6, 6 and 1 grids respectively at or below 10 mm. The exact reference and per-stream errors are in [results.csv](results.csv). The family prior already performs well at this depth.

## Where it breaks

| Cohort | Bundle candidates | Candidates below 5% | Candidate grids ≤10 mm / measurable candidates |
| --- | ---: | ---: | ---: |
| DROID | 10/13 | 10/10 | 6/9 |
| TUM | 4/6 | 3/4 | 1/4 |
| EuRoC | 2/6 | 2/2 | 0/2 |

The candidate counts use the default diagnostics with no reference and no budget. References were applied afterwards. A green result only means the checks did not trigger. [REAL wrist](https://sige0002.github.io/tiltcal/bundle.html#extra-REAL-wrist) had 0.93% focal spread on local refits but a 26.56 mm grid maximum against the reference. [Freiburg 1 XYZ](https://sige0002.github.io/tiltcal/bundle.html#tumnew-freiburg1_xyz) passed with 5.85% focal error. [V2 camera 0](https://sige0002.github.io/tiltcal/bundle.html#euroc-V2_01_easy-cam0) returned a warning with 122.37% focal error.

**Sensitivity to pixels.** The unchanged MP4 and the PNGs returned the same parameters and status for all 13 new wrists on this decoder. Clearing just the lowest gray bit changed four statuses. The perturbed run gave 12/13 below 5% but failed on a different stream. REAL's focal length changed by 99.22%. After this test we exposed an optional `--check-gray` diagnostic. It keeps the primary parameters and withheld two additional YAMLs, REAL and RAD, leaving eight candidates. This is a retrospective check on the same data. It is excluded from the primary comparison.

## Additional initializations

After seeing DROID and TUM results, we asked whether the initial focal lengths explained the difference. We ran [75 more COLMAP reconstructions](../work/COLMAP_MULTISTART.md) using TiltCal's three ratios with SIMPLE_PINHOLE. The last row selects the reconstruction with most registered views, then most points, then earliest start. Every fixed ratio and failure is included. Selection uses no camera references.

| Secondary COLMAP comparison | DROID wrist | TUM RGB-D | EuRoC MAV |
| --- | ---: | ---: | ---: |
| 0.45 × long edge | 7/13 · 3.96% | 5/6 · 1.57% | 0/6 · 106.91% |
| 0.80 × long edge | 7/13 · 3.29% | 6/6 · 0.85% | 0/6 · 138.70% |
| 1.40 × long edge | 9/13 · 3.15% | 6/6 · 1.50% | 0/6 · 138.16% |
| Selected by views and points | 5/13 · 13.34% | 6/6 · 0.88% | 0/6 · 104.43% |

On DROID even the strongest fixed ratio by hit count missed four episodes. A longer reconstruction can still predict the wrong lens. The different methods use different matching, filtering, resizing order, model selection and optimization. These comparisons cannot isolate a single cause, establish a general advantage over COLMAP, or rank learned systems.

## Development and reproducibility

On the [original DROID](../work/DROID.md) sample bundle returned 12/13 wrists, all below 5%. On the [second takes](../work/DROID_REPEAT.md) it returned 13/13 with 9 below 5%. It refused all 26 fixed cameras, which informed the stationary gate. On the five original TUM recordings all estimates were below 5%. See [the full summary](summary.csv). In development rows `scene` reuses the public release predictions in [the previous report](../work/release.csv). New comparisons run the earlier methods again.

The [internal protocol](PROTOCOL.md) and [estimator hashes](frozen.sha256) preceded bundle inference on the new episodes. The [archived source](https://github.com/sige0002/tiltcal/tree/0e04243be1e053b150eab8cefd2627849bb202f6) records that implementation. Review identified that a rejected optimizer step could count as an unchanged refit if no step had succeeded. We fixed the bookkeeping, added a failure test and exposed the optional gray check. [Release hashes](release.sha256) record those changes. All 158 prediction records matched the original run apart from elapsed time under [the replay check](replay.py). Defaults and estimator thresholds were unchanged.

For the 32-frame inputs use the same PNGs for all methods. Both cap the long edge at 960. TiltCal converts to gray before resizing. COLMAP's driver resizes color images before extraction. We used Python 3.12.12 on Linux ARM64 with one OpenCV thread per job and independent processes in parallel. Bundle median elapsed times were 9.1 s, 24.4 s and 13.0 s on DROID, TUM and EuRoC. These shared-host timings do not support a speed comparison. A process interrupted during the original run was resumed from missing outputs. Exclusive creation preserved completed files.

Run from the repository root. For the summary and tests no data download is needed.

```sh
python bench/bundle/summary.py
sha256sum -c bench/bundle/release.sha256
```

For a full run, review [DROID](../work/DROID_EXTRA.md), [TUM](../work/tum/EXTRA.md) and [EuRoC terms](../work/euroc/README.md#data-terms) first. The EuRoC archive has non-commercial conditions. The code license does not relicense data. Raw recordings are not included.

```sh
python -m pip install -e . numpy==2.5.5 scipy==1.18.1
data="$HOME/.cache/tiltcal-32"
mkdir -p "$data"
python bench/work/droid_prepare.py --root "$data/droid"
python bench/work/droid_repeat.py prepare --root "$data/repeat"
python bench/work/droid_extra.py prepare --root "$data/extra"
python bench/work/tum/prepare_tum.py "$data/tum" --download
python bench/work/tum/prepare_tum.py "$data/tumnew" --download --extra
python bench/work/euroc/prepare_euroc.py "$data/euroc" --download
JOBS=4 bash bench/bundle/run.sh "$data" "$data/pred" extra tumnew euroc droid repeat tum
python bench/work/droid_references.py --root "$data/droid"
python bench/work/droid_repeat.py references --root "$data/repeat"
python bench/work/droid_extra.py references --root "$data/extra"
python bench/bundle/evaluate.py "$data" "$data/pred" "$data/results.csv"
python bench/bundle/stability.py "$data/pred" "$data/stability.csv"
python bench/bundle/posthoc.py "$data" "$data/posthoc.csv"
python bench/bundle/site.py "$data" "$data/pred" "$data/results.csv" "$data/bundle.html"
```

Run the optional [COLMAP](../work/COLMAP_TRANSFER.md) and [three-start](../work/COLMAP_MULTISTART.md) reproductions separately. The scorers read the checked-in COLMAP CSVs by default. To summarize a new run, replace the corresponding files in a disposable checkout, including `bench/bundle/results.csv`, then run `python bench/bundle/summary.py --write`. In `summary.csv` a positive paired advantage is the comparator's error minus bundle's error. For an exact implementation replay on the same host, repeat `run.sh` at the archived commit in a separate output directory and run `python bench/bundle/replay.py OLD NEW`. Other hardware, decoders and numeric builds can produce different estimates.
