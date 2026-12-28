# Can an ordinary work video calibrate a camera?

[Browse all 57 inputs](https://sige0002.github.io/tiltcal/work.html) · [Compare 30 book inputs](https://sige0002.github.io/tiltcal/crop.html) · [Recompute the tables](#reproduce)

**A robot moving in the frame does not guarantee usable calibration motion.** The released default flagged or declined every one of the twelve first evaluation wrist clips. The strongest practical result here is detection of a changed principal point on deliberately captured, textured planes. For unstructured 3D footage, COLMAP usually gave better focal estimates in these experiments.

## What was measured

* The [primary plan](PROTOCOL.md) used one development episode from [DROID](DROID.md) and one development sweep from [TUM RGB-D](tum/README.md). The original test comprises twelve further DROID episodes each with wrist and two external views, and four TUM recordings. This is 44 camera streams including development. A [later check](DROID_REPEAT.md) added a different wrist recording from each of the 13 labs. Reusing optics and workspaces limits generalization. The twelve evaluation wrist streams use ten unique serials. The four TUM evaluation streams use two calibration profiles.
* Each estimator received the same 32 uniformly spaced source frames. Every camera was fit independently. TiltCal used neither lens metadata, RGB-D depth, a second camera, pose logs nor reference parameters to estimate K. The no-image shortcuts use family knowledge explicitly. The reported DROID intrinsics are for rectified SDK views. The TUM comparisons use the published calibration tables. These references have their own limitations.
* Focal error is `100 × |mean(fx, fy) / mean(reference fx, reference fy) − 1|`. **Median** includes all numerical fits, even flagged ones. **Below 5%** uses all inputs as denominator, including failures. A candidate has no internal warning. A returned estimate may still be unsuitable for use.
* The XY metric is the largest discrepancy over the [63 sampled pixels](../../WORK.md#reading-the-numbers) on a camera-frame plane at Z = 500 mm. A table median is taken over per-recording maxima. GuptaLab wrist has an unresolved orientation conflict and is excluded only from center and ray comparisons. We have no ground truth for physical grasp error.
* The frozen PNG run and the release rerun are both provided. The fitting code was [frozen](frozen.sha256) before the original test. The product's **input conversion and warning policy changed after the test**. Release numbers describe the current product on known clips, with no fresh blind validation of those changes. Read the [additional protocol](SECONDARY.md) alongside the original plan.

## Results on the first evaluation recordings

| Estimator | DROID fits | Median | Below 5% | TUM fits | Median | Below 5% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [TiltCal released scene](release.csv) | 11/12 | 8.25% | 4/12 | 4/4 | 7.86% | 2/4 |
| TiltCal released auto | 11/12 | 7.21% | 5/12 | 4/4 | 7.86% | 2/4 |
| [Frozen PNG scene](results.csv) | 11/12 | 10.98% | 1/12 | 4/4 | 2.90% | 3/4 |
| [Frozen PNG auto](auto.csv) | 11/12 | 5.86% | 4/12 | 4/4 | 2.90% | 3/4 |
| Original plane solver, 32 views | 10/12 | 1.88% | 6/12 | 4/4 | 17.97% | 2/4 |
| [COLMAP SIMPLE_RADIAL](colmap_1t.csv) | 12/12 | 9.08% | 3/12 | 4/4 | 0.86% | 4/4 |
| [COLMAP SIMPLE_PINHOLE](colmap_1t.csv) | 12/12 | 6.48% | 5/12 | 4/4 | 1.25% | 4/4 |
| [COLMAP view graph](colmap_view_graph.csv) | 12/12 | 109.13% | 0/12 | 4/4 | 22.43% | 1/4 |
| Family-specific guess | 12/12 | 0.21% | 7/12 | 4/4 | 1.53% | 4/4 |

The family baseline scales the AUTOLab reference focal by the image width ratio for DROID, and uses 525 px on TUM. Both guesses assume a centered pinhole. TUM's published focal lengths are clustered. A low error on these few profiles can come from a prior alone.

**Paired comparison.** On the eleven wrists where the released scene solver and COLMAP both returned numbers, median errors were 8.25% for TiltCal, 7.81% for SIMPLE_RADIAL and 5.96% for SIMPLE_PINHOLE. TiltCal beat the pinhole alternative on 4/11. Across all four TUM comparisons it lost to both. Taking one median per DROID serial and then the median over serials, the full-set pinhole result becomes 4.27%. See [COLMAP settings](COLMAP.md) for the single-thread primary run, [four-thread rerun](colmap_4t.csv), graph mode and [independent file checks](colmap_checks.csv). There is no runtime ranking.

**Fixed controls.** All 24 held-out external cameras and the two development external cameras returned insufficient evidence in the released scene path. The older plane estimator also declined all 24 evaluation controls. A fixed camera viewing a moving arm lacks the static-scene camera motion required by this solver. These examples do not test every moving foreground.

## Where the checks fail

* Of the first twelve evaluation wrists the release default produced **0 candidates, 11 reviews and one refusal**. The original plane solver returned ten estimates but nine had warnings. Auto mode produced one unflagged estimate, on the orientation-ambiguous GuptaLab stream. These results do not support unattended calibration on robot work footage.
* [Second recordings](release.csv) had twelve estimates with median error 6.30% and one candidate, WEIRD, whose focal difference was **10.75%** and XY discrepancy reached **48.71 mm**. Eleven first/second pairs had two estimates. Their median maximum disagreement was 37.43 mm. No pair produced two unflagged results. The corresponding [original PNG test](repeats.csv) measured 80.08 mm.
* The released scene solver produced **two candidates** on the four TUM test recordings. The internal 10 mm checks would allow just one, `freiburg3_sitting_halfsphere`. Refits differed by at most 3.11 mm and near-tied models by at most 3.24 mm. Its reference discrepancy reached **11.54 mm**. We reproduced the decision with `--budget-mm 10` and the refusal with the same budget plus `--compare`. Incremental agreement cannot rule out systematic bias.
* The median maximum XY discrepancies of the released scene solver were **40.33 mm on ten wrists** and **29.80 mm on four TUM clips**. For COLMAP pinhole the medians were 39.60 mm on eleven wrists and 12.74 mm on four TUM clips. The wrist denominators differ.
* The first PennPAL wrist clip registered 31/32 images under COLMAP SIMPLE_RADIAL. Mean reprojection error was about 0.74 px at the working resolution, yet focal error exceeded 340%. On the same sequence SIMPLE_PINHOLE came within 1.44%. See the [COLMAP export cross-check](colmap_checks.csv). This example illustrates model sensitivity.

### Why video and PNG scores differed

We [checked every frame](decode.csv) used from all 39 original DROID streams. The PNGs held exactly the same decoded color pixels. Reading PNGs directly in gray versus converting video color with `cvtColor` differed by at most **one gray level**. That changed feature selection, matching and optimization. WEIRD wrist changed from 95.90% error in the frozen PNG pipeline to 3.42% in the video pipeline. Both were flagged.

The public API now uses one color conversion for still folders and video. The [release replay](release.py) checks equality of the recovered parameters on all 39 views. It also repeats otherwise unflagged file-based scene estimates with the lowest gray bit removed and warns on instability. Its perturbation results are diagnostic. Some errors remain invisible, and the TUM numbers got worse. `budget10` in the CSV summarizes a 10 mm filter over recorded grids without ground truth. A separate CLI run may additionally flag the perturbation's own budget checks.

### Version sensitivity

A fresh install with OpenCV 4.14.0.94 returned **470.40 px** on REAL wrist MP4, exactly one of the initial focal seeds. The recorded 4.13.0.92 run returned **401.75 px**. Both runs flagged the estimate and declined both external streams. Reinstalling 4.13.0.92 in that same clean environment reproduced all three decisions and parameter arrays exactly. The package now pins this tested OpenCV wheel. Python, OpenCV, NumPy, SciPy and architecture information is included in new work results. The pin reduces one source of variation. Other environments can still differ.

## A more controlled use case

[HomoTT Book](../DATA.md) provides multiple views of one object with known camera parameters. We used twelve grayscale frames for each of its 15 camera IDs and simulated a left crop of `width // 5`, with no resizing. These cameras had been evaluated previously. This is a paired stress test, with two prior development IDs included. The published full-image principal points are exactly centered. Results on one book and one artificial crop do not establish general camera calibration accuracy.

| Input and policy | Focal median | Below 5% | Median center distance | Candidates |
| --- | ---: | ---: | ---: | ---: |
| Original, center fixed | 0.68% | 15/15 | 0.0 px | 13/15 |
| Original, center free | 0.91% | 13/15 | 20.9 px | 13/15 |
| Original, automatic choice | 1.00% | 13/15 | 8.9 px | 13/15 |
| Cropped, center fixed | 4.04% | 11/15 | 281.5 px | 3/15 |
| Cropped, center free | 0.97% | 15/15 | 18.7 px | 8/15 |
| Cropped, automatic choice | 1.18% | 15/15 | 14.2 px | 11/15 |

[All 90 fits](crops.csv) include warnings. Selection freed the center on all fifteen crops and on nine originals. A known centered camera benefits from fixing the center. For a known asymmetric crop, free-center fitting had a lower focal median. Automatic selection is useful when the crop history is unavailable. The original command processed at most 1120 pixels on the long edge and the new command used 960.

### Holding the matches fixed

To isolate model choice, we [re-extracted each input once](ablation.py) at 960 pixels and passed exactly the same matched coordinates to all three policies. The automatic run reproduces the focal estimates and selected models in the table above. The following medians are computed from [90 same-track fits](ablation.csv).

| Input and policy | Focal median | Below 5% | Median center distance | Median of max XY differences at 500 mm |
| --- | ---: | ---: | ---: | ---: |
| Original, center fixed | 1.28% | 15/15 | 0.0 px | 5.55 mm |
| Original, center free | 1.00% | 13/15 | 20.9 px | 9.02 mm |
| Original, automatic choice | 1.00% | 13/15 | 8.9 px | 6.70 mm |
| Cropped, center fixed | 4.46% | 8/15 | 281.5 px | 65.67 mm |
| Cropped, center free | 1.18% | 15/15 | 21.5 px | 8.86 mm |
| Cropped, automatic choice | 1.18% | 15/15 | 14.2 px | 7.50 mm |

Focal and center statistics include all 15 camera IDs. XY medians include 14. The DellWide reference lens failed the 0.2 px inverse/forward round trip on the grid both before and after cropping. This test uses the same grayscale arrays for all methods. The release CLI converts color images differently from OpenCV's direct grayscale loader. To reproduce the exact pixels, use the grayscale iterator in `crop.py`. All six treatments use the same twelve source frames per ID. These tiny differences in median error between free-center and automatic models are descriptive only.

## Reproduce

Use a fresh environment from the root of this repository. The original run used Linux ARM64, Python 3.12.12, NumPy 2.5.5, SciPy 1.18.1 and OpenCV 4.13.0.92. Different versions, CPUs and threading can affect results. The first command only summarizes committed tables. Re-running the full benchmark requires network access, several GB of data and sufficient scratch space. See [DROID](DROID.md), [repeats](DROID_REPEAT.md), [TUM](tum/README.md), [HomoTT](../DATA.md) and [COLMAP](COLMAP.md) for licenses, versions and the individual procedures.

```bash
python bench/work/summary.py
sha256sum -c bench/work/frozen.sha256
python -m pip install . numpy==2.5.5 scipy==1.18.1 opencv-python-headless==4.13.0.92
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
cd bench/work
run=$(mktemp -d)
d="$run/droid"
r="$run/repeat"
t="$run/tum"
p="$run/predictions"
python droid_prepare.py --root "$d"
python droid_repeat.py prepare --root "$r"
python tum/prepare_tum.py "$t" --download
python predict.py scene "$p" "$d"/inputs/* "$t"/inputs/freiburg*
python predict.py legacy "$p" "$d"/inputs/* "$t"/inputs/freiburg*
python predict.py video "$p" "$d"/cache/*/*.mp4
python predict.py auto "$p" "$d"/inputs/*-wrist "$t"/inputs/freiburg*
python predict.py scene "$r/predictions" "$r"/inputs/*-wrist
python predict.py release "$p" "$d"/inputs/* "$t"/inputs/freiburg*
python predict.py release-auto "$p" "$d"/inputs/*-wrist "$t"/inputs/freiburg*
python predict.py release "$r/predictions" "$r"/inputs/*-wrist
python decode.py "$d" > "$run/decode.csv"
python droid_references.py --root "$d"
python droid_repeat.py references --root "$r"
python score.py "$p" "$d" "$t" "$run/results.csv"
python secondary.py "$p" "$d" "$t" "$r" "$run"
python release.py "$p" "$d" "$t" "$r" "$run/release.csv"
python site.py "$p" "$d" "$t" "$r" "$run/work.html"
python ../prepare.py --split dev --output "$run/book"
python ../prepare.py --split test --output "$run/book"
python crop.py "$run/book" "$run/crops.csv"
python ablation.py "$run/book" "$run/crops.csv" "$run/ablation.csv"
python plane_site.py "$run/book" "$run/crops.csv" "$run/crop.html"
```

`score.py` reads the committed COLMAP CSVs by default. Run the [control procedure](COLMAP.md) and supply `--controls /path/to/rerun` to use regenerated files. The data scripts keep raw recordings out of version control. The results CSVs contain derived statistics and source identifiers. DROID and HomoTT data are credited in the corresponding protocol files. TUM use is subject to the source dataset terms.
