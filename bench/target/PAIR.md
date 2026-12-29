# Stereo checks on synchronized views

Motivation and protocol, written before scoring cross-camera predictions. We inspected the board normals, relative orientations and baseline lengths on the [OpenCV sample](README.md). All 13 pairs appear consistently ordered. The two cameras have nearly parallel optical axes. This is one example rig. The true poses and translations are unknown.

Use the existing 13 JPEGs per camera, with 9 × 6 inner corners. Reserve the last three pairs before fitting either camera. Measure prediction error in the opposite view in both directions on these three pairs. Fit the board pose using one image only, transfer the rigid board with the estimated transform, and compare to detected corners in the other image. Report median, p95, maximum, view coverage and any failures. All points measure pixels in the destination image. Errors include pose fit and corner localization. Both detectors can be wrong.

Use each camera's unchanged target calibration on clean development images for all methods. Compare OpenCV stereoCalibrate with fixed intrinsics on all supplied pairs and on clean pairs. Also include the same OpenCV solution after removing the single pair with the largest joint image residual. Test every possible one-pair corner-order reversal and every single transposition of two right-camera development images. These artificial perturbations model two well-defined failure modes. They say nothing about failure prevalence or smooth clock drift.

The principal utility is to see transfer errors and inconsistent pairs before using the transform. Require repeatable bounds on retained coverage, report all rejected examples and state any clean-data losses. No comparison to unsynchronized rig tools, AprilTag pipelines or a general ranking of stereo solvers. No changes to monocular estimation.

## Results and extra controls

The comparison is on [fixed detections](pair.py). All methods receive the same intrinsics, including in the corrupted-input tests. All methods finish with the same OpenCV fixed-intrinsics stereo solver, and the scoring step resolves orientation for every method. We first evaluated a plain fit, dropping one pair, and geometry consensus. After seeing those results we included two stronger controls and summarized how frequently p95 was at most 1 px. The two extra controls remove the pair with largest Euclidean norm of OpenCV's left and right per-view RMS residuals, refitting after each removal.

* `drop_two` repeats this exactly twice, prior knowledge of how many pairings a transposition breaks.
* `iterative` stops if the worst pair is within the median plus max(1.25 px, 4.5 × MAD), or after five removals. Different thresholds or alternative robust fits could change this result.

We then added a third, simple control. `median_pose` flips the right ordering if the two board diagonals have a negative dot product. It computes a right-from-left translation from each pair of poses. Discard any translation whose distance from the component-wise median is above the median distance plus 4.5 times its MAD. This is a useful shortcut with similarly oriented cameras. No removal count is needed.

Each cell reports the median of run-level p95 errors in pixels, followed by the number within 1 px. Each run has 324 pixel distances from 162 paired corners, three views and two directions. The distances are correlated. The same reserved images are used repeatedly.

| Input | All pairs | Drop one | Drop two | Iterative | Median pose | TiltCal consensus |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, 1 run | 0.633 · 1 | 0.626 · 1 | 0.630 · 1 | 0.633 · 1 | 0.633 · 1 | 0.633 · 1 |
| One reversed corner order, 10 runs | 21.186 · 0 | 0.635 · 10 | 0.630 · 10 | 0.635 · 10 | 0.633 · 10 | 0.633 · 10 |
| Two swapped right views, 45 runs | 83.535 · 0 | 53.199 · 0 | 0.637 · 45 | 0.638 · 44 | 0.637 · 45 | 0.637 · 45 |

The original fit and TiltCal coincide on these clean inputs. TiltCal recovered the correct order for all ten reversals and removed the two mismatched pairs in all 45 transpositions, with warnings for the latter. The control with an exact removal count matched the transfer errors on those transpositions. A simple iterative check without that information also recovered 44. Median pose retained exactly the same views as TiltCal in every run and tied its errors. The added convenience is inspecting each retained pairing, its corner order and predictions in the other image. There is no evidence of a general precision advantage on clean, well-paired data.

After the pairing experiment, we added a [second stereo initialization and an ambiguity warning](ROLL.md) following the near-180° tests. The 336 pairing rows including all consensus errors stayed identical when we repeated the benchmark.

### Reproduce

Prepare the pinned OpenCV `left` and `right` folders following the [target instructions](README.md). Set `opencv` to their common parent and run from the repository root.

```sh
python bench/target/pair.py "$opencv" > check.csv
diff -u bench/target/pair.csv check.csv
tiltcal pair "$opencv/left" "$opencv/right" --grid 9 6 --out example
```

See [all 336 rows](pair.csv), the [interactive result](https://sige0002.github.io/tiltcal/pair.html) and the [capture and geometry guide](../../docs/stereo.md). The reported 3.323-square baseline is an estimate without a physical distance reference.
