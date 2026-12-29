# Can a GPU prior help the RGB solver?

Exploratory protocol written after the main image and neural controls, before running either combination. Use the same 32 images per clip. Never read reference intrinsics when producing initializations. The public pre-calibrations have already been scored, so improvements on this replay would still need an independent test.

* Compare adaptive estimation with its standard three starts against adding one fourth start from the existing AnyCalib general checkpoint on all 32 RGB frames. Take the component medians of positive finite estimates of fx and fy, average them and divide by the long image edge. Use the already specified network lens families in [networks.py](networks.py). This gives the learned branch coarse lens information. Feed only this extra focal ratio to the solver. Neither distortion nor principal point comes from the network.
* Control for the extra start by adding 1.0 to the guided ratios or 0.53 to the FOV ratios, inside their widest or low-focal gaps. The adaptive branch choice precedes focal initialization. Keep selection and scoring identical. Compare to the unaltered default and AnyCalib's direct component median on the same inputs.
* Evaluate all 35 ETH3D test scenes, 25 even MonoVO scenes, 18 TUM VI later windows, 13 DROID, six TUM RGB-D, and six EuRoC clips. The first three groups are scene splits, the last three are development. Use the same 10 mm / 500 mm all-ray test, median maximum, angle, focal error and coverage. Preserve missing results and mark warnings. Do not pick a start from the external score or mix methods across clips. No change to the default based on this replay.

## Outcome

**Adding the learned start changed none of the pass/fail decisions** on the 102 clips with a ray reference. Both methods were within the limit on the same 41 clips. The fixed extra start lost one passing wrist recording. Each variant returned 93 valid grids. We left the three-start solver as the default. The 102 inputs are a convenience count for this ablation. They have correlated hardware and very different fields of view.

| Input | At most 10 mm, default / fixed / learned | Median maximum in mm, default / fixed / learned |
| --- | ---: | ---: |
| ETH3D test | 17 / 17 / 17 of 35 | 6.798 / 6.798 / 6.656 |
| MonoVO even | 11 / 11 / 11 of 25 | 14.416 / 14.416 / 14.416 |
| TUM VI rooms 4–6 | 0 / 0 / 0 of 18 | 4,028 / 4,028 / 4,028 |
| DROID wrists | 6 / 5 / 6 of 12 | 9.624 / 11.143 / 9.624 |
| TUM RGB-D | 1 / 1 / 1 of 6 | 13.114 / 13.114 / 12.162 |
| EuRoC | 6 / 6 / 6 of 6 | 6.363 / 6.363 / 6.363 |

For MonoVO even, the learned start increased the below-5% focal count from 23 to 24. The fixed extra start left it at 23. The controls use the same images for the network and geometry. A learned start only affects initialization. The matcher, branch selection, adjustment and candidate checks are unchanged. The network ran on a GPU and the geometric solver used a CPU. The replay reused the per-frame network predictions. This does not evaluate learned feature matching or a joint learned optimizer.

See the [runner](seed.py), [per-clip starting ratios and warnings](release/decisions.csv), [all summaries](release/summary.csv) and [GPU instructions](REPRODUCE.md#optional-gpu-comparisons). To try an already available estimate, pass `--initial-focal-ratio 0.75` or `solve(frames, initial_focal_ratio=0.75)`. This example assumes the estimated focal length is 75% of the long image edge. Supply the ratio before any nonuniform stretch. Do not supply a test label to compare methods.
