# Does rounding a point move it more than changing the calibration?

If a model returns fractional image coordinates, how much would you lose by rounding them to integer pixels? With the two TUM RGB-D `xyz` calibrations, rounding on a 224 × 224 output grid moved the estimated point further than switching between TiltCal and COLMAP at **1,427 of 1,560** and **1,489 of 1,536** check corners. Both estimates can share a bias. The table below also compares each prediction to the known board coordinates.

[Run the calculation](quantize.py) · [All 32 rows](quantize.csv) · [Inspect camera 1](https://sige0002.github.io/tiltcal/verify.html) · [Try one pixel](../../docs/pixels.md)

## Try your own plane

Use a recent `tiltcal verify` report with a measured square size for distances in mm. Add `--against` at verification time to compare two calibrations. A single calibration works too. The script reads the poses and detections from the JSON and writes CSV to standard output. Check the original warnings and coverage before using the numbers.

```sh
# From a checkout with TiltCal installed, try the embedded example first
python bench/indoor/quantize.py --sizes 224 448
python bench/indoor/quantize.py paired/checks.json --sizes 112 224 448
python bench/indoor/quantize.py paired/checks.json --inside --sizes 224
```

This assumes a square output grid on the full image with [OpenPI PIL padding](../../docs/preprocessing.md) and zero-based pixel centers. Use the grid on which your system **rounds the coordinate**. A policy may read a 224 × 224 image yet output continuous coordinates or use a different number of bins. If it preserves fractional positions, the rounding step need never occur. A denser grid does not add visual information.

## What changes?

The following are **medians in board squares** at 224. `Shift` is the distance between two XY predictions for the same check corner. `Error` is the distance to its known XY. Each method fits its own plane transform on the same separate corners. Lens shift uses the original fractional coordinates. Rounding shift keeps the primary calibration and pose fixed.

| Calibration input | Rounding shift | Lens shift | Larger rounding shift | Primary error, fractional → rounded | COLMAP error, fractional → rounded | Raw homography error, fractional → rounded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fr1 xyz | 0.04389 | 0.00576 | 1427/1560 | 0.01190 → 0.04828 | 0.01645 → 0.05177 | 0.01220 → 0.04769 |
| fr1 room, review | 0.04400 | 0.00333 | 1539/1560 | 0.01285 → 0.04860 | 0.01164 → 0.04807 | 0.01220 → 0.04769 |
| fr2 xyz | 0.04710 | 0.00471 | 1489/1536 | 0.00593 → 0.04817 | 0.00774 → 0.04850 | 0.00629 → 0.04795 |
| fr2 pioneer 360, review | 0.04705 | 0.00823 | 1444/1536 | 0.00703 → 0.04854 | 0.01300 → 0.05135 | 0.00629 → 0.04795 |

For a fixed plane a raw homography is a strong control. It had slightly **lower** rounded median error than the primary lens on all four rows at 224. COLMAP had lower fractional error on the room calibration. The tools make it possible to check those alternatives on the same points.

Changing the coordinate grid to 448 lowered the rounded median errors of the primary `xyz` estimates to 0.02802 and 0.02425 squares. The corresponding 95th percentiles fell from 0.12147 to 0.06788 and from 0.09896 to 0.05145. The script reports both statistics at each size. These are pooled corner measurements on repeated images of two cameras. They do not establish policy accuracy or robot positioning error.

## Protocol and limits

1. Use the [released fits](release/fits.csv) from the two ordinary RGB sequences per unrectified TUM camera. Keep both the flagged and the unflagged estimates. The primary method is adaptive and the alternative is COLMAP OPEN_BA. Use the separate board captures already studied in the [plane comparison](release/board-errors.csv). This is an exploratory analysis of those observations.
2. Detect 48 corners on the original 640 × 480 images. For each pose fit 24 alternating corners and keep the other 24 for checks. Camera 1 has 65/65 usable images and camera 2 has 64/66. The two calibrations per camera reuse the same board images. A direct undistortion-free homography fits source pixels to board XY on the same fitting points.
3. Transform each held-out location to the padded grid. Compare its fractional location with its nearest integer center on each axis using round-to-even for ties. Undo padding and resize with the pixel-center convention. Intersect each ray with its fitted plane, keeping the pose fixed during rounding. Check the unrounded XY against the original report. No images are resized or redetected in the rounding step. [Redetection has its own experiment](../preprocessing/REAL.md).
4. Keep all held-out points in the main results, including two per image outside the convex hull of pose-fitting corners. With `--inside`, select by **known target XY**, including points on the boundary. On the two `xyz` comparisons at 224, rounding caused the larger shift at 1,327/1,430 and 1,372/1,408 retained corners. This selection does not constrain the predicted XY.
5. A comparison uses views with both poses. Inspect `sampled`, `usable`, `available` and `points`. If a selected check cannot be projected the script stops. The board units come from the verification report. They cannot be converted to mm without knowing the square pitch.

## Rebuild the CSV

Use the two verified archives from the [board reproduction step](REPRODUCE.md) in `$data/boards`. The following commands run locally with the base installation. Expected warnings include the two reviewed calibrations and missed board detections.

```sh
python bench/indoor/quantize.py --tum-cache "$data/boards" > "$data/full.csv"
python bench/indoor/quantize.py --tum-cache "$data/boards" --inside > "$data/inside.csv"
{ cat "$data/full.csv" && tail -n +2 "$data/inside.csv" ; } > "$data/quantize.csv"
diff -u bench/indoor/quantize.csv "$data/quantize.csv"
```
