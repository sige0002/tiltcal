# What does one model pixel mean on the work surface?

[Try the public capture](https://sige0002.github.io/tiltcal/verify.html) · [Image preprocessing](preprocessing.md) · [Independent checks](guide.md#verify-on-a-new-board-capture) · [Real resized images](../bench/preprocessing/REAL.md)

Consider a model that predicts the center of a 224 × 224 image. The original camera delivered 640 × 480 pixels. An OpenPI PIL resize with padding puts that center at (319.5, 239.5) in the source. How large is a one-pixel change on the observed plane? Would a second calibration move the prediction further?

## Try it without a camera

Open the [example report](https://sige0002.github.io/tiltcal/verify.html) and select **Save checks.json**. View 4 is the fourth image, `left-0003.png`. In this capture the board extends across the image center. Run this from the download folder with TiltCal installed.

```sh
tiltcal points checks.json --view 4 --letterbox 224 224 --uv 111.5 111.5
```

| Quantity for this view | Value |
| --- | ---: |
| Primary lens, XY in board squares | 5.34695, 0.57680 |
| Second lens, XY in the same frame | 5.34097, 0.57556 |
| Distance between those predictions | 0.00610 squares |
| Largest shift from one adjacent pixel | 0.15807 squares |

The two lenses agree more closely here than the displacement from a one-pixel change. Both can still be wrong. This example uses the [TUM RGB-D calibration images](../bench/target/README.md) and estimates from the separate `freiburg1_xyz` sequence (adaptive and COLMAP OPEN_BA). We kept the distance in board squares because this example does not supply a measured pitch. The [full comparison](../bench/indoor/release/board-errors.csv) includes different sequences on the same hardware.

Choose **Lens disagreement** in the report to see the XY distance between the two predictions at shared check corners. The table still shows the primary error. Select a view to inspect the axes, click anywhere on the image, and copy the command below the map. The 224 × 224 option converts that image location to the corresponding fractional policy pixel. It assumes the full image was processed with OpenPI's PIL helper.

For a whole set of held-out points, [compare output grid sizes](../bench/indoor/QUANTIZE.md). This isolates integer rounding from lens choice and reports the error of a direct homography as well.

## Use with your own capture

1. Pick the calibration of the original stream. Keep the exact ordering of any crop, resize and padding operations.
2. Capture a board on the surface. Use `tiltcal verify` with an independently measured `--square-mm` for metric coordinates and optionally `--against` for a second calibration. Check that both poses use the same corners.
3. Choose the view that matches the observation. Use this mapping only while the plane, board reference and camera remain fixed relative to one another. Select pixels that are actually on that plane. Height above the surface changes the answer.
4. Inspect the frame name, coordinate axes and extrapolation flags. A plain checkerboard can reverse between views. Mapping the board into a robot base frame needs an independently checked transform.

```python
from tiltcal import board_points

result = board_points(
    "checks.json",
    [[111.5, 111.5], [115, 120]],
    view=4,
    letterbox=(224, 224),
)
print(result["frame"], result["unit"], result["xy"])
print(result["one_pixel_shift"], result["outside_fit_hull"])
if "comparison" in result:
    print(result["comparison"]["delta"])
print(result["warnings"])
```

`view` is one-based, including any views where detection failed. `uv` uses zero-based pixel centers. For custom preprocessing supply `--crop X Y W H`, then `--resize W H`, then `--pad LEFT TOP RIGHT BOTTOM` as appropriate. An optional crop may precede `--letterbox`. A padding pixel has no ray. Points outside the source pixel centers, including some fractional locations at an enlarged border, are refused.

`one_pixel_shift` is the largest of four XY distances on the primary plane after moving exactly one input pixel left, right, up or down. It is local sensitivity, with lens and pose fixed. It becomes null if any of the four samples is unavailable. It does not cover diagonal movement or lens, pose and depth uncertainty.

`--max-delta 0.01` asks for both lenses and at most 0.01 of the **report unit** of disagreement at each queried point. The two poses are estimated separately. The command returns 2 if the requested comparison fails or is unavailable. `--strict` also returns 2 for warnings, extrapolation, a primary budget failure or a reviewed camera. Invalid arguments, unusable primary views and pixels in padding return 1. A successful lookup alone cannot authorize physical motion.
