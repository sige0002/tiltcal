# Map policy pixels back to camera rays

A wrist camera sends 672 × 376 images. A policy sees a 224 × 224 square. OpenPI's PIL helper puts 49 black rows above the image and 50 below it. A prediction in those rows has no camera ray.

Use `reframe` with the calibration of the **original stored image**. It computes the geometry without touching the image or fitting a new lens.

```python
import numpy as np
from tiltcal import Camera, reframe

K = [[420, 0, 335.5], [0, 420, 187.5], [0, 0, 1]]
src = Camera(K, np.zeros(5), (672, 376))
view = reframe(src, letterbox=(224, 224))

uv = np.array([[111.5, 111.0], [15.0, 30.0]])
keep = view.contains(uv)  # [True, False]
if keep.any():
    pixels = view.to_source(uv[keep])  # [[335.5, 187.5]]
    rays = view.rays(uv[keep])  # [[0, 0, 1]]

print(view.camera.K)  # intrinsics in policy pixels
print(view.valid_roi)  # (0, 49, 224, 125)
mask = view.valid_mask()  # boolean array, shape (224, 224)
```

You can pass a TiltCal `result.json` from either a moving camera or a calibration board, a ROS calibration YAML, the corresponding dictionary, or a `Camera` with dimensions. For COLMAP, use `reframe(read_colmap("cameras.bin", camera_id=1), letterbox=(224, 224))`. The reader handles COLMAP's pixel origin. Supply finite N × 2 arrays in **(u, v)** order. Convert heatmap indices or normalized predictions to image coordinates first.

- `view.to_source(uv)` and `view.rays(uv)` raise `ValueError` if any point is in padding or outside the image. Filter with `contains` to process just the supported points.
- `view.to_output(pixels)` maps source points forward and rejects points outside the crop.
- `view.rays` returns camera-frame directions with Z = 1. Multiply by independently known optical depth to get camera-frame XYZ. The mask describes image support. A lens can still fail to invert a ray there.
- `view.camera` carries the updated intrinsics and distortion. Keep the full `view` for checking padding. A camera matrix alone cannot distinguish image content from added borders.

[Check a policy point on a physical plane](pixels.md) with the same crop, resize and padding rules. [See the measurement on 131 real images](../bench/preprocessing/REAL.md), including missed corners and the effect of a one-pixel padding difference.

## Match the actual preprocessing

Sizes use **(width, height)**. A crop is **(x, y, width, height)**. Padding is **(left, top, right, bottom)**. Apply the crop first, resize its contents, then add borders. For example, a 1280 × 720 input cropped before a square resize gives these equivalent calls.

```python
from tiltcal import reframe

crop = (13, 17, 1249, 669)
a = reframe("lens/result.json", crop=crop, letterbox=(224, 224))
b = reframe("lens/result.json", crop=crop, resize=(224, 119), pad=(0, 52, 0, 53))
```

`letterbox` follows the [OpenPI client PIL helper](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/packages/openpi-client/src/openpi_client/image_tools.py#L15-L58). It divides both source dimensions by the larger source-to-target ratio, converts each result to an integer by truncation and puts the odd extra pixel on the right or bottom. Even the long edge can lose a pixel through floating-point truncation. If your framework rounds differently, use its measured integer `resize` and `pad` instead.

TiltCal's top-left pixel center is (0, 0). For a crop starting at x, the horizontal scale is the resized content width divided by the crop width. The corresponding pixel-center equation is

```text
u_out = (u_in - x + 0.5) * scale_x - 0.5 + left
v_out = (v_in - y + 0.5) * scale_y - 0.5 + top
```

This follows the half-pixel convention for [Pillow pixel centers](https://pillow.readthedocs.io/en/stable/handbook/concepts.html#coordinate-system) and OpenCV linear resize. A pixel centered at u covers [u − 0.5, u + 0.5). An enlarged border pixel can map to a fractional position such as −0.25 within the original first pixel. Interpolation can mix neighboring samples. The transform describes their geometry and does not recover lost texture.

Use the stored orientation and the exact resolution and crop for which the camera was calibrated. These operations omit flips, rotations, lens rectification, feature-grid offsets and resizers with `align_corners=True`. For multiple stages, check each stage's padding as you map positions back in reverse order.

## Export

`camera_info("camera.yaml", letterbox=(224, 224))` returns a YAML-ready dictionary. `view.matrix` is the 3 × 3 source-to-output affine matrix A. The transformed K is A K. All distortion coefficients retain their values and order. When given a [ROS calibration](https://github.com/ros2/common_interfaces/blob/rolling/sensor_msgs/msg/CameraInfo.msg#L43-L97) with R and P, the exporter keeps R and applies A P, assuming the same image operations on the rectified output. It expects any sensor binning and region selection to be reflected in the input size and K already.

Keep the padding mask separately. Check which models and coefficient counts your consumer supports. FOV lenses work with `reframe` but cannot be exported as ROS distortion coefficients. To create a pinhole stream, remap the pixels with `Camera.rectification()`, keep its validity mask and use the returned camera for the remapped stream.

## Check against resized images

The [reproduction script](../bench/preprocessing/check_openpi.py) renders nine spots per case, runs the official OpenPI PIL resize and measures the spots' intensity centroids and content rectangle in the resulting RGB pixels. The table shows the **largest transverse displacement in millimeters at Z = 500 mm** versus the original spots. These synthetic pinhole cameras isolate preprocessing geometry. The measurements do not estimate real robot accuracy.

| Source or crop to 224 × 224 | Direct K scaling | Ideal letterbox | Actual size without half-pixel shift | `reframe` |
|---|---:|---:|---:|---:|
| 1280 × 720 | 66.868 | 0.002 | 2.102 | 0.002 |
| 672 × 376 | 67.907 | 2.211 | 1.720 | 0.023 |
| 1249 × 669 crop | 67.433 | 2.891 | 2.074 | 0.025 |
| 415 × 607 crop | 56.968 | 1.879 | 1.530 | 0.007 |
| 302 × 189 | 63.385 | 3.013 | 0.676 | 0.011 |

All controls know the crop. Direct scaling stretches the cropped K to the full square. Ideal letterboxing uses a common continuous scale, a half-pixel shift and symmetric fractional padding. The third control uses measured content dimensions and offsets. A manual inverse using both the measured rectangle and the half-pixel equation matches `reframe` within 10⁻⁹ mm on all 45 points. Remaining centroid differences were below 0.008 output pixels.

With TiltCal installed, use the OpenPI source tree at the linked revision and Pillow for this optional comparison. The recorded run used Pillow 13.0.0 and NumPy 2.6.0. The script prints the helper's SHA256 fingerprint.

```sh
PYTHONPATH=/path/to/openpi/packages/openpi-client/src python bench/preprocessing/check_openpi.py
```

For a separate pixel comparison, append image paths to that command. The script compares OpenPI's result to a Pillow resize using the content size and location from `reframe`. All RGB values matched on the first stored frame of each of the [13 DROID wrist recordings](../bench/work/DROID_EXTRA.md) with the input pattern `droid-extra/inputs/*/000000.png`. This checks placement and resizing on real frames. The millimeter table uses only the synthetic spots.
