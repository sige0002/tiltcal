# From a clip to a checked camera ray

[Results explorer](https://sige0002.github.io/tiltcal/compare.html) · [Checkerboard PDF](https://sige0002.github.io/tiltcal/checker.pdf) · [Plane report](https://sige0002.github.io/tiltcal/verify.html) · [Two cameras](stereo.md)

A lens calibration describes an image stream, including its crop, scale and distortion processing. Start from the images that reach the policy. Save the original frames and any crop, padding and resizing instructions separately. Use a new calibration when zoom, focus, stabilization, image mode or optics change.

## Estimate from camera motion

Use a clip with sharp, overlapping views of stationary objects at several depths. Move sideways while also changing pitch and yaw. A robot can move in view if the background remains sufficiently visible and textured. A fixed camera observing a moving arm usually has too little evidence. Turn off digital stabilization and avoid cuts and focus changes.

```sh
tiltcal solve wrist.mp4 --start 2 --duration 12 --frames 32 --out run
tiltcal solve wrist.mp4 --repeat second.mp4 --check-gray --depth-mm 500 --budget-mm 10 --strict --out again
tiltcal solve wrist.mp4 --compare current.yaml --out compare
tiltcal solve gopro/ --geometry fisheye --out wide
```

The default samples 32 frames. Choose 8–80. Folders use sorted still images. Video decode and image orientation use the stored pixels. A video time range is in seconds. Each input in a list is fitted independently. The repeat option instead compares two recordings of one unchanged camera. A shared field of view, pixel grid and physical camera are the caller's responsibility.

```sh
tiltcal solve left.mp4 right.mp4 overhead/ --out session
python -m pip install 'tiltcal[bag] @ git+https://github.com/sige0002/tiltcal.git'
tiltcal solve recording.mcap --image-topic /left/image_raw --image-topic /right/image_raw --out bag
```

See [bag formats and timing](../WORK.md) for the optional reader. The time origin for a bag is the first message on each selected image topic. Use [pair](stereo.md) on genuinely corresponding stills to obtain a fixed transform.

### Choose the projection

| Setting | When to try it | Output coefficients |
| --- | --- | --- |
| `adaptive` | Default when the lens is unknown | Chooses guided or FOV from matched pixels |
| `guided` | Pinhole or moderate radial distortion | fx, fy, cx, cy, k1, k2 |
| `fov` | Strong barrel distortion, DSO / FOV convention | fx, fy, cx, cy, omega |
| `fisheye` | Known equidistant or near-equidistant fisheye | fx, fy, cx, cy, k1, k2, k3, 0 |

The estimator assumes square pixels in the original stream. For a known full-frame stretch from 640 × 480 to 224 × 224, add `--native-size 640 480`. The output is expressed in the 224 × 224 pixels. Cropping and letterboxing require a different calculation. Use [reframe](preprocessing.md) with an original calibration when the crop or padding is known. An unknown crop cannot be undone from aspect ratio alone.

FOV uses the model's own focal parameters. Read `Camera.focal` for the derivative at the principal point. FOV omega cannot be copied to a radial coefficient. The explicit fisheye option estimates three angular coefficients and uses the OpenCV equidistant convention with a zero fourth term. Points at or behind the horizon are unsupported. Keep the image coordinates for the valid region and respect `review` even when the image center looks convincing.

An optional `--initial-focal-ratio` adds a fourth starting value for geometric reconstruction. For example, 600 pixels on an 800 × 600 stream gives 0.75. Use the native image before any full-frame stretch. For several sources the same ratio applies to all. It changes initialization only. See [the GPU prior experiment](../bench/indoor/SEED.md) before adding a dependency.

### Read the output

Open `run/report.html` locally. The same numbers are in `session.json` and `cam-01/result.json`. Each camera gets its own folder. Inspect rejected recordings alongside successful ones. For an eligible candidate the session may also include `candidate.yaml`. The FOV model has no direct ROS plumb-bob representation.

* **candidate** means the implemented checks produced no warning. Verify the lens independently.
* **review** means there is an estimate and one or more warnings. Check the image coverage, model, input mode and benchmarked failure cases.
* **insufficient** means the recording did not support a fit. Try different motion or a board.
* **error** indicates a bad input or operation. Inspect each camera in a multi-input session.

The sampling, matching, pose initialization and selection tests share information. Refit and quantization checks measure sensitivity. For example, clearing one grayscale bit can change feature associations. Identical sampled grayscale frames in two recordings are reported. A repeat comparison is withheld when they cover at least half the distinct samples of either recording. Copies can still pass undetected after transcoding.

The reported millimeter grid compares lens models on a plane at optical Z. A reference file is read after fitting and can be a TiltCal result, a ROS camera_info YAML or a [COLMAP](colmap.md) camera table with the same stored size. An internal refit grid of 7 mm could still disagree with a published reference by more than 10 mm. Entering a 10 mm limit cannot make it a guaranteed accuracy bound.

## Calibrate a camera that stays still

Move a flat target relative to the camera. Vary the angles and distances, put corners near each side and keep the entire board in view. The [printable board](https://sige0002.github.io/tiltcal/checker.html) uses ten columns and seven rows of squares, hence nine by six **inner** corners.

```sh
tiltcal target board.mp4 --grid 9 6 --out fixed
```

The first four fifths of the samples must contain at least nine different detected poses. Calibration and model selection use only this portion. The last fifth checks the result on other poses in the same recording. The report also shows an ordinary OpenCV fit. Use a separate recording to check for drift. A review result returns 2. An insufficient result has no lens for downstream use. See [evaluation and counterexamples](../bench/target/README.md). A [tilted textured plane](../LEGACY.md#calibrate-with-a-flat-target) can also work without a printed pattern.

## Verify on a new board capture

Keep the camera and image mode unchanged. Reserve this recording before selecting the lens. A stationary board and a moving camera are also fine. Give the measured pitch if reporting millimeters.

```sh
tiltcal verify run/cam-01/result.json fresh.mp4 --grid 9 6 --out proof
tiltcal verify run/cam-01/result.json fresh.mp4 --against cameras.bin \
  --grid 9 6 --square-mm 20 --budget-mm 2 --strict --preview --out paired
tiltcal points paired/checks.json --view 1 --uv 310 184 --uv 350 200
```

Here 20 mm is an example measurement. Without a pitch, output is in squares. A budget requires the pitch. The default 16 sampled views can be changed with `--frames`. A single still or a bag and `--image-topic` are accepted. `--preview` embeds grayscale images in both local files. Review them before sharing. Even without it, reports include filenames, pixel coordinates and image hashes.

Each pose uses alternating corners. The remaining corners measure disagreement on the board plane. The paired comparison uses only the views where both lenses produced a pose and shows coverage separately. Intrinsics stay fixed. Independent poses can absorb lens errors, and a raw homography can be better on one plane. Use a genuinely separate test if choosing the winner based on the report.

See [one policy pixel on a verified plane](pixels.md) to inspect lens disagreement and the effect of a one-pixel change after crop, resize and padding. Select a view to see the fitted axes. A click gives a command to map a pixel into this view’s board coordinates. This assumes the point actually lies on that plane. The output flags extrapolation beyond the polygon of fitted corners. A plain checkerboard provides no persistent identity for the origin across views. Recheck the axes. A robot needs an additional transform into its own frame.

The `verify` command returns 2 if no checks were possible or the primary lens exceeds the requested maximum. With `--strict` it also returns 2 for warnings or a reviewed primary lens. Invalid arguments and input failures can return 1. Inspect `checks.json` as well as the exit status.

## Use arrays and existing camera metadata

```python
import cv2 as cv
import numpy as np

from tiltcal import Camera, reframe, solve, verify_board


def inspect(rgb_frames, independent_board_frames):
    # uint8 [T,H,W,3] RGB, grayscale [T,H,W], or an iterator.
    result = solve(rgb_frames, frames=32, check_gray=True)
    if result["status"] != "candidate":
        return result, None
    check = verify_board(result, independent_board_frames, grid=(9, 6))
    return result, check


def camera_points(calibration, uv, depth_mm):
    # Use the same stored pixel coordinates and optical Z for each row.
    camera = Camera.read(calibration)
    rays = camera.rays(np.asarray(uv, dtype=float))
    return rays * np.asarray(depth_mm).reshape(-1, 1)


def rectify(frame, camera):
    mapping, valid, pinhole = camera.rectification()
    out = cv.remap(frame, mapping, None, cv.INTER_LINEAR)
    out[~valid] = 0
    return out, valid, pinhole


# Use the actual preprocessing rule. Black padding has no source ray.
view = reframe("run/cam-01/result.json", letterbox=(224, 224))
print(view.valid_roi)
print(view.rays([[112, 112]]))
```

For OpenCV color arrays set `color_order="bgr"`. Lists and arrays are sampled uniformly. An iterator provides its first requested frames, so sample it on a suitable clock. Named frames can be `(label, image)` tuples. For an existing calibration construct `Camera(K, D, (width, height))` or pass `model="equidistant"` for the four angular coefficients. A ROS camera_info file refers to its raw K and D here. Check separately if the image is already rectified.

`Camera.rays` returns Z = 1 directions. A depth camera that reports range along the ray needs **unit-length** directions instead. `Camera.project` maps positive-Z camera points to pixels. The integer coordinates (0, 0) denote the center of the upper-left pixel. An intrinsics-only result supplies neither depth nor the robot-to-camera transform.
