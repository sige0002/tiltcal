# Camera checks from RGB recordings

[Explore 82 bundle inputs](https://sige0002.github.io/tiltcal/bundle.html) · [Previous 57 inputs](https://sige0002.github.io/tiltcal/work.html) · [Read the benchmark](bench/work/README.md) · [Plane method](METHOD.md) · [日本語](README.ja.md)

Use `tiltcal work` to decide whether a recording contains enough evidence to investigate a calibration. Use the new `bundle` mode for moving wrists. The older pairwise `scene` mode remains the default for existing scripts. For a new calibration, record a deliberate sweep of a textured plane, then verify on independent data. If the camera already supplies validated intrinsics for exactly this image mode, keep them.

## One command per capture setup

Start with `python -m pip install "tiltcal[bag] @ git+https://github.com/sige0002/tiltcal.git"`. All commands run locally on CPU. Use an empty output folder each time.

```bash
tiltcal work demo --geometry bundle --frames 16 --out simulated
tiltcal work wrist.mp4 left.mp4 right.mp4 --geometry bundle --depth-mm 500 --budget-mm 10 --out session
tiltcal work wrist.mp4 --geometry bundle --check-gray --start 2 --duration 8 --out window
tiltcal work ./bag --geometry bundle --image-topic /wrist/image_raw --image-topic /side/image_raw --out topics
tiltcal work cover.mp4 --geometry plane --repeat second-take.mp4 --out repeat
tiltcal work photos --geometry auto --compare measured.yaml --depth-mm 700 --out comparison
```

* Each input gets its own camera model. Multiple paths can be videos or directories of stills. For ROS 1 or ROS 2 use **one bag** and repeat `--image-topic`. No transform, synchronization or hand–eye calibration is inferred.
* Use `--geometry bundle` for a moving, fixed-focus camera. It reconstructs a connected scene and refines shared intrinsics, poses and 3D points. The [bundle guide](BUNDLE.md) explains its assumptions, research and local refits. See [the benchmark](bench/bundle/README.md) before relying on a candidate. Add `--check-gray` to rerun a returned estimate after clearing the lowest bit of every pixel. A disagreement can revoke a candidate without altering its original parameters.
* For `bundle` and `scene`, move the camera sideways while varying pitch and yaw. Keep static texture at several depths visible. A moving arm seen from a fixed camera can be misleading. With stationary cameras, capture a tilted rigid target separately. Fill the view so the solver matches the target. Use `plane` explicitly for that recording.
* For `plane`, point the camera at one flat textured surface such as a book cover. Move the camera or the target, using varied angles in both directions. Its dimensions are irrelevant. The older `tiltcal cover.mp4` command still provides explicit parameter locks, crop/resize export and a photo-based viewer.
* `auto` tries a plane on strong homography support and otherwise uses the scene solver. It requires the initial scene motion checks. Its choice can be wrong on scenes dominated by a table or a distant wall.
* Use 8–80 frames (default 32), sampled uniformly across indices including endpoints. For longer videos use `--start` and `--duration` in nominal playback seconds. Video times depend on container FPS. In a bag each topic starts at its own first image header stamp. Stills sort by filename. Display rotations are ignored.
* Keep focus, zoom, lens, crop and image dimensions fixed throughout a recording. Disable digital stabilization. Fisheye, severe rolling shutter, telephoto and zoom videos are outside the intended operating range. Dynamic scenes with too little static detail can fail silently.
* `--repeat` compares two independent captures of the **same** lens setting and stored resolution. It has no way to verify physical lens identity. `--compare` accepts one ROS `camera_info` YAML in the input image coordinates with a supported OpenCV pinhole model. Both options compare fits after estimation. Use each on its own.
* The demo renders three textured layers and a static control with a moving patch. Its 528 px focal length is available for scoring after estimation. It exercises a favorable synthetic configuration.

## Decisions and output

Open `report.html` in a browser, or load `session.json` or a `cam-01/result.json` in the [online viewer](https://sige0002.github.io/tiltcal/bundle.html). Files stay in the browser. The report includes labels, frame names, timestamps if supplied and error messages. Inspect it before sharing. It embeds no video frames.

| Status | Meaning | Output |
| --- | --- | --- |
| `candidate` | Internal checks found no warning. Systematic error can still be large. | JSON and a provisional ROS `candidate.yaml` |
| `review` | An estimate exists but a check raised a warning. | JSON with intrinsics and reasons |
| `insufficient` | Too little usable evidence for a fit. | JSON with null parameters and capture guidance |
| `error` | File or options could not be processed. | Error record alongside other cameras |

A completed analysis exits 0, including reviews and refusals. Add `--strict` to exit 2 if any camera needs attention. Input or write errors exit 1 and command-line syntax errors exit 2. Status controls the YAML export even without `--strict`. Check JSON before using a result. This tool does not apply calibration to a robot.

```python
from tiltcal import analyze, analyze_many, save_session

one = analyze("cover.mp4", geometry="plane", depth_mm=600)
print(one["status"], one["params"], one["guidance"])
batch = analyze_many(
    {"wrist": "a.mp4", "side": "b.mp4"}, geometry="bundle", check_gray=True, budget_mm=10
)
save_session(batch, "run")
```

`analyze` also accepts an iterable of `(label, uint8_grayscale_array)` pairs. Supply already sampled images in acquisition order. Only the first `frames` are consumed. For `bundle` with `check_gray=True` the iterator is copied into memory once. The automatic `scene` probe only runs with file-backed inputs.

## Reading the numbers

`params` is `[fx, fy, cx, cy, k1, k2]`. The first four values use original image pixels, with integer pixel centers. Radial distortion follows OpenCV's normalized-coordinate polynomial. The output has zero skew and zero tangential coefficients. Automatic selection compares assumptions within this family only.

For a pixel `u` let `r(u)` be the inverse-distorted ray with third coordinate one. At an **assumed optical depth** `Z` the XY shift between estimates is `Z × ‖r₁(u) − r₂(u)‖₂`. This uses the camera coordinate frame and an exact Z. It excludes camera pose errors, depth noise, hand–eye errors and robot positioning. A 9 × 7 grid samples the central 80% of **each axis**. Corners get a separate inversion check. Neither the grid nor its largest value bounds errors between sampled points.

| Viewer | Comparison at each sampled pixel |
| --- | --- |
| Refits | Largest change from the full fit when groups of views are dropped |
| Models | Largest shift between the winning model and near-tied alternatives trained on the same tracks |
| Tracks | Winner with reserved matches added back versus the original training fit |
| Gray levels | Full fit versus a rerun after clearing the lowest gray bit. Automatic for file-backed scene candidates and optional for bundle estimates |
| Repeat | Two recordings supplied with `--repeat` |
| Reference | Difference from the supplied camera model, simulated parameters or a benchmark reference |

The report shows median, 90th percentile and maximum over the 63 values for each comparison. An unavailable comparison is left blank. `--budget-mm` flags any available grid whose maximum exceeds the given value. Missing refits also trigger a warning. A rerun can add its own warnings. Browser controls preview different depths and budgets without changing exports.

These are **sensitivity tests**. They provide neither a confidence interval nor an accuracy guarantee. All refits can share the same wrong center or lens model. In our [Freiburg 3 sitting trial](bench/work/release.csv) the 10 mm budget allowed a candidate, yet reference disagreement reached 11.54 mm. The 57-input viewer adds independent scores after the runs and preserves the original decisions. A CLI comparison with `--compare` and a budget includes that reference in the decision.

## How the scene and plane estimators work

1. Reduce the long edge to at most 960 pixels for feature extraction. Keep native image coordinates for fitting. Videos and still-image folders use color decoding followed by the same OpenCV gray conversion. File-backed scene candidates also undergo the one-bit perturbation above. The solver retains the original parameters regardless of that outcome.
2. Scene mode matches RootSIFT features across several frame gaps and discounts stationary background, low motion and poorly distributed matches. MAGSAC filters fundamental matrices and measures homography support. Keep up to 36 pairs, favoring coverage and motion across the clip. Motion of a dominant rigid foreground can still look like camera motion.
3. Initialize focal length from the two nonzero singular values of the essential matrix and fixed alternative seeds. Choose the shorter rotation branch for initialization. Fit a common K with per-pair rotations and unit translation directions using a robust Sampson objective, an approximate Jacobian with the normalization held fixed, and a damped Schur solve. Check support for positive depth up to translation sign. Poses are independent between pairs. There is no global reconstruction, scale estimate or loop closure. Search bounds include focal lengths between 0.22 and 3.5 times the long image edge and a principal point up to 0.28 long edges from center. A camera outside these limits may still produce a plausible-looking interior solution.
4. For plane mode use the [shared plane model](METHOD.md). In `auto`, try that branch when median pairwise homography support exceeds 75%. Require at least 60% frame participation and transfer median and 90th percentile below 1.25 and 3 pixels at the processing scale. Otherwise keep the scene branch.
5. Reserve roughly a quarter of the already filtered matches by connected components of shared rounded pixel locations. Compare eight scene models or six plane models. Vary fixed or free center, one or two radial terms or pinhole, and selected free-aspect variants. Minimize mean `log(1 + (error / 0.7 px)²)` plus 0.012 per additional camera parameter. Refit the winner on all tracks. Treat scores within 0.03 as near ties. Feature discovery and RANSAC precede splitting, so this ranks related fits within one recording.
6. In scene mode delete each consecutive quarter of sampled frames, removing pairs touching those frames. Skip unchanged, duplicate or underpopulated subsets. In plane mode delete interleaved groups of auxiliary views while retaining the anchor. Use the selected lens model for every refit. Weak rotation, sparse coverage, inconsistent geometry and large shifts can trigger review. A 4 × 3 support map and observed tilt energy suggest the next region and weaker axis. These suggestions are heuristics.

## Prior work and scope

[COLMAP](https://colmap.github.io/faq.html) provides shared-camera structure from motion. [Kocur et al.](https://arxiv.org/abs/2311.16304) study focal self-calibration from fundamental matrices. [DroidCalib](https://github.com/boschresearch/DroidCalib) and [CalibAnyView](https://arxiv.org/abs/2605.14615) offer other approaches for ordinary imagery. For deeper treatment of uncertainty and pose planning see [Hagemann et al.](https://arxiv.org/abs/2107.13484), [mrcal](https://mrcal.secretsauce.net/uncertainty.html) and [Calibration Wizard](https://github.com/pengsongyou/CalibrationWizard).

TiltCal combines a small CPU estimator with workflow checks. We ran [comparisons](bench/work/COLMAP.md) against COLMAP, the previous plane method and family-specific shortcuts. We have no head-to-head evidence against the other systems listed here and make no state-of-the-art claim.
