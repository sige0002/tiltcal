# Check a COLMAP camera on a new recording

Use the `cameras.bin` or `cameras.txt` from a sparse reconstruction directly. TiltCal reads the stored intrinsics locally. The reader needs no COLMAP installation, project database, poses or source photos.

## One camera in the file

Keep the same image dimensions, stored orientation, focus, zoom, crop and distortion processing as the pictures used by COLMAP. Record a flat chessboard at several angles and distances. Use a fresh recording because the camera table contains no calibration frame history.

```sh
tiltcal verify cameras.bin board.mp4 --grid 9 6 --out check
```

Count **inner corners**, so a board with 10 × 7 squares uses `--grid 9 6`. The command fits each board pose using one parity of the corners. It projects the remaining corners onto that plane and measures their distance from the expected intersections. Open `check/report.html`. The unit is a square side. Add `--square-mm 24` if adjacent corners are 24 mm apart. A point that misses by 0.03 square then misses by 0.72 mm.

To compare another lens, use the same detections and look at the paired results in `checks.json`.

```sh
tiltcal verify cameras.txt board.mp4 --grid 9 6 --against lens/result.json --out paired
```

`Camera.read` recognizes a single camera by the filename `cameras.bin` or `cameras.txt`. Supply one explicit file even if both are present.

```python
from tiltcal import Camera

lens = Camera.read("sparse/0/cameras.bin")
print(lens.size, lens.model)
print(lens.K, lens.distortion)
```

## More than one camera

Use the integer `CAMERA_ID` from the reconstruction. IDs can have gaps. The [COLMAP output format](https://colmap.github.io/format.html) describes how each image references its camera. Confirm which camera produced each check recording. TiltCal refuses to pick one automatically when there are several.

```python
from tiltcal import read_colmap, verify_board

for camera_id, clip in [(7, "left.mp4"), (42, "right.mp4")]:
    lens = read_colmap("sparse/0/cameras.bin", camera_id=camera_id)
    report = verify_board(lens, clip, grid=(9, 6))
    print(camera_id, report["usable"], report["error"], report["warnings"])
```

Each camera is checked separately. This leaves the rig transform, camera timing and any robot-to-camera calibration unchecked. A low error on a plane can still hide an inaccurate focal length if the fitted distance compensates for it.

## Supported projections

[COLMAP camera models](https://colmap.github.io/cameras.html) use `(0.5, 0.5)` for the first pixel center. TiltCal uses `(0, 0)`. The reader subtracts 0.5 from each principal point coordinate once, leaving the dimensions, focal parameters and distortion unchanged. For example, `(320, 240)` becomes `(319.5, 239.5)`. Pass integer-center observations directly to `Camera.rays`. If you import a separate set of COLMAP image observations, subtract 0.5 from both coordinates of each of those points too.

| COLMAP model | TiltCal family | Coefficients |
|---|---|---|
| `SIMPLE_PINHOLE`, `PINHOLE` | `plumb_bob` | All zero |
| `SIMPLE_RADIAL`, `RADIAL` | `plumb_bob` | `k1` or `k1 k2` |
| `OPENCV` | `plumb_bob` | `k1 k2 p1 p2` |
| `FULL_OPENCV` | `rational_polynomial` | `k1 k2 p1 p2 k3 k4 k5 k6` |
| `FOV` | `fov` | `omega` |
| `SIMPLE_FISHEYE`, `FISHEYE` | `equidistant` | All zero |
| `SIMPLE_RADIAL_FISHEYE`, `RADIAL_FISHEYE` | `equidistant` | `k1` or `k1 k2` |
| `OPENCV_FISHEYE` | `equidistant` | `k1 k2 k3 k4` |

A shared focal length sets both axes. Absent coefficients are zero-filled to five values for `plumb_bob` and four for `equidistant`. The `FOV` matrix retains COLMAP's scale parameters. `lens.focal` reports the local scale at the principal point, which can differ for this model. Rays must lie on a valid forward-facing branch of the projection.

The reader can locate another record past `THIN_PRISM_FISHEYE`, `RAD_TAN_THIN_PRISM_FISHEYE`, `SIMPLE_DIVISION`, `DIVISION`, `EUCM`, `EQUIRECTANGULAR` and `SKEWED_PINHOLE`. Selecting one of these models raises an error. A model name or ID outside the known table rejects the entire file. A binary record carries no separate length for its parameters.

The reader checks the whole file, even when it finds the requested camera first. It rejects duplicate IDs, invalid dimensions, nonfinite parameters, truncated binary records, extra binary bytes and inconsistent text counts when the official count header is present. Limits are 16 MiB per regular file, 16 KiB per text line, 65,536 cameras, IDs from 0 through 4,294,967,294 and positive dimensions below 2³¹. Valid-looking numbers can still be wrong. The camera table supplies no checksum or evidence that a lens fits a particular recording.

## Compatibility measurements

**Official writer and projections.** The optional [interoperability test](../tests/test_colmap.py) gives COLMAP 4.2.1 a text table of 18 synthetic cameras with nonconsecutive IDs. Its `model_converter` writes a real binary table, then converts it back to text. All 12 supported models produced identical parameter arrays from text and binary. The test evaluates a 15 × 11 grid of forward-facing rays per model against the corresponding [COLMAP C++ projection routines](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/sensor/models.h). Across 1,980 projections the maximum Euclidean difference after the origin change was **1.28 × 10⁻¹³ px or less** on Linux ARM64. Ignoring the origin change would leave about 0.7071 px per point. This tests file interpretation and projection conventions on those inputs. It cannot establish real lens accuracy or numerical agreement at singularities.

**Real reconstruction.** We ran the [single-camera benchmark](../bench/work/colmap_control.py) on 32 frames from [TUM RGB-D](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/), `freiburg1_room`. COLMAP 4.2.1 registered five frames using `SIMPLE_RADIAL`. We passed that reconstruction's own `cameras.bin` directly to the following check on the separate, [unrectified Freiburg 1 RGB calibration images](../bench/target/README.md#reproduce-from-the-repository-root).

```sh
tiltcal verify sparse/0/cameras.bin fr1-board/ --grid 8 6 --frames 65 --out check-fr1
```

All 65 views were usable. On 1,560 reserved corners, median, p95 and maximum were **0.0165239, 0.0391000 and 0.0926862** square lengths. These agree to seven decimal places with the benchmark's separate parameter reader. The benchmark uses the same board scoring routine. This is one device and one reconstruction.

To rerun the native interoperability test, install the project's test dependencies and point to a COLMAP 4.2.1 prefix containing `bin/colmap` and `include/colmap`. The C++20 compiler must also find the development headers for Boost, Eigen and Ceres. No images or GPU are required. The ordinary tests include reference projections for all 12 supported models without invoking COLMAP.

```sh
TILTCAL_COLMAP_PREFIX="$prefix" python -m pytest -q -s tests/test_colmap.py
```

The parser follows COLMAP's [binary layout](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/scene/reconstruction_io_binary.cc), [text writer](https://github.com/colmap/colmap/blob/4.2.1/src/colmap/scene/reconstruction_io_text.cc) and [model ID registry](https://github.com/colmap/colmap/blob/3efac2478a5158fc6fe53c5eac5ad63d04e81ba0/src/colmap/sensor/models/base.h).

## 日本語

校正済みの COLMAP モデルから `cameras.bin` または `cameras.txt` を直接指定できます。カメラが 1 台なら `tiltcal verify cameras.bin board.mp4 --grid 9 6 --out check` で別撮影の盤上のずれを確認できます。`--grid` は内側の交点数です。1 マスの実測値が分かれば `--square-mm` で mm 表示に切り替えられます。

複数台が入ったファイルでは `read_colmap("cameras.bin", camera_id=7)` のように元のカメラ ID を指定します。画像 ID や行番号を指定すると別のカメラを選ぶおそれがあります。主点は最初の画素中心を整数座標とする規約に合わせ、両軸で 0.5 px を自動的に引きます。カメラ表に推定元画像の履歴はありません。撮影時と同じ焦点、ズーム、切り出し、解像度、歪み補正条件で、新たに盤を撮影してください。これで確認できるのは各カメラから見た盤上の位置ずれです。カメラ間の変換やロボット座標系への変換は別途検証が必要です。
