# Reproduce the camera comparison

Use the [results guide](README.md) for model choices and limitations. All paths below start in the TiltCal checkout. The [release](release/) has camera parameters and validation data. It contains no recordings, trained networks or executables.

## Recompute scores without fetching images

Install the package in a clean Python environment. The image runs used Python 3.12.12, NumPy 2.6.0, SciPy 1.18.1 and opencv-python-headless 4.13.0.92 on Linux ARM64. Benchmark scripts import each other locally. Run them from the repository root, leaving their filenames intact.

```sh
python -m pip install -e '.[test,bag]' 'numpy==2.6.0' 'scipy==1.18.1'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c bench/indoor/release.sha256
python bench/indoor/release.py
python bench/indoor/regions.py
python bench/indoor/explorer.py
python bench/indoor/check_counts.py
```

Open `docs/compare.html` locally. It includes the numbers for the two maps and makes no remote calls for scoring. Compare numeric outputs with tolerances, since numerical libraries can differ. The [optional browser test](browser.py) compares the displayed counts and paired outcomes to every row in [regions.csv](release/regions.csv), exercises invalid inputs, and opens a direct link. It needs Playwright and a Chromium installation.

```sh
python -m pip install playwright
python -m playwright install chromium
python bench/indoor/browser.py
```

The older [fits](fits.csv) cover the first 146 uses. `python bench/indoor/score.py` recomputes those original tables. The release retains those parameters for its historical columns and appends newer controls. Use the release directory for the current evaluation.

## Prepare the images

Review the [ETH3D](https://eth3d.ethz.ch/slam_datasets), [TUM MonoVO](https://cvg.cit.tum.de/data/datasets/mono-dataset), [TUM VI](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset), [TUM RGB-D](../work/tum/EXTRA.md), [EuRoC](../work/euroc/README.md#data-terms) and [DROID](../work/DROID_EXTRA.md) terms first. Some data have noncommercial conditions. The project license covers the project code. The commands below download data from upstream. Expect many gigabytes of traffic and storage for a full run. For the main comparison, you can prepare just ETH3D test, use `--groups ch` on the applicable runs and write to a new output folder.

```sh
python -m pip install requests
data="$(mktemp -d)"
python bench/indoor/prepare.py "$data/ath"
python bench/indoor/prepare.py "$data/ch" --challenge
python bench/indoor/mono.py "$data/mono"
python bench/indoor/mono.py "$data/even" --even
python bench/indoor/vi.py "$data/vi" --download
python bench/indoor/vi.py "$data/later" --rooms room4 room5 room6 --download
python bench/work/droid_extra.py prepare --root "$data/droid"
python bench/work/droid_extra.py references --root "$data/droid"
python bench/work/tum/prepare_tum.py "$data/tum" --download --extra
python bench/work/euroc/prepare_euroc.py "$data/euroc" --download
```

ETH3D and MonoVO use HTTP range requests by default and accept `--local` for previously downloaded archives. Consult [prepare.py](prepare.py), [mono.py](mono.py) and [vi.py](vi.py) for paths and sampling details. The group directories contain `inputs/<sequence>/*.png` with 32 sorted images. The estimators only receive these images. The release collector checks the PNG byte digests against the earlier reference table where available. For the added splits, compare the newly collected [references.csv](release/references.csv) against the checked-in one, including the digests. The [additional fingerprints](optional.sha256) cover six TUM VI archives and the two GeoCalib checkpoints by basename.

## Recompute estimates

Use the CPU incremental mapper from [COLMAP 4.2.1](https://github.com/colmap/colmap/tree/4.2.1). Specify an absolute executable path. All CPU reconstruction processes use one thread per worker for the configured image and algebra routines. Use fewer concurrent workers on smaller machines. Outputs that already exist can be reused, so use a fresh data folder for changed settings. A program error or timeout is an incomplete run. Only a completed estimator that returned no camera counts as a missing estimate.

```sh
colmap="$(command -v colmap)"
python bench/indoor/run.py "$data" release --jobs 3
python bench/indoor/run.py "$data" angular --jobs 3
python bench/indoor/run.py "$data" wide --colmap "$colmap" --jobs 3
python bench/indoor/run.py "$data" stress --colmap "$colmap" --jobs 3
python bench/indoor/release.py --root "$data" --add extra angular stress --out "$data/results"
python bench/indoor/boards.py "$data/boards" --download --results "$data/results"
python bench/indoor/regions.py --root "$data/results"
python bench/indoor/explorer.py --root "$data/results" --out "$data/compare.html"
```

For a smaller check, select a group at each step, skip stages without a corresponding model and include the required controls for that group. For example, with the 35 ETH3D test inputs already prepared, run

```sh
python bench/indoor/run.py "$data" release --groups ch
python bench/indoor/run.py "$data" stress --groups ch --colmap "$colmap"
python bench/indoor/release.py --root "$data" --groups ch --add stress --out "$data/test"
```

This retains the earlier COLMAP controls from [fits.csv](fits.csv). To rerun those controls too, see [historical columns](#historical-columns). The independent board script uses OpenCV color decoding and then grayscale conversion to match the CLI. Use `--legacy-gray` for the earlier direct grayscale PNG decoding.

To rebuild the two public HTML examples without bundling source images, follow the [target instructions](../target/README.md#reproduce-from-the-repository-root) for the OpenCV folders. Use the raw TUM board archive from the preceding step. The verification report uses the released adaptive and OPEN_BA cameras from `freiburg1_xyz` on the same 65 separate images. The stereo report refits both lenses. All report numbers are embedded, including corner coordinates.

```sh
python bench/indoor/examples.py "$data/boards" "$work/opencv" --out "$data/examples"
```

## Optional GPU comparisons

Keep the external research code and pretrained weights in separate folders. Follow their licenses. We used PyTorch 2.10.0+cu130, torchvision 0.25.0, Kornia 0.10.0, NumPy 2.5.5, Pillow 13.0.0 and OpenCV 4.13.0.92 for inference. This environment is separate from the CPU solver. The two scripts read exactly 32 frames per input. Hardware, floating point, parallel kernels and library revisions may affect the results.

* Use [AnyCalib at 027a8497](https://github.com/javrtg/AnyCalib/tree/027a8497d893f4b2596f23d6324c05e4b81064ed), the authors' [v1.0.0 checkpoints](https://github.com/javrtg/AnyCalib/releases/tag/v1.0.0) and the names and hashes in [networks.py](networks.py). Point `ANY` at the checkout and `weights` at the folder with the three checkpoint files.
* Use [GeoCalib at 1dedb29f](https://github.com/cvg/GeoCalib/tree/1dedb29f94fc11b896c5f572005978aeebccd67f). Point `GEO` at the checkout. The upstream loader uses the torch cache. We used shared intrinsics across the 32 frames. The scripts set the model family for each data source before seeing the reference errors.

```sh
export PYTORCH_ALLOC_CONF=backend:cudaMallocAsync
PYTHONPATH="$ANY" python bench/indoor/learned.py "$data" "$weights/anycalib_gen.pt" --groups ath ch even mono euroc tum droid --batch 2
PYTHONPATH="$ANY" python bench/indoor/learned.py "$data" "$weights/anycalib_gen.pt" --groups vi later --batch 4
PYTHONPATH="$ANY" python bench/indoor/learned.py "$data" "$weights/anycalib_gen.pt" --variant ucm-gen --groups even mono --batch 4
PYTHONPATH="$ANY" python bench/indoor/learned.py "$data" "$weights/anycalib_dist.pt" --variant ucm-dist --groups even mono --batch 4
PYTHONPATH="$ANY" python bench/indoor/learned.py "$data" "$weights/anycalib_pinhole.pt" --variant pinhole --groups ch droid ath --batch 4
TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 PYTHONPATH="$GEO" python bench/indoor/shared.py "$data"
```

Return to the CPU environment. The extra-start study reads the per-frame GPU predictions. Run the stages from the preceding section first, including all adaptive results. The default collection includes all additional methods.

```sh
python bench/indoor/seed.py "$data" --jobs 3
python bench/indoor/release.py --root "$data" --out "$data/all"
python bench/indoor/boards.py "$data/boards" --results "$data/all"
python bench/indoor/regions.py --root "$data/all"
python bench/indoor/explorer.py --root "$data/all" --out "$data/all.html"
```

## Historical columns

The archive preserves the settings at four stages of development. These are local experiment records with fixed source hashes. They are not externally registered studies.

| Checkout | Manifest to verify **at that checkout** | Change |
| --- | --- | --- |
| [ca34d6b](https://github.com/sige0002/tiltcal/tree/ca34d6bb122429f44e1307d65d2dae7be0522705) | `bench/work/frozen.sha256`, `bench/bundle/release.sha256` | 0.3 and its legacy controls |
| [234d21c](https://github.com/sige0002/tiltcal/tree/234d21c1e1e7e09ccf950563e8b16c96dbbc3853) | `bench/indoor/frozen.sha256` | Guided reconstruction |
| [31983d4](https://github.com/sige0002/tiltcal/tree/31983d4c1d0883cd0c374e0392fe05001b290bdf) | `bench/indoor/offset.sha256` | Weaker center prior |
| [af52535](https://github.com/sige0002/tiltcal/tree/af52535c95ee9c34941d79fe06f60475d2aed64b) | `bench/indoor/adaptive.sha256` | Adaptive model choice |
| [e35c248](https://github.com/sige0002/tiltcal/tree/e35c2486aaf7d28215303aa3701502b0bd773c20) | `bench/indoor/angle.sha256` | Fisheye follow-up |

```sh
git worktree add --detach "$data/v1" 234d21c
git worktree add --detach "$data/v2" 31983d4
python bench/indoor/run.py "$data" history --first "$data/v1" --second "$data/v2" --jobs 3
python bench/indoor/run.py "$data" controls --colmap "$colmap" --jobs 3
python bench/indoor/collect.py "$data" "$data/older"
python bench/indoor/score.py "$data/older"
python bench/indoor/boards.py "$data/boards" --legacy-gray --results "$data/older"
```

Compare those outputs with the CSV files one level above the release folder. The collector imports the archived DROID, TUM and EuRoC baseline parameters from the [earlier bundle comparison](../bundle/README.md). The current release script uses the checked-in historical fits and references, never the `older` folder. Controls were expanded after early runs, including explicit fisheye starting parameters. See [control settings](README.md#controls) and the [full runner](run.py).
