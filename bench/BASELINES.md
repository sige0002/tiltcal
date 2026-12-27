# Reproduce the camera controls

[DATA.md](DATA.md) describes the 12 images shared by each method. Run the commands below from the directory containing `prepare.py`. Keep the resulting data, upstream source, model files and builds in an untracked working directory. These optional controls have separate dependencies from the estimator.

## Reading the CSVs

- [controls.csv](controls.csv) includes estimates in original image pixels. `f_px` is the mean of the two focal entries. Both controls use a centered principal point. Their principal point columns describe fixed assumptions. A pinhole lens fixes both radial terms to zero.
- [geocalib_rows.csv](geocalib_rows.csv) gives one row per frame. A shared estimate repeats across all 12 rows. The independent control uses the component-wise median across 12 separate camera fits in one batch.
- [three_view_rows.csv](three_view_rows.csv) gives all 220 unordered triples per sequence. In the summary, `attempted` counts triples with at least ten cycle-consistent tracks. `estimated` counts positive finite focal estimates supported by at least four inliers. The summary reports their unweighted median. An empty focal value indicates no estimate.
- `seconds_12` is one elapsed CPU-run wall time, repeated within each run. GeoCalib measures the full `calibrate` call, excluding model loading, decoding and external resizing. PoseLib-hf includes image resizing, feature matching and the loop over 220 triples, excluding decoding. The runs used four threads each on a shared ARM64 Linux host with Cortex-X925 and Cortex-A725 cores. Other jobs ran concurrently. The original GeoCalib processes disabled transparent huge pages locally. Thread placement, load, and timing boundaries varied. These measurements support no speed ranking.

### What the comparison measures

[GeoCalib, Veicht et al., ECCV 2024](https://arxiv.org/abs/2409.06704) uses learned perspective fields. The [official extractor](https://github.com/cvg/GeoCalib/blob/1dedb29f94fc11b896c5f572005978aeebccd67f/geocalib/extractor.py) accepts arbitrary scenes and single images. A close-up book offers few contextual cues. This benchmark targets that particular use case. It cannot establish general indoor or outdoor accuracy.

For HomoTT Book, compare the shared `simple_radial` model with its released `distorted` checkpoint first. Report both shared and independent results for both checkpoints. For the rectified TUM sequences use `pinhole`. The scripts pass no intrinsics priors. The [decoder](https://github.com/cvg/GeoCalib/blob/1dedb29f94fc11b896c5f572005978aeebccd67f/geocalib/modules.py#L132) samples random bases even in evaluation. Each mode resets the PyTorch seed to 2026. Different software or hardware can affect the estimates. The independent `simple_radial` run for `SamsungFront` reached GeoCalib’s iteration limit. We kept all returned values in its median. The `estimated` column counts finite outputs and does not certify convergence.

[Ding et al., CVPR 2025](https://arxiv.org/abs/2501.07499) is a direct geometric comparison. We call the authors' [PoseLib-hf](https://github.com/kocurvik/Poselib-hf/tree/ec341efd7a7a3c145b9e8d287f968811c133ffe7) solver with the [Case I homography and P3P settings](https://github.com/kocurvik/hf/blob/7050477177f2d500725252caeed38e2440efad77/eval_f.py#L213-L270). Their paper uses SuperPoint and LightGlue. The HomoTT Book archive includes a Case I triplet list without the corresponding Case I HDF5 matches. Our adaptation extracts RootSIFT descriptors, retains mutual ratio matches below 0.8, and requires cycle consistency over all three pairs. It processes each three-view combination once in increasing filename order, with a centered principal point. Triple aggregation is our way of producing one value for the 12-view task. The scores here belong to this adaptation.

For both controls the long edge is capped at 1120 pixels with OpenCV area resampling. GeoCalib then applies its own short-edge resize and crop. Its camera output is rescaled by axis. PoseLib's single focal length is divided by the long-edge scale. The qualitative Video1 run uses native input.

## Environment

The recorded versions below used CPython 3.12.12, GCC 13 and CMake 3.28.3. The PoseLib build requires a C++17 compiler and Eigen 3.4 development headers. Set `Eigen3_DIR` when using a private Eigen installation.

```sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install numpy==2.5.5 opencv-python-headless==4.13.0.92 \
    torch==2.15.0 torchvision==0.29.2 kornia==0.10.0 matplotlib==3.11.2 \
    pybind11==2.13.6 ninja==1.13.2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p cache/control/geo cache/control/three
python prepare.py --split all --output cache
```

### GeoCalib

Download the pinned source and CPU-loadable weights from the original publisher. The unmodified weights are © 2024 ETH Zurich, [CC BY 4.0](https://github.com/cvg/GeoCalib/blob/1dedb29f94fc11b896c5f572005978aeebccd67f/LICENSE-WEIGHTS). The script verifies the checkpoint digests before loading with PyTorch's weights-only mode.

```sh
rev=1dedb29f94fc11b896c5f572005978aeebccd67f
curl -fsSL "https://codeload.github.com/cvg/GeoCalib/zip/$rev" -o cache/geo.zip
echo '8d1d32af3782b95a3f8215b8214159728d4e7ef4b1bfe2943d6ad785d15be08a  cache/geo.zip' | sha256sum --check
unzip -q cache/geo.zip "GeoCalib-$rev/geocalib/*" -d cache
export PYTHONPATH="$PWD/cache/GeoCalib-$rev"
for w in pinhole distorted
do
    curl -fsSL "https://github.com/cvg/GeoCalib/releases/download/v1.0/geocalib-$w.tar" -o "cache/$w.tar"
done
for dir in cache/HomoTT12/*
do
    test -d "$dir" || continue
    name=$(basename "$dir")
    python geocalib_control.py "$dir" --label "$name" --weights cache/pinhole.tar \
        > "cache/control/geo/$name-pinhole.csv"
    python geocalib_control.py "$dir" --label "$name" --weights cache/distorted.tar \
        --variant simple_radial > "cache/control/geo/$name-simple_radial.csv"
done
for name in far near_withloop
do
    python geocalib_control.py "cache/${name}12" --label "$name" --weights cache/pinhole.tar \
        > "cache/control/geo/$name-pinhole.csv"
done
python geocalib_control.py cache/Video1.mp4 --label Video1 --long-edge 0 \
    --weights cache/pinhole.tar > cache/control/geo/Video1-pinhole.csv
python geocalib_control.py cache/Video1.mp4 --label Video1 --long-edge 0 \
    --weights cache/distorted.tar --variant simple_radial > cache/control/geo/Video1-simple_radial.csv
```

### Three-view geometric control

The following Linux build uses the installed pybind11 package, disables warnings-as-errors and skips optional linker optimizations. The solver source is unchanged.

```sh
rev=ec341efd7a7a3c145b9e8d287f968811c133ffe7
curl -fsSL "https://codeload.github.com/kocurvik/PoseLib-hf/zip/$rev" -o cache/pose.zip
echo '5ac580a042fab7c149811fed4dcc8a7ed8309db128428ee99fdfa96175ee0ea3  cache/pose.zip' | sha256sum --check
unzip -q cache/pose.zip -d cache
src="cache/Poselib-hf-$rev"
sed -i 's/-Werror//g' "$src/CMakeLists.txt" "$src/pybind/CMakeLists.txt"
sed -i 's/add_subdirectory(pybind11)/find_package(pybind11 CONFIG REQUIRED)/' "$src/pybind/CMakeLists.txt"
sed -i 's/pyposelib MODULE pyposelib.cc/pyposelib MODULE NO_EXTRAS pyposelib.cc/' "$src/pybind/CMakeLists.txt"
cmake -S "$src" -B cache/build -G Ninja -DPYTHON_PACKAGE=ON \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" -DPython_EXECUTABLE="$(command -v python)" \
    -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG"
cmake --build cache/build --parallel 4
export PYTHONPATH="$PWD/cache/build/pybind"
for dir in cache/HomoTT12/*
do
    test -d "$dir" || continue
    name=$(basename "$dir")
    python three_view_control.py "$dir" > "cache/control/three/$name.csv"
done
for name in far near_withloop
do
    python three_view_control.py "cache/${name}12" --label "$name" > "cache/control/three/$name.csv"
done
python control_summary.py --geo cache/control/geo/*.csv --three cache/control/three/*.csv \
    > cache/control/controls.csv
```

### Verify the checked-in summary

This only requires the Python standard library.

```sh
python control_summary.py --geo geocalib_rows.csv --three three_view_rows.csv > recomputed.csv
diff -u controls.csv recomputed.csv
```
