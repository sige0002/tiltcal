"""Interoperability and failure cases for COLMAP camera tables."""

import json
import os
import struct
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from tiltcal import Camera, read_colmap
from tiltcal.cli import main

# Synthetic records, in model ID order. IDs are deliberately out of order.
TABLE = """\
7 SIMPLE_PINHOLE 640 480 500 320 240
42 PINHOLE 640 480 500 510 320 240
11 SIMPLE_RADIAL 640 480 500 320 240 -0.12
19 RADIAL 640 480 500 320 240 -0.12 0.01
36 OPENCV 640 480 500 510 320 240 -0.12 0.01 0.002 -0.004
86 OPENCV_FISHEYE 640 480 500 510 320 240 -0.12 0.01 0.002 -0.004
98 FULL_OPENCV 640 480 500 510 320 240 -0.12 0.01 0.002 -0.004 0.003 -0.006 0.004 -0.001
234 FOV 640 480 500 510 320 240 0.82
10 SIMPLE_RADIAL_FISHEYE 640 480 500 320 240 -0.12
14 RADIAL_FISHEYE 640 480 500 320 240 -0.12 0.01
940 THIN_PRISM_FISHEYE 640 480 500 510 320 240 0 0 0 0 0 0 0 0
942 RAD_TAN_THIN_PRISM_FISHEYE 640 480 500 510 320 240 0 0 0 0 0 0 0 0 0 0 0 0
978 SIMPLE_DIVISION 640 480 500 320 240 0
971 DIVISION 640 480 500 510 320 240 0
29 SIMPLE_FISHEYE 640 480 500 320 240
39 FISHEYE 640 480 500 510 320 240
931 EUCM 640 480 500 510 320 240 0.3 0.12
990 EQUIRECTANGULAR 640 320 640 320
"""
# Reference ImgFromCam output in COLMAP pixel coordinates at (0.476, 0.36, 1).
# See test_native_colmap for the opt-in COLMAP 4.2.1 writer and projection check.
PROJECTIONS = {
    7: ("SimplePinhole", 558.0, 420.0),
    42: ("Pinhole", 558.0, 423.6),
    11: ("SimpleRadial", 547.82761344000005, 412.3065984),
    19: ("Radial", 548.12954343628292, 412.53494881735679),
    36: ("OpenCV", 546.85360743628291, 415.91418251370391),
    86: ("OpenCVFisheye", 527.30530764776017, 399.92123732827213),
    98: ("FullOpenCV", 547.26863494218878, 416.23434658968847),
    234: ("FOV", 552.73719715234529, 419.54012351752345),
    10: ("SimpleRadialFisheye", 527.12106730580786, 396.64618535733371),
    14: ("RadialFisheye", 527.30092357946887, 396.78221111052267),
    29: ("SimpleFisheye", 534.57584081348705, 402.28424935473805),
    39: ("Fisheye", 534.57584081348705, 405.52993434183281),
}


def binary(text):
    records = text.splitlines()
    data = struct.pack("<Q", len(records))
    for model, line in enumerate(records):
        i, _, w, h, *d = line.split()
        data += struct.pack("<IiQQ", int(i), model, int(w), int(h))
        data += struct.pack(f"<{len(d)}d", *map(float, d))
    return data


@pytest.mark.parametrize("kind", ["bin", "txt"])
def test_mixed_camera_ids_and_native_projections(tmp_path, kind):
    path = tmp_path / f"cameras.{kind}"
    text = TABLE + "400 SKEWED_PINHOLE 640 480 500 510 320 240 0.2\n"
    if kind == "bin":
        path.write_bytes(binary(text))
    else:
        path.write_text(
            "\ufeff # Example\r\n# Number of cameras: 19\r\n\r\n" + text, encoding="utf-8"
        )
    with pytest.raises(ValueError, match="camera_id=.*7, 42"):
        Camera.read(path)
    with pytest.raises(ValueError, match="Unknown COLMAP camera_id"):
        read_colmap(path, camera_id=100)
    for i in (940, 942, 978, 971, 931, 990, 400):
        with pytest.raises(ValueError, match="Unsupported COLMAP"):
            read_colmap(path, camera_id=i)
    for i, (_, x, y) in PROJECTIONS.items():
        lens = read_colmap(path, camera_id=i)
        assert lens.size == (640, 480)
        xyz = np.array([[0, 0, 1], [0.476, 0.36, 1]])
        uv = np.array([[320, 240], [x, y]]) - 0.5
        np.testing.assert_allclose(lens.project(xyz), uv, rtol=0, atol=1e-10)
        np.testing.assert_allclose(lens.rays(uv), xyz, rtol=0, atol=1e-9)
    assert read_colmap(path, camera_id=np.int64(98)).model == "rational_polynomial"
    assert read_colmap(path, camera_id=234).model == "fov"
    assert read_colmap(path, camera_id=86).model == "equidistant"


def test_single_camera_read_and_verify(tmp_path):
    text = tmp_path / "cameras.txt"
    packed = tmp_path / "cameras.bin"
    line = "0 SIMPLE_PINHOLE 640 480 5e2 320 240"
    text.write_text(line)
    packed.write_bytes(binary(line))
    np.testing.assert_equal(Camera.read(text).K, Camera.read(packed).K)
    np.testing.assert_equal(read_colmap(text, camera_id=0).K[:2, 2], [319.5, 239.5])
    board = np.indices((7, 10)).sum(0) % 2
    pixels = np.full((480, 640), 192, np.uint8)
    pixels[100:380, 120:520] = 255 * np.repeat(np.repeat(board, 40, 0), 40, 1)
    frame = tmp_path / "board.png"
    assert cv.imwrite(str(frame), pixels)
    report = tmp_path / "check"
    assert main(["verify", str(packed), str(frame), "--grid", "9", "6", "--out", str(report)]) == 0
    result = json.loads((report / "checks.json").read_text())
    assert result["checks"] == 27
    assert result["K"] == Camera.read(text).K.tolist()


def test_selection_and_size_constraints(tmp_path):
    with pytest.raises(ValueError):
        read_colmap(tmp_path)
    path = tmp_path / "rig.bin"
    line = "4294967294 SIMPLE_PINHOLE 640 480 500 310.25 255.75"
    path.write_bytes(binary(line))
    assert read_colmap(path, camera_id=2**32 - 2).K[0, 2] == 309.75
    for value in (-1, True, 0.0, 1.5, "1", 2**32 - 1):
        with pytest.raises(ValueError, match="integer"):
            read_colmap(path, camera_id=value)
    with path.open("wb") as stream:
        stream.truncate(16 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="16 MiB"):
        read_colmap(path)


def test_malformed_binary_after_requested_record(tmp_path):
    path = tmp_path / "cameras.bin"
    one = binary(TABLE.splitlines()[0])
    record = one[8:]
    for bad in (
        b"",
        one + b"!",
        struct.pack("<Q", 0),
        struct.pack("<Q", 2**64 - 1),
        struct.pack("<Q", 2) + record * 2,
        struct.pack("<Q", 2) + record + struct.pack("<IiQQ", 9, 99, 640, 480),
        binary("7 SIMPLE_PINHOLE 0 480 500 320 240"),
        binary("7 SIMPLE_PINHOLE 640 480 nan 320 240"),
    ):
        path.write_bytes(bad)
        with pytest.raises(ValueError):
            read_colmap(path, camera_id=7)
    pair = binary("\n".join(TABLE.splitlines()[:2]))
    for end in range(1, len(pair)):
        path.write_bytes(pair[:end])
        with pytest.raises(ValueError, match="Truncated"):
            read_colmap(path, camera_id=7)


def test_malformed_text_after_requested_record(tmp_path):
    path = tmp_path / "cameras.txt"
    first = TABLE.splitlines()[0] + "\n"
    for bad in (
        first,
        "9 NEW_LENS 640 480 1",
        "9 PINHOLE 640 480 1 2 3",
        "9 SIMPLE_PINHOLE 640 480 1 2 3 4",
        "9 PINHOLE 640 480 500 0 1 2",
        "9 SIMPLE_PINHOLE 640 480 5_00 1 2",
        "9 SIMPLE_PINHOLE 640 480 500 inf 2",
        "9 SIMPLE_PINHOLE 4294967296 480 500 1 2",
        "9 FOV 640 480 500 510 1 2 3.15",
        "-1 SIMPLE_PINHOLE 640 480 500 1 2",
        "4294967295 SIMPLE_PINHOLE 640 480 500 1 2",
        "# Number of cameras: 2",
        "# Number of cameras: 1\n# Number of cameras: 2",
        "#" * 17000,
    ):
        path.write_text(first + bad)
        with pytest.raises(ValueError):
            read_colmap(path, camera_id=7)


@pytest.mark.skipif("TILTCAL_COLMAP_PREFIX" not in os.environ, reason="Needs COLMAP 4.2.1 headers")
def test_native_colmap(tmp_path):
    """Exercise the official writer and C++ projection routines, see docs/colmap.md."""
    root = Path(os.environ["TILTCAL_COLMAP_PREFIX"]).resolve()
    source, out = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    converted = tmp_path / "roundtrip"
    (source / "cameras.txt").write_text(TABLE)
    for file in ("images.txt", "points3D.txt"):
        (source / file).write_text("# empty\n")
    for before, after, kind in ((source, out, "BIN"), (out, converted, "TXT")):
        after.mkdir()
        subprocess.run(
            [
                root / "bin/colmap",
                "model_converter",
                "--input_path",
                before,
                "--output_path",
                after,
                "--output_type",
                kind,
                "--log_target",
                "stderr",
            ],
            cwd=tmp_path,
            check=True,
        )
    calls, projected = [], []
    xyz = [[i * 0.068, j * 0.072, 1.0] for i in range(-7, 8) for j in range(-5, 6)]
    for line in TABLE.splitlines():
        i, _, _, _, *params = line.split()
        if int(i) not in PROJECTIONS:
            continue
        model = PROJECTIONS[int(i)][0]
        calls.append(f"project<colmap::{model}CameraModel>({{{','.join(params)}}});")
        a = read_colmap(out / "cameras.bin", camera_id=int(i))
        for directory in (source, converted):
            b = read_colmap(directory / "cameras.txt", camera_id=int(i))
            assert a.size == b.size and a.model == b.model
            np.testing.assert_array_equal(a.K, b.K)
            np.testing.assert_array_equal(a.distortion, b.distortion)
        projected.extend(a.project(xyz))
    code = r"""
#include <colmap/sensor/models.h>
#include <cstdlib>
#include <iomanip>
#include <initializer_list>
#include <iostream>

template<class Model> void project(std::initializer_list<double> p) {
    for (int i=-7; i<=7; i++) for (int j=-5; j<=5; j++) {
        double x, y;
        if (!Model::ImgFromCam(p.begin(), i*0.068, j*0.072, 1., &x, &y)) std::abort();
        std::cout << x << " " << y << "\n";
    }
}
int main() {
    std::cout << std::setprecision(17);
"""
    (tmp_path / "project.cc").write_text(code + "\n".join(calls) + "\n}\n")
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++20",
            f"-I{root}/include",
            f"-I{root}/include/eigen3",
            "project.cc",
            "-o",
            "project",
        ],
        cwd=tmp_path,
        check=True,
    )
    output = subprocess.check_output([tmp_path / "project"], cwd=tmp_path)
    native = np.loadtxt(output.splitlines())
    delta = np.array(projected) - native
    assert delta.shape == (1980, 2)
    print("Max shift-corrected error in px", np.linalg.norm(delta + 0.5, axis=1).max())
    np.testing.assert_allclose(delta, -0.5, rtol=0, atol=1e-10)
