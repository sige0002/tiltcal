"""Preprocessed image geometry on observed pixels and calibrated ray models."""

import json

import cv2 as cv
import numpy as np
import pytest
import yaml

from tiltcal import Camera, ImageTransform, camera_info, read_colmap, reframe

K = np.array([[405.0, 0, 341.2], [0, 409.0, 184.1], [0, 0, 1]])
SIZE = (672, 376)
BASE = Camera(K, np.zeros(5), SIZE)
XYZ = np.array([[0.0, 0.0, 1.0], [0.27, 0.14, 1.0], [-0.45, -0.21, 1.0]])


@pytest.mark.parametrize(
    "model,distortion",
    [
        ("plumb_bob", [-0.1, 0.04, 0.005, -0.004]),
        ("plumb_bob", [-0.1, 0.04, 0.005, -0.004, 0.003]),
        ("rational_polynomial", [-0.1, 0.04, 0.005, -0.004, 0.003, 0.01, 0.002, -0.001]),
        ("rational_polynomial", np.linspace(-0.005, 0.005, 14)),
        ("equidistant", [0.08, 0.01, 0.003, 0.001]),
        ("fov", [0.93]),
    ],
)
def test_crop_resize_pad_preserves_camera_rays(model, distortion):
    src = Camera(K, distortion, SIZE, model)
    options = dict(crop=(13, 17, 633, 336), resize=(197, 113), pad=(4, 12, 7, 18))
    view = reframe(src, **options)
    before = src.project(XYZ)
    after = (before + 0.5 - [13, 17]) * [197 / 633, 113 / 336] - 0.5 + [4, 12]
    assert view.camera.size == (208, 143)
    assert view.valid_roi == (4, 12, 197, 113)
    np.testing.assert_allclose(view.to_output(before), after)
    np.testing.assert_allclose(view.to_source(after), before)
    np.testing.assert_allclose(view.rays(after), XYZ, atol=1e-8)
    np.testing.assert_allclose(view.camera.rays(after), XYZ, atol=1e-8)
    np.testing.assert_allclose(view.camera.project(XYZ), after)
    np.testing.assert_allclose(view.camera.focal, src.focal * [197 / 633, 113 / 336])
    if model == "fov":
        with pytest.raises(ValueError, match="FOV"):
            camera_info(src, **options)
    else:
        exported = Camera.read(camera_info(src, **options))
        assert exported.model == model
        np.testing.assert_array_equal(exported.distortion, distortion)
        np.testing.assert_allclose(exported.rays(after), XYZ, atol=1e-8)


def test_opencv_image_coordinates_and_content_mask():
    # Interpolating two linear ramps reveals which input position was sampled.
    v, u = np.indices(SIZE[::-1], dtype=np.float32)
    coordinates = np.dstack([u, v, np.ones_like(u)])
    patch = coordinates[17:331, 23:648]
    resized = cv.resize(patch, (211, 115), interpolation=cv.INTER_LINEAR)
    output = cv.copyMakeBorder(resized, 15, 12, 9, 8, cv.BORDER_CONSTANT)
    view = reframe(BASE, crop=(23, 17, 625, 314), resize=(211, 115), pad=(9, 15, 8, 12))
    mask = output[..., 2] > 0
    np.testing.assert_array_equal(view.valid_mask(), mask)
    points = np.column_stack(np.nonzero(mask))[:, ::-1]
    origins = output[mask, :2]
    np.testing.assert_allclose(view.to_source(points), origins, rtol=0, atol=6e-5)
    np.testing.assert_allclose(view.rays(points), BASE.rays(origins), rtol=0, atol=2e-7)


@pytest.mark.parametrize(
    "size,target,content,padding",
    [
        ((672, 376), (224, 224), (224, 125), (0, 49, 0, 50)),
        ((376, 672), (224, 224), (125, 224), (49, 0, 50, 0)),
        ((1280, 720), (320, 256), (320, 180), (0, 38, 0, 38)),
        ((672, 376), (672, 376), (672, 376), (0, 0, 0, 0)),
        # int(302 / (302 / 224)) == 223 in the PIL client.
        ((302, 189), (224, 224), (223, 140), (0, 42, 1, 42)),
    ],
)
def test_letterbox_matches_real_integer_size_and_odd_padding(size, target, content, padding):
    src = Camera(K, np.zeros(5), size)
    view = reframe(src, letterbox=target)
    assert view.camera.size == target and view.resize == content and view.pad == padding
    explicit = reframe(src, resize=content, pad=padding)
    np.testing.assert_array_equal(view.camera.K, explicit.camera.K)
    np.testing.assert_array_equal(view.valid_mask(), explicit.valid_mask())


def test_padding_never_yields_a_workspace_ray():
    view = reframe(BASE, letterbox=(224, 224))
    assert view.valid_roi == (0, 49, 224, 125)
    pixels = [[0, 49], [223, 173], [45, 48], [0, 174], [224, 49], [-1, 75]]
    assert view.contains(pixels).tolist() == [True, True, False, False, False, False]
    for fn in (view.rays, view.to_source):
        with pytest.raises(ValueError, match="padding"):
            fn(pixels)
    np.testing.assert_allclose(view.to_source([[0, 49]]), [[1, 1.004]])
    with pytest.raises(ValueError, match="crop"):
        reframe(BASE, crop=(50, 20, 200, 100)).to_output([[49, 40]])


def test_subpixel_edges_remain_in_the_original_pixel_footprint():
    view = reframe(BASE, crop=(42, 0, 20, 10), letterbox=(40, 40))
    assert view.valid_roi == (0, 10, 40, 20)
    edge = [[0, 10], [39, 29]]
    before = view.to_source(edge)
    np.testing.assert_allclose(before, [[41.75, -0.25], [61.25, 9.25]])
    np.testing.assert_allclose(view.to_output(before), edge)


def test_board_json_and_ros_yaml_preserve_distortion_and_stereo(tmp_path):
    d = [-0.15, 0.02, 0.001, -0.002, 0.003]
    target = tmp_path / "result.json"
    target.write_text(json.dumps(dict(K=K.tolist(), distortion=d, image_size=SIZE)))
    raw = camera_info(target)
    assert raw["distortion_coefficients"]["data"] == d
    assert raw["distortion_model"] == "plumb_bob"
    raw["camera_name"] = "right"
    raw["rectification_matrix"]["data"] = [0, -1, 0, 1, 0, 0, 0, 0, 1]
    P = np.array([[411.0, 0, 336, -31], [0, 411.0, 188.0, 0], [0, 0, 1, 0]])
    raw["projection_matrix"]["data"] = P.ravel().tolist()
    yml = tmp_path / "camera.yaml"
    yml.write_text(yaml.safe_dump(raw))
    info = camera_info(yml, letterbox=(224, 224))
    assert info["camera_name"] == "right"
    assert info["rectification_matrix"] == raw["rectification_matrix"]
    assert info["distortion_coefficients"]["data"] == d
    A = np.array([[1 / 3, 0, -1 / 3], [0, 125 / 376, 48.5 + 62.5 / 376], [0, 0, 1]])
    np.testing.assert_allclose(np.reshape(info["projection_matrix"]["data"], (3, 4)), A @ P)
    np.testing.assert_allclose(Camera.read(info).K, A @ K)


@pytest.mark.parametrize(
    "options",
    [
        dict(crop=(0, 0, 673, 100)),
        dict(crop=(0, 0, 100, 0)),
        dict(crop=(0.1, 0, 100, 100)),
        dict(resize=(0, 1)),
        dict(pad=(0, True, 1, 2)),
        dict(pad=(0, -1, 1, 2)),
        dict(letterbox=(224, 224), resize=(224, 224)),
        dict(letterbox=(224, 224), pad=(0, 0, 0, 0)),
        dict(letterbox=(1, 1)),
    ],
)
def test_reject_impossible_or_ambiguous_geometry(options):
    with pytest.raises(ValueError):
        reframe(BASE, **options)


def test_source_resolution_is_required():
    with pytest.raises(ValueError, match="dimensions"):
        reframe(K, letterbox=(224, 224))


def test_colmap_pixel_origin_is_adjusted_once_before_resize(tmp_path):
    path = tmp_path / "cameras.txt"
    path.write_text("3 FOV 672 376 420 420 336 188 0.88\n")
    view = reframe(read_colmap(path), letterbox=(224, 224))
    np.testing.assert_allclose(view.camera.K[:2, 2], [111.5, 111.0])
    np.testing.assert_allclose(view.rays([[111.5, 111]]), [[0, 0, 1]], atol=1e-12)
    with pytest.raises(ValueError, match="FOV"):
        camera_info(path)
    path.write_text("3 PINHOLE 672 376 420 420 336 188\n")
    restored = Camera.read(camera_info(path, letterbox=(224, 224)))
    np.testing.assert_allclose(restored.K, view.camera.K)


def test_explicit_geometry_is_validated_and_kept_stable():
    pad = [7, 12, 0, 1]
    view = ImageTransform(BASE, (0, 0, *SIZE), SIZE, pad)
    pad[0] = 99
    assert view.valid_roi == (7, 12, *SIZE)
    with pytest.raises(ValueError, match="crop"):
        ImageTransform(BASE, (-1, 0, 20, 20), SIZE, pad)


def test_invalid_projection_metadata_is_not_silently_replaced():
    info = camera_info(BASE)
    info["projection_matrix"]["data"][0] = np.nan
    with pytest.raises(ValueError, match="projection_matrix"):
        camera_info(info)
