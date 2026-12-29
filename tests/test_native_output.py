"""Output-pixel diagnostics when working and stored images have different sizes."""

import numpy as np
import pytest

from tiltcal.adjust import Lens, State, project
from tiltcal.bundle import _report
from tiltcal.diagnostics import check_projection
from tiltcal.fisheye import AngularLens
from tiltcal.fov import FovLens

SIZE = (640, 480)


def record(lens, size):
    params = lens.native(size)
    return dict(
        params=params,
        width=size[0],
        height=size[1],
        candidates=[dict(params=params, score=0.0, name="wide")],
        sensitivity=[],
        flags=[],
    )


@pytest.mark.parametrize("lens", [FovLens(SIZE, 250, 2.517), AngularLens(SIZE, 254.4, 0)])
def test_rescaled_corners_outside_forward_domain(lens):
    assert lens.covers_sensor()
    assert check_projection(record(lens, SIZE))[1] == []
    # At 3x resolution, the top-left pixel center lies one-third of a
    # working pixel farther out along each axis. The 9 x 7 grid still fits.
    stored = record(lens, (1920, 1440))
    projection, flags = check_projection(stored)
    assert projection["split"]["max_mm"] == pytest.approx(0)
    assert len(flags) == 1 and "corner" in flags[0]
    stored["flags"] = flags
    assert check_projection(stored)[1] == []


def report(lens, size, delta):
    # Pairs of equal poses have opposite pixel residuals. Their gradients
    # cancel when refining held-out landmarks, so both medians are known.
    points = np.random.default_rng(13).uniform([-1, -1, 4], [1, 1, 6], (50, 3))
    rotation = np.repeat(np.eye(3)[None], 8, axis=0)
    shift = np.zeros((8, 3))
    shift[:, 0] = np.repeat(np.linspace(-0.5, 0.5, 4), 2)
    state = State(lens, rotation, shift, points)
    images = np.stack([project(points + t, lens) for t in shift])
    images[::2] += delta
    images[1::2] -= delta
    mask = np.ones(images.shape[:2], dtype=bool)

    def fixed(state, *args, **kwargs):
        return state

    return _report(state, mask, images, size, {"starts": []}, solver=fixed)


@pytest.mark.parametrize("lens", [Lens(SIZE, 450), FovLens(SIZE, 350, 1), AngularLens(SIZE, 310)])
def test_pixel_errors_rescale_per_axis_without_changing_scores(lens):
    delta = np.array([0.3, 0.7])
    working = report(lens, SIZE, delta)
    for size in ((224, 224), (1280, 720), (960, 720)):
        stored = report(lens, size, delta)
        expected = np.linalg.norm(delta * np.asarray(size) / SIZE)
        assert stored["median_px"] == pytest.approx(expected)
        assert stored["p90_px"] == pytest.approx(expected)
        assert stored["model_name"] == working["model_name"]
        for before, after in zip(working["candidates"], stored["candidates"], strict=True):
            assert after["score"] == before["score"]
            assert after["heldout_median_px"] == pytest.approx(expected)
        assert not any("Large residuals" in f for f in stored["flags"])
    big = report(lens, (224, 224), 2 * delta)
    assert big["median_px"] < 0.9
    assert any("Large residuals" in f for f in big["flags"])


def test_nonuniform_resize_can_reorder_the_error_percentiles():
    # Horizontal residuals dominate before resizing, vertical ones after.
    delta = np.zeros((50, 2))
    delta[:30, 0] = 0.7
    delta[30:, 1] = 0.65
    result = report(AngularLens(SIZE, 310), (224, 224), delta)
    assert result["median_px"] == pytest.approx(0.7 * 224 / 640)
    assert result["p90_px"] == pytest.approx(0.65 * 224 / 480)
    assert result["candidates"][0]["heldout_median_px"] == pytest.approx(result["median_px"])


@pytest.mark.parametrize(
    "lens", [Lens(SIZE, 500, -0.5), FovLens(SIZE, 250, 2.8), AngularLens(SIZE, 230, 0)]
)
def test_corner_warning_appears_once_when_working_corners_already_fail(lens):
    output = report(lens, SIZE, np.array([0.1, -0.1]))
    assert not lens.covers_sensor()
    _, extra = check_projection(output)
    assert sum("corner" in flag for flag in output["flags"] + extra) == 1
