"""Write independent stream diagnostics with no raw frames or external assets."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

from .api import analyze
from .diagnostics import _distances, rays
from .export import camera_info


def compare_repeat(first, second):
    """Compare recordings made with the same fixed camera setup.

    Exact grayscale matches reveal some shared frames. Missing hashes or
    different encodings can hide overlap, so use separate recordings.
    """
    if first.get("params") is None or second.get("params") is None:
        return None, "One recording has no estimate. Repeat the capture with more motion."
    size = (first["width"], first["height"])
    if size != (second["width"], second["height"]):
        return None, "Repeat resolution changed. Check the sensor mode and crop."
    a, b = first["projection"], second["projection"]
    if a["depth_mm"] != b["depth_mm"] or a["budget_mm"] != b["budget_mm"]:
        raise ValueError("Use the same depth and budget for both recordings")
    frames = [set(r.get("frame_sha256_gray", ())) for r in (first, second)]
    shared = len(frames[0] & frames[1])
    # Withhold a repeat comparison if at least half of either set of
    # distinct samples is shared. Report smaller overlaps alongside the grid.
    if shared and 2 * shared >= min(map(len, frames)):
        return None, (
            "At least half the distinct frames in one recording also occur in the other. "
            "Capture a separate recording."
        )
    try:
        grid = _distances(
            rays(first["params"], size), [rays(second["params"], size)], a["depth_mm"]
        )
    except ValueError:
        return None, "Could not compare repeats. Check the projection and edge coverage."
    if shared:
        grid["shared_frames"] = shared
    if a["budget_mm"] is not None and grid["max_mm"] > a["budget_mm"]:
        return grid, "Grid maximum exceeds the requested budget (repeat)."
    if grid["p90_mm"] > 0.06 * a["depth_mm"]:
        return (
            grid,
            "Independent captures disagree on ray geometry. Check for bias or a lens change.",
        )
    return grid, None


def _attach_repeat(entries):
    results = [e["result"] for e in entries]
    grid, warning = compare_repeat(*results)
    statuses = [r["status"] for r in results]
    for i, r in enumerate(results):
        if r["params"] is None:
            continue
        r["projection"]["repeat"] = grid
        r["repeat_name"] = entries[1 - i]["name"]
        if grid and grid.get("shared_frames"):
            shared = grid["shared_frames"]
            unit = "frame" if shared == 1 else "frames"
            r["repeat_notice"] = (
                f"The repeat check contains {shared} shared grayscale {unit}. "
                "Use separate recordings for independent evidence."
            )
            r.setdefault("guidance", []).insert(0, r["repeat_notice"])
        if warning:
            r["flags"].append(warning)
        if statuses[1 - i] != "candidate":
            r["flags"].append("The other recording needs review.")
        if r["flags"]:
            r["status"] = "review"


def analyze_many(sources, *, topics=None, repeat=False, **options):
    """Analyze a mapping from display labels to sources. Each lens has its own fit.

    Optionally set topics[label] to an image topic for that input.
    A bad file is recorded as an error alongside the other results.
    """
    if not sources:
        raise ValueError("Expected at least one camera")
    if options.get("reference") is not None and len(sources) != 1:
        raise ValueError("Compare a reference with a single input")
    if repeat and len(sources) != 2:
        raise ValueError("A repeat check needs two independent recordings of one lens")
    entries = []
    for label, source in sources.items():
        try:
            result = analyze(source, topic=(topics or {}).get(label), **options)
        except (OSError, ValueError, yaml.YAMLError, cv.error, np.linalg.LinAlgError) as exc:
            result = dict(
                schema="tiltcal.work.v1",
                status="error",
                params=None,
                frames=[],
                flags=[str(exc)],
                guidance=["Check this input and the selected options."],
            )
        entries.append({"name": str(label), "result": result})
    if repeat:
        _attach_repeat(entries)
    return {"schema": "tiltcal.session.v1", "cameras": entries}


def html(session):
    text = json.dumps(session, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return (
        (files("tiltcal") / "work.html")
        .read_text(encoding="utf-8")
        .replace("__SESSION_DATA__", text)
    )


def save_session(session, directory):
    """Write the self-contained viewer, JSON and only unflagged ROS YAMLs."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError("Choose an empty output directory")
    report = html(session)
    for index, entry in enumerate(session["cameras"], 1):
        dest = folder / f"cam-{index:02d}"
        dest.mkdir()
        result = entry["result"]
        (dest / "result.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if result["status"] == "candidate" and result.get("distortion_model") != "fov":
            info = camera_info(result)
            info["camera_name"] = f"cam_{index:02d}"
            (dest / "candidate.yaml").write_text(
                yaml.safe_dump(info, sort_keys=False), encoding="utf-8"
            )
    (folder / "session.json").write_text(
        json.dumps(session, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (folder / "report.html").write_text(report, encoding="utf-8")
