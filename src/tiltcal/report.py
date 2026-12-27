"""Serialize a portable report without external scripts or remote image links."""

import json
from importlib.resources import files
from pathlib import Path


def html(result, samples=()):
    items = json.dumps(samples, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    body = json.dumps(result, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return (
        (files("tiltcal") / "report.html")
        .read_text(encoding="utf-8")
        .replace("__SAMPLE_LIST__", items)
        .replace("__REPORT_DATA__", body)
    )


def save(result, directory):
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, allow_nan=False)
    (folder / "result.json").write_text(text + "\n", encoding="utf-8")
    (folder / "report.html").write_text(html(result), encoding="utf-8")
