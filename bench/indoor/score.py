"""Recompute the comparisons from public parameters only, without any downloads."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from collect import HERE, dump, load_csv, params

from tiltcal.diagnostics import _grid, _rays


def focal(k):
    fx, fy, *_, omega = k
    return (fx + fy) * 0.5 * (2 * np.tan(omega / 2) / omega if abs(omega) > 1e-8 else 1.0)


def rays(k, size):
    fx, fy, cx, cy, k1, k2, p1, p2, k3, omega = k
    xy = _grid(*size)
    if min(fx, fy) <= 0 or not np.isfinite(k).all():
        raise ValueError("Not a camera")
    if abs(omega) < 1e-8:
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
        return _rays(xy, K, np.array([k1, k2, p1, p2, k3]))
    # FOV projection maps ideal radius r to atan(2*r*tan(w/2))/w.
    uv = (xy - [cx, cy]) / [fx, fy]
    radius = np.linalg.norm(uv, axis=1, keepdims=True)
    if abs(omega) >= np.pi or np.max(radius) * abs(omega) >= np.pi / 2:
        raise ValueError("FOV inversion")
    scale = np.divide(
        np.tan(omega * radius),
        2 * np.tan(0.5 * omega) * radius,
        out=np.ones_like(radius),
        where=radius > 0,
    )
    return uv * scale


def kb4(row, size):
    """Invert the monotone forward branch of a Kannala–Brandt projection."""
    fx, fy, cx, cy, k1, k2, _, _, k3, _ = params(row)
    k4 = float(row.get("k4") or 0.0)
    uv = (_grid(*size) - [cx, cy]) / [fx, fy]
    r = np.linalg.norm(uv, axis=1)
    if not np.isfinite(k4):
        raise ValueError("Invalid KB4")
    turns = np.roots([9 * k4, 7 * k3, 5 * k2, 3 * k1, 1])
    limit = min([np.pi / 2] + [np.sqrt(t.real) for t in turns if abs(t.imag) < 1e-9 and t.real > 0])

    def rho(t):
        q = t * t
        return t * (1 + q * (k1 + q * (k2 + q * (k3 + q * k4))))

    if r.max() >= rho(limit):
        raise ValueError("KB4 grid beyond forward rays")
    lo = np.zeros_like(r)
    hi = lo + limit
    for _ in range(60):
        theta = (lo + hi) / 2
        left = rho(theta) < r
        lo = np.where(left, theta, lo)
        hi = np.where(left, hi, theta)
    if np.max(abs(rho(theta) - r)) > 1e-8:
        raise ValueError("KB4 projection mismatch")
    return uv * np.divide(np.tan(theta), r, out=np.ones_like(r), where=r > 0)[:, None]


def model_rays(record, size):
    model = record.get("model")
    values = params(record)
    if model == "ucm":
        fx, fy, cx, cy, xi, *_ = values
        m = (_grid(*size) - [cx, cy]) / [fx, fy]
        r2 = (m * m).sum(1, keepdims=True)
        s = 1 + (1 - xi * xi) * r2
        if np.min(s) <= 0:
            raise ValueError("Unified model beyond valid rays")
        a = (xi + np.sqrt(s)) / (1 + r2)
        if np.min(a - xi) <= 0:
            raise ValueError("Behind unified camera")
        return a * m / (a - xi)
    if model == "kb4":
        return kb4(record, size)
    if model in ("geo_radial", "geo_simple_divisional"):
        fx, fy, cx, cy, k1, k2, *_ = values
        xy = (_grid(*size) - [cx, cy]) / [fx, fy]
        radius2 = (xy * xy).sum(1, keepdims=True)
        if model == "geo_simple_divisional":
            if (np.abs(radius2 * k1) >= 1).any():
                raise ValueError("Outside the invertible division model")
            return xy / (1 + radius2 * k1)
        # GeoCalib Radial.undistort uses the inverse series through r^4.
        return xy * (1 - k1 * radius2 + (3 * k1 * k1 - k2) * radius2**2)
    return rays(values, size)


def unit(xy):
    v = np.c_[xy, np.ones(len(xy))]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def score(r, ref):
    k, v = params(r), params(ref)
    if not k:
        return dict(grid="no_fit")
    if min(k[:2]) <= 0 or not np.isfinite(k).all() or abs(k[-1]) >= np.pi:
        return dict(grid="invalid")
    f = focal(k)
    if r.get("model") == "ucm":
        if k[4] <= -1:
            return dict(grid="invalid")
        f /= 1 + k[4]
    out = dict(grid="excluded", focal_error_pct=round(100 * abs(f / focal(v) - 1), 8))
    if int(ref["score_rays"]) == 0:
        return out
    size = int(ref["width"]), int(ref["height"])
    out["center_px"] = round(float(np.linalg.norm(np.subtract(k[2:4], v[2:4]))), 6)
    ref_rays = model_rays(ref, size)
    try:
        estimate = model_rays(r, size)
    except ValueError:
        out["grid"] = "invalid"
        return out
    distance = np.linalg.norm(estimate - ref_rays, axis=1) * 500.0
    angle = np.degrees(
        2
        * np.arcsin(
            np.clip(np.linalg.norm(unit(estimate) - unit(ref_rays), axis=1) * 0.5, 0.0, 1.0)
        )
    )
    out.update(
        grid="ok",
        median_mm=round(float(np.median(distance)), 7),
        maximum_mm=round(float(distance.max()), 7),
        median_degrees=round(float(np.median(angle)), 7),
    )
    return out


def med(values):
    return round(float(np.median(values)), 5) if values else ""


def summarize(rows):
    groups = defaultdict(dict)
    for r in rows:
        sub = groups[r["cohort"], r["method"]]
        if r["sequence"] in sub:
            raise ValueError("Repeated score row")
        sub[r["sequence"]] = r
    for (cohort, method), by_id in groups.items():
        trials = list(by_id.values())
        ref = groups[cohort, "solve"]
        if by_id.keys() != ref.keys():
            raise ValueError(f"Incomplete {cohort} {method}")
        comparable = [
            (r["maximum_mm"], ref[n]["maximum_mm"])
            for n, r in by_id.items()
            if r["grid"] == ref[n]["grid"] == "ok"
        ]
        f = [r["focal_error_pct"] for r in trials if "focal_error_pct" in r]
        grids = [r for r in trials if r["grid"] == "ok"]
        accepted = [r for r in trials if r["status"] == "candidate"]
        yield dict(
            cohort=cohort,
            method=method,
            inputs=len(trials),
            focal_returns=len(f),
            focal_below_5=sum(v < 5 for v in f),
            median_focal_pct=med(f),
            ray_inputs=sum(int(r["score_rays"]) for r in trials),
            valid=len(grids),
            within_10=sum(r["maximum_mm"] <= 10 for r in grids),
            median_of_max_mm=med([r["maximum_mm"] for r in grids]),
            median_degrees=med([r["median_degrees"] for r in grids]),
            paired=len(comparable),
            solve_lower=sum(a > b for a, b in comparable),
            other_lower=sum(a < b for a, b in comparable),
            candidate=len(accepted) if method in ("bundle", "solve", "first", "gray7") else "",
            candidate_valid=sum("maximum_mm" in r for r in accepted) if accepted else "",
            candidate_within_10=sum(r.get("maximum_mm", np.inf) <= 10 for r in accepted)
            if accepted
            else "",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=HERE)
    folder = p.parse_args().directory
    fits = load_csv(folder / "fits.csv")
    refs = {(r["cohort"], r["sequence"]): r for r in load_csv(folder / "references.csv")}
    out = []
    for item in fits:
        ref = refs[item["cohort"], item["sequence"]]
        fields = ("cohort", "sequence", "method", "status")
        out.append(
            {**{k: item[k] for k in fields}, "score_rays": ref["score_rays"], **score(item, ref)}
        )
    dump(
        folder / "errors.csv",
        out,
        (
            *fields,
            "score_rays",
            "grid",
            "focal_error_pct",
            "center_px",
            "median_mm",
            "maximum_mm",
            "median_degrees",
        ),
    )
    summary = list(summarize(out))
    dump(folder / "summary.csv", summary, summary[0].keys())


if __name__ == "__main__":
    main()
