"""Run fresh processes on pre-extracted image folders. References are for scoring only."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GROUPS = ("ath", "ch", "mono", "even", "vi", "later", "droid", "euroc", "tum")
EXTRA = ("FULL", "RELAX", "FISH")
STRESS = {"ch": ["LOWG"], "even": ["FULLG"], "vi": ["FISHR", "FISHG"], "later": ["FISHR", "FISHG"]}
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def runs(args, group):
    if args.stage == "stress":
        return STRESS.get(group, [])
    if args.stage == "release":
        return ["adaptive"]
    if args.stage == "angular":
        return ["fisheye"] if group in ("mono", "even", "vi", "later") else []
    if group in ("vi", "later"):
        return ["FOV", "FISH", "FISH4", "RELAX"] if args.stage == "wide" else []
    if args.stage == "wide":
        if group == "euroc":
            return ["FOV", "RELAX", "FISH"]
        if group in ("droid", "tum"):
            return ["LOW", "OPEN", "OPEN5"]
        return ["FOV", *EXTRA] if group in ("mono", "even") else []
    if group == "even":
        return []
    if args.stage == "history":
        return (
            ["first", "guided", "bundle"]
            if group in ("ath", "ch", "mono")
            else ["first", "guided", *(["gray"] if group == "droid" else [])]
        )
    if group in ("ath", "ch", "mono"):
        return ["basic", "radial", "LOW", "OPEN", *(["FOV"] if group == "mono" else [])]
    return ["OPEN", "OPEN5"] if group == "euroc" else []


def command(args, src, method):
    folder = src.parent.parent
    group = folder.name
    repo = REPO
    if method == "bundle":
        return (
            folder / "bundle" / (src.name + ".json"),
            repo,
            ["bench/bundle/predict.py", folder, "bundle", src],
        )
    if method in ("guided", "first", "gray", "adaptive", "fisheye"):
        if method in ("adaptive", "fisheye"):
            dst = folder / method
        else:
            if method == "first":
                repo = args.first
            elif method in ("guided", "gray"):
                repo = args.second
            if not repo:
                raise ValueError("Pass --first and --second pointing to the historical trees")
            if group in ("ath", "ch", "mono"):
                dst = folder / ("guided" if method == "first" else "offset")
            else:
                dst = args.root / {"first": "ft1", "guided": "ft2", "gray": "gray"}[method]
        cmd = ["bench/indoor/predict.py", dst, src]
        if method == "fisheye":
            cmd.append("--fisheye")
        if method == "gray":
            cmd.append("--gray")
        return dst / (src.name + ".json"), repo, cmd
    cmd = {
        "basic": ["bench/work/colmap_control.py", "--model", "BOTH"],
        "radial": ["bench/work/colmap_radial_ba.py"],
    }.get(method, ["bench/indoor/controls.py", "--variant", method])
    return (
        folder / (method.lower() + "-" + src.name + ".csv"),
        repo,
        [*cmd, src, "--colmap", args.colmap],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "stage", choices=("history", "release", "controls", "wide", "angular", "stress")
    )
    parser.add_argument("--first", type=Path)
    parser.add_argument("--second", type=Path)
    parser.add_argument("--colmap", default="colmap")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--groups", choices=GROUPS, nargs="+", default=GROUPS)
    args = parser.parse_args()
    args.root = args.root.resolve()
    jobs = []
    for group in args.groups:
        paths = sorted((args.root / group / "inputs").glob("*"))
        for src in paths:
            if group == "tum" and src.name == "freiburg1_desk":
                continue
            for method in runs(args, group):
                if len(list(src.glob("*.png"))) != 32:
                    raise ValueError(f"Need 32 PNGs at {src}")
                jobs.append((src, method))
    if not jobs:
        parser.error("No jobs selected. Check the input paths and stage.")

    def job(item):
        src, method = item
        out, repo, cmd = command(args, src, method)
        if out.exists() and out.stat().st_size:
            return
        repo = repo.resolve()
        kw = dict(cwd=repo, env={**ENV, "PYTHONPATH": str(repo / "src")}, check=True)
        if out.suffix == ".csv":
            partial = out.with_suffix(".part")
            with partial.open("w") as f:
                subprocess.run([sys.executable, *cmd], stdout=f, **kw)
            partial.replace(out)
        else:
            subprocess.run([sys.executable, *cmd], **kw)
        print(src.parent.parent.name, src.name, method, flush=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(job, jobs))


if __name__ == "__main__":
    main()
