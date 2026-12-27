"""Measure official CPU GeoCalib on the same twelve views, with a local checkpoint."""

import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"

import cv2
import numpy as np
import torch
from geocalib import GeoCalib

SHA = {
    "pinhole": "86d6aeacd8bbd974c59ce39f61854e00d36911c732ad89be471476fd708722ac",
    "distorted": "13cc505928e3ff4eb26c00bff73861ab2b11b804a546323456cf5462e1f8f447",
}


def read(source):
    if source.is_dir():
        files = sorted(source.glob("*.png"))
        if len(files) < 12:
            raise ValueError(f"Expected at least 12 PNGs in {source}")
        indices = np.rint(np.linspace(0, len(files) - 1, 12)).astype(int)
        return [(files[i].name, cv2.imread(str(files[i]))) for i in indices]

    capture = cv2.VideoCapture(str(source))
    n = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if n < 12:
        raise ValueError(f"Need at least 12 video frames in {source}")
    select = set(np.rint(np.linspace(0, n - 1, 12)).astype(int))
    frames = []
    for i in range(n):
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Could not decode frame {i}")
        if i in select:
            frames.append((str(i), frame))
    capture.release()
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument(
        "--variant", default="pinhole", choices=["pinhole", "radial", "simple_radial"]
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--long-edge",
        type=int,
        default=1120,
        help="Resize before inference, 0 to use native size",
    )
    parser.add_argument("--mode", choices=["both", "independent", "shared"], default="both")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(2026)
    cv2.setNumThreads(1)
    weight = "pinhole" if args.variant == "pinhole" else "distorted"
    if hashlib.sha256(args.weights.read_bytes()).hexdigest() != SHA[weight]:
        raise ValueError("Checkpoint digest mismatch")
    model = GeoCalib(str(args.weights.resolve())).cpu().eval()
    frames = read(args.source)
    if any(frame is None for _, frame in frames):
        raise ValueError("Could not decode all input frames")
    height, width = frames[0][1].shape[:2]
    if any(frame.shape[:2] != (height, width) for _, frame in frames):
        raise ValueError("All images must share native size")
    if 0 < args.long_edge < max(width, height):
        scale = args.long_edge / max(width, height)
        small = (round(width * scale), round(height * scale))
        frames = [
            (label, cv2.resize(frame, small, interpolation=cv2.INTER_AREA))
            for label, frame in frames
        ]
    images = torch.stack(
        [
            torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            .permute(2, 0, 1)
            .float()
            .div_(255.0)
            for _, frame in frames
        ]
    )
    writer = None
    modes = ["shared", "independent"] if args.mode == "both" else [args.mode]
    for mode in modes:
        torch.manual_seed(2026)
        start = perf_counter()
        result = model.calibrate(
            images, camera_model=args.variant, shared_intrinsics=mode == "shared"
        )
        seconds = perf_counter() - start
        camera = result["camera"]
        rows = camera._data.cpu().numpy().copy()
        del camera, result
        # The wrapper pads its fixed-width storage. A one-term radial lens
        # uses column 6 only, even if column 7 also contains a nonzero value.
        if args.variant != "radial":
            rows[:, 7] = 0.0
        rows[:, [0, 2, 4]] *= width / images.shape[-1]
        rows[:, [1, 3, 5]] *= height / images.shape[-2]
        if not np.isfinite(rows).all():
            raise ValueError("Nonfinite estimate")
        if mode == "shared":
            np.testing.assert_allclose(rows, np.repeat(rows[:1], len(rows), axis=0), rtol=1e-5)
        print(
            args.label,
            args.variant,
            mode,
            seconds,
            np.median(rows, axis=0),
            file=sys.stderr,
            flush=True,
        )
        for (label, _), values in zip(frames, rows, strict=True):
            row = dict(
                dataset=args.label,
                variant=args.variant,
                mode=mode,
                frame=label,
                width=width,
                height=height,
                fx=values[2],
                fy=values[3],
                cx=values[4],
                cy=values[5],
                k1=values[6],
                k2=values[7],
                seconds_12=round(seconds, 5),
            )
            if writer is None:
                writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
