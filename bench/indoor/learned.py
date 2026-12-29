"""Separate optional control. Use the authors' AnyCalib predictor, unmodified."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from anycalib import AnyCalib
from networks import ANY as LENSES
from networks import MODEL, SHA256, validate
from PIL import Image


@torch.no_grad()
def run(model, path, family, batch, device):
    frames = sorted(path.glob("*.png"))
    if len(frames) != 32:
        raise ValueError(f"Need 32 PNGs in {path}")
    predictions = []
    for j in range(0, len(frames), batch):
        arrays = [np.asarray(Image.open(p).convert("RGB")) for p in frames[j : j + batch]]
        images = torch.from_numpy(np.stack(arrays)).to(device=device, dtype=torch.float32)
        result = model.predict(images.permute(0, 3, 1, 2) / 255, cam_id=family)
        for estimate in result["intrinsics"]:
            v = estimate.cpu().numpy().astype(float)
            # AnyCalib uses 0.5 for the upper-left pixel center.
            v[2:4] -= 0.5
            predictions.append(v.tolist() if np.isfinite(v).all() and min(v[:2]) > 0 else None)
    return dict(model="anycalib_gen", family=family, frames=predictions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--groups", choices=LENSES, default=list(LENSES), nargs="+")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument(
        "--variant", choices=["neural", "ucm-gen", "ucm-dist", "pinhole"], default="neural"
    )
    args = p.parse_args()
    if args.device.startswith("cuda"):
        torch.cuda.mem_get_info()
        torch.zeros(1, device=args.device)
    torch.set_num_threads(1)
    torch.manual_seed(1)
    np.random.seed(1)
    print("torch", torch.__version__, flush=True)
    with args.weights.open("rb") as f:
        sha = hashlib.sha256()
        for data in iter(lambda: f.read(1 << 20), b""):
            sha.update(data)
    print("weights", sha.hexdigest(), flush=True)
    if sha.hexdigest() != SHA256[MODEL[args.variant]]:
        p.error("Expected the pinned upstream weights for this variant")
    torch.set_num_threads(4)
    model = AnyCalib()
    torch.set_num_threads(1)
    model.load_state_dict(
        torch.load(args.weights, map_location="cpu", weights_only=True, mmap=True),
        strict=True,
        assign=True,
    )
    model.eval().to(args.device)
    for group in args.groups:
        dest = args.root / group / args.variant
        family = "ucm" if args.variant.startswith("ucm") else LENSES[group]
        dest.mkdir(exist_ok=True)
        for path in sorted((args.root / group / "inputs").glob("*")):
            if group == "tum" and path.name == "freiburg1_desk":
                continue
            dst = dest / (path.name + ".json")
            if dst.is_file():
                validate(json.loads(dst.read_text()), group, args.variant)
                continue
            torch.manual_seed(1)
            record = run(model, path, family, args.batch, args.device)
            record["model"] = MODEL[args.variant]
            validate(record, group, args.variant)
            assert len(record["frames"]) == 32
            dst.write_text(json.dumps(record, allow_nan=False) + "\n")
            print(group, path.name, flush=True)


if __name__ == "__main__":
    main()
