"""Run a second neural control with shared intrinsics across each complete clip."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from geocalib import GeoCalib
from networks import GEO as FAMILIES
from networks import validate


@torch.no_grad()
def run(model, source, family, device):
    frames = sorted(source.glob("*.png"))
    if len(frames) != 32:
        raise ValueError("Expected 32 images")
    tensor = torch.stack([model.load_image(p) for p in frames]).to(device)
    result = model.calibrate(tensor, camera_model=family, shared_intrinsics=True)
    cam = result["camera"]
    values = [cam.f, cam.c]
    if family != "pinhole":
        values.append(cam.k1.reshape(-1, 1))
    if family == "radial":
        values.append(cam.k2.reshape(-1, 1))
    table = torch.cat(values, -1).cpu().numpy().astype(float)
    if not np.isfinite(table).all():
        return None
    if not np.allclose(table, table[0], atol=1e-4):
        raise ValueError(f"Expected shared intrinsics {table[:3]}")
    return table[0].tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--groups", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        print("Available device memory", torch.cuda.mem_get_info(), flush=True)
        torch.zeros(1, device=args.device)
    torch.manual_seed(1)
    models = {}
    for group in args.groups:
        family = FAMILIES[group]
        weights = "pinhole" if family == "pinhole" else "distorted"
        if weights not in models:
            models[weights] = GeoCalib(weights=weights).eval().to(args.device)
        folder = args.root / group / "shared"
        folder.mkdir(exist_ok=True)
        for path in sorted((folder.parent / "inputs").glob("*")):
            if group == "tum" and path.name == "freiburg1_desk":
                continue
            dest = folder / (path.name + ".json")
            if dest.exists():
                validate(json.loads(dest.read_text()), group, "shared")
                continue
            values = run(models[weights], path, family, args.device)
            dest.write_text(
                json.dumps(dict(weights=weights, family=family, params=values), allow_nan=False)
                + "\n"
            )
            print(group, path.name, flush=True)


if __name__ == "__main__":
    main()
