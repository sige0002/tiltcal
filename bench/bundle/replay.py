"""Check archived vs release predictions, excluding only elapsed time."""

import argparse
import json
from pathlib import Path


def files(folder):
    return {p.relative_to(folder) for p in folder.glob("*/*/*.json")}


def read(path):
    d = json.loads(path.read_text())
    del d["elapsed_s"]
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("release", type=Path)
    args = p.parse_args()
    original = files(args.original)
    assert files(args.release) == original
    assert len(original) == 82 + 2 * 25 + 2 * 13
    changes = [
        str(k) for k in sorted(original) if read(args.original / k) != read(args.release / k)
    ]
    if changes:
        raise ValueError(f"Changed predictions: {changes}")
    print(len(original), "identical records except elapsed time")


if __name__ == "__main__":
    main()
