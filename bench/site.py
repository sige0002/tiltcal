"""Generate the static demo from evaluation reports and the CLI example."""

import argparse
import json
from pathlib import Path

from tiltcal.report import html


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("simulation", type=Path)
    p.add_argument("--out", type=Path, default=Path("docs/index.html"))
    args = p.parse_args()
    menu = []
    samples = [
        ("HomoTT · iPhone rear", "IPhoneOldBack"),
        ("HomoTT · Dell wide", "DellWide"),
        ("TUM · Weak motion", "far"),
    ]
    for label, stem in samples:
        data = json.loads((args.reports / f"{stem}.json").read_text())
        if menu:
            menu.append(dict(label=label, data=data))
        else:
            first = data
            menu.append(dict(label=label))
    demo = json.loads(args.simulation.read_text())
    menu.append(dict(label="Synthetic · known truth", data=demo))
    body = html(first, menu)
    args.out.write_text(body, encoding="utf-8")


if __name__ == "__main__":
    main()
