"""Sample original ETH3D SLAM monocular archives. Fetch only needed byte ranges."""

import argparse
import hashlib
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

BASE = "https://eth3d.ethz.ch/data/slam/datasets/"
NAMES = Path(__file__).with_name("training.txt").read_text().splitlines()


CHALLENGE = Path(__file__).with_name("challenge.txt").read_text().splitlines()


class Remote:
    """Seekable, read-only HTTP range reader used by zipfile."""

    def __init__(self, url):
        self.http = requests.Session()
        self.url = url
        self.pos = 0
        self.first = self.size = 0
        self.block = b""
        self._read("bytes=-65536")

    def _read(self, header):
        for retry in range(4):
            try:
                with self.http.get(
                    self.url,
                    headers={"Range": header, "Accept-Encoding": "identity"},
                    timeout=50,
                    stream=True,
                ) as reply:
                    if reply.status_code != 206:
                        raise OSError(f"HTTP {reply.status_code}, need byte ranges")
                    interval, length = reply.headers["Content-Range"].split("/")
                    first, last = map(int, interval.split(" ")[1].split("-"))
                    block = reply.content
                    if len(block) != last - first + 1 or (self.size and self.size != int(length)):
                        raise OSError("Source changed or incomplete reply")
                    self.first, self.size, self.block = first, int(length), block
                    return
            except (requests.RequestException, OSError):
                if retry == 3:
                    raise
                time.sleep(2**retry)

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        if self.pos < 0:
            raise OSError("Cannot seek before start of archive")
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        start = self.pos
        end = self.size if n < 0 else min(start + n, self.size)
        if end <= start:
            return b""
        if end - start > 16 * 1024 * 1024:
            raise ValueError("Unexpectedly large ZIP request")
        if not self.first <= start < end <= self.first + len(self.block):
            stop = min(self.size, max(start + 640 * 1024, end))
            self._read(f"bytes={start}-{stop - 1}")
            if self.first != start:
                raise OSError("Unexpected range")
        self.pos = end
        return self.block[start - self.first : end - self.first]


def prepare(root, name, local=False):
    url = BASE + name + "_mono.zip"
    source = root / (name + "_mono.zip") if local else Remote(url)
    destination = root / "inputs" / name
    ref = root / "refs" / (name + ".json")
    destination.mkdir(parents=True, exist_ok=True)
    ref.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(source) as archive:
            files = sorted(
                (
                    p
                    for p in archive.namelist()
                    if p.startswith(name + "/rgb/") and p.endswith(".png")
                ),
                key=lambda p: float(Path(p).stem),
            )
            if len(files) < 32:
                raise ValueError(f"Unexpected image count {len(files)} for {name}")
            intrinsics = list(map(float, archive.read(name + "/calibration.txt").split()))
            if len(intrinsics) != 4:
                raise ValueError("Expected four pinhole parameters")
            digest = hashlib.sha256()
            indices = np.rint(np.linspace(0, len(files) - 1, 32)).astype(int).tolist()
            for i, j in enumerate(indices):
                member = archive.getinfo(files[j])
                if member.file_size > 8388608:
                    raise ValueError("Unexpected image size")
                frame = archive.read(member)
                digest.update(frame)
                (destination / f"{i:03d}.png").write_bytes(frame)
            record = dict(
                name=name,
                url=url,
                count=len(files),
                indices=indices,
                sha256=digest.hexdigest(),
                params=intrinsics + [0.0, 0.0],
            )
            ref.write_text(json.dumps(record, indent=2) + "\n")
            print(name, len(files), record["sha256"][:8], flush=True)
    finally:
        if not local:
            source.http.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--sequence", choices=NAMES + CHALLENGE)
    p.add_argument("--challenge", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--local", action="store_true", help="Read full archives already in ROOT")
    args = p.parse_args()
    jobs = [args.sequence] if args.sequence else (CHALLENGE if args.challenge else NAMES)
    with ThreadPoolExecutor(args.jobs) as pool:
        results = [pool.submit(prepare, args.root, name, args.local) for name in jobs]
        for r in results:
            r.result()


if __name__ == "__main__":
    main()
