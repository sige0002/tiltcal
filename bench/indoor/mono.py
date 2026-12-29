"""TUM MonoVO raw FOV clips. Decompress selected JPEGs from the stored inner ZIP."""

import argparse
import hashlib
import json
import struct
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
from prepare import Remote

NAMES = [f"sequence_{i:02d}" for i in range(1, 51)]


class Slice:
    """Read a member of an outer ZIP as a seekable file, even over HTTP."""

    def __init__(self, raw, member):
        if member.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Nested ZIP must be stored")
        raw.seek(member.header_offset)
        header = raw.read(30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError("Invalid nested ZIP offset")
        self.start = member.header_offset + 30 + sum(struct.unpack("<HH", header[-4:]))
        self.raw = raw
        self.size = member.file_size
        self.pos = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        if self.pos < 0:
            raise OSError("Invalid seek")
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0:
            return b""
        self.raw.seek(self.pos + self.start)
        b = self.raw.read(n)
        self.pos += len(b)
        return b


def prepare(root, name, local):
    url = f"https://cvg.cit.tum.de/mono/dataset/{name}.zip"
    raw = open(root / (name + ".zip"), "rb") if local else Remote(url)
    dest = root / "inputs" / name
    dest.mkdir(exist_ok=True, parents=True)
    ref = root / "refs" / (name + ".json")
    ref.parent.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256()
    try:
        with zipfile.ZipFile(raw) as z:
            calib = z.read(name + "/camera.txt").decode().splitlines()
            intrinsic = list(map(float, calib[0].split()))
            w, h = map(int, calib[1].split())
            if len(intrinsic) != 5 or max(intrinsic[:4]) > 1:
                raise ValueError("Expected a relative FOV model")
            with zipfile.ZipFile(Slice(raw, z.getinfo(name + "/images.zip"))) as images:
                files = sorted(
                    f for f in images.namelist() if f.lower().endswith((".jpg", ".jpeg"))
                )
                count = len(files)
                if count < 360:
                    raise ValueError(f"{name} has only {count} frames")
                indices = (
                    np.rint(np.linspace(0, 359, 32)).astype(int) + (count - 360) // 2
                ).tolist()
                for i, j in enumerate(indices):
                    info = images.getinfo(files[j])
                    if info.file_size > 8388608:
                        raise ValueError("Unexpected image size")
                    b = images.read(info)
                    digest.update(b)
                    gray = cv.imdecode(
                        np.frombuffer(b, np.uint8),
                        cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION,
                    )
                    if gray is None or gray.shape != (h, w):
                        raise ValueError("Cannot decode frame")
                    if not cv.imwrite(str(dest / f"{i:03d}.png"), gray):
                        raise OSError("Cannot write frame")
        fx, fy, cx, cy, omega = intrinsic
        record = dict(
            name=name,
            url=url,
            count=count,
            indices=indices,
            sha256=digest.hexdigest(),
            params=[fx * w, fy * h, cx * w - 0.5, cy * h - 0.5, omega],
            width=w,
            height=h,
        )
        ref.write_text(json.dumps(record, indent=2) + "\n")
        print(name, count, record["sha256"][:8], flush=True)
    finally:
        if local:
            raw.close()
        else:
            raw.http.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--sequence", choices=NAMES)
    p.add_argument("--even", action="store_true", help="Use the even-numbered set instead of odd")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--local", action="store_true", help="Use full archives in ROOT")
    args = p.parse_args()
    with ThreadPoolExecutor(args.jobs) as pool:
        results = [
            pool.submit(prepare, args.root, n, args.local)
            for n in ([args.sequence] if args.sequence else NAMES[int(args.even) :: 2])
        ]
        for r in results:
            r.result()


if __name__ == "__main__":
    main()
