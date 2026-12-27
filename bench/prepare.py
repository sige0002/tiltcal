"""Recreate the fixed camera splits from the authors' archives. See DATA.md."""

import argparse
import csv
import hashlib
import json
import shutil
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

DEV = {"DellWide", "SamsungGlossyFront"}
HOMOTT = "https://zenodo.org/api/records/14638904/files/HomoTT.zip/content"
TAIL = (4959397627, 4961397627)
TAIL_SHA = "2f8b75f429101d245ba39c424a4d19c48a5a1b736d64266c69bdd0beca920d48"
TUM = "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_nostructure_texture_"
TUM_ARCHIVES = {
    "far": (465, "e4a921052d342fd52fac74509bb75f65149acbda3d31b25f36402041625fdba9"),
    "near_withloop": (
        1682,
        "a06ea57c70e8ea1b2c1b6eb2e5e97066d39c8eba3a78d1f0d544418e0206ef3a",
    ),
}
VIDEO = (
    "https://raw.githubusercontent.com/plumonito/planecalib/"
    "a55ea2fdc5ff05560e14ab66e9c7b8abb1ea3960/datasets/Video1.mp4"
)
VIDEO_SHA = "037878d51162559cf2e2a95fe348564cc2395bd784418f88bfde6ad0decb6389"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(path, url, sha256, span=None, local_zip=None):
    """Verify compressed bytes before unpacking, including all reused cache files."""
    if path.is_file() and digest(path) == sha256:
        return path
    tmp = path.with_name(path.name + ".tmp")
    for attempt in range(3):
        print(f"Fetching {path.name}", flush=True)
        try:
            with tmp.open("wb") as f:
                if local_zip is not None:
                    with local_zip.open("rb") as src:
                        src.seek(span[0])
                        f.write(src.read(span[1] - span[0]))
                else:
                    req = urllib.request.Request(url)
                    if span:
                        req.add_header("Range", f"bytes={span[0]}-{span[1] - 1}")
                    with urllib.request.urlopen(req, timeout=90) as src:
                        if span and src.status != 206:
                            raise ValueError("Server ignored the range request. Use --homott-zip.")
                        shutil.copyfileobj(src, f)
            if digest(tmp) != sha256:
                raise ValueError(f"SHA-256 mismatch for {path}")
            tmp.replace(path)
            return path
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))
        finally:
            tmp.unlink(missing_ok=True)


def sample(folder, dest, names, count):
    frames = sorted(folder.glob("*.png"))
    if len(frames) != count:
        raise ValueError(f"Expected {count} PNGs in {folder}, found {len(frames)}")
    indices = np.rint(np.linspace(0, count - 1, 12)).astype(int)
    dest.mkdir(exist_ok=True, parents=True)
    with dest.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "frame", "source", "sha256"])
        for i in indices:
            frame = frames[i]
            out = dest / frame.name
            if not out.exists() or not out.samefile(frame):
                shutil.copyfile(frame, out)
            writer.writerow([i, frame.name, names[i], digest(frame)])
    if len(list(dest.glob("*.png"))) != 12:
        raise ValueError(f"Unexpected files in {dest}. Use an empty output directory.")
    print(f"{dest} from {count} frames at indices {indices.tolist()}", flush=True)


def prepare_homott(root, split, local_zip):
    ranges = json.loads(Path(__file__).with_name("ranges.json").read_text())
    tail = fetch(root / "tail.bin", HOMOTT, TAIL_SHA, TAIL, local_zip)
    out = root / "HomoTT"
    out.mkdir(exist_ok=True)
    # ZipFile needs the central directory at the original offset. Other scenes
    # stay as holes in this temporary file on sparse-file capable filesystems.
    with tempfile.TemporaryFile(dir=root) as fp:
        fp.seek(TAIL[0])
        fp.write(tail.read_bytes())
        with zipfile.ZipFile(fp) as z:
            meta = z.read("HomoTT/sym_scenes/calib_data.json")
            (out / "calib_data.json").write_bytes(meta)
            calibrations = json.loads(meta)
            if set(ranges) != set(calibrations):
                raise ValueError("Camera IDs differ between ranges.json and HomoTT")
            for camera, entry in ranges.items():
                if split == "dev" and camera not in DEV:
                    continue
                if split == "test" and camera in DEV:
                    continue
                span = (entry["start"], entry["stop"])
                chunk = fetch(
                    root / f"{camera}.zip.part",
                    HOMOTT,
                    entry["sha256"],
                    span,
                    local_zip,
                )
                fp.seek(span[0])
                with chunk.open("rb") as stream:
                    shutil.copyfileobj(stream, fp)
                folder = out / camera
                folder.mkdir(exist_ok=True)
                prefix = f"HomoTT/sym_scenes/{camera}/Book/"
                names = sorted(
                    n for n in z.namelist() if n.startswith(prefix) and not n.endswith("/")
                )
                if len(names) != entry["count"]:
                    raise ValueError(f"Unexpected image count for {camera}")
                ref = calibrations[camera]
                for i, name in enumerate(names):
                    image = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"Cannot decode {name}")
                    if image.shape[0] > image.shape[1]:
                        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
                    if image.shape[:2] != (ref["height"], ref["width"]):
                        raise ValueError(f"Resolution differs from the calibration for {name}")
                    frame = folder / f"{i:03}.png"
                    if not cv2.imwrite(str(frame), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                        raise OSError(f"Cannot write {frame}")
                sample(folder, root / "HomoTT12" / camera, names, entry["count"])


def prepare_tum(root):
    for key, (count, sha) in TUM_ARCHIVES.items():
        archive = fetch(root / f"{key}.tgz", TUM + key + ".tgz", sha)
        folder = root / key
        folder.mkdir(exist_ok=True)
        names = []
        with tarfile.open(archive, mode="r|gz") as tar:
            for member in tar:
                p = Path(member.name)
                if member.isfile() and p.parent.name == "rgb" and p.suffix == ".png":
                    with (
                        tar.extractfile(member) as src,
                        (folder / p.name).open("wb") as dst,
                    ):
                        shutil.copyfileobj(src, dst)
                    names.append(member.name)
        if len(names) != count:
            raise ValueError(f"Unexpected frame count in {archive}")
        sample(folder, root / f"{key}12", sorted(names), count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("cache"))
    parser.add_argument("--split", choices=("dev", "test", "tum", "video", "all"), default="dev")
    parser.add_argument(
        "--homott-zip", type=Path, help="Use a local HomoTT.zip instead of HTTP ranges."
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.split in {"dev", "test", "all"}:
        prepare_homott(args.output, args.split, args.homott_zip)
    if args.split in {"tum", "all"}:
        prepare_tum(args.output)
    if args.split in {"video", "all"}:
        fetch(args.output / "Video1.mp4", VIDEO, VIDEO_SHA)


if __name__ == "__main__":
    main()
