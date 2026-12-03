"""GTSRB from a Zenodo mirror, in the layout torchvision's GTSRB loader reads.

torchvision downloads GTSRB only from sid.erda.dk, which refused connections in December 2026.
Zenodo record 13741936 has the same images, repackaged as PNGs (the widely used Kaggle layout):
39,209 training and 12,630 test images, the same counts and file names as the original release.
This script downloads that zip (checking its MD5) and writes, under <root>/gtsrb:
    GTSRB/Training/<class, 5 digits>/<original name>.ppm
    GTSRB/Final_Test/Images/<number>.ppm
    GT-final_test.csv            (Filename;ClassId, as in the original)
PNG and PPM are both lossless, so the pixels are unchanged. The result is built in a temporary
folder and moved into place at the end, so an interrupted run never leaves a half-built dataset
that torchvision would accept.

Usage: python gtsrb_from_zenodo.py <datasets root> [--zip already-downloaded data.zip]
"""
import argparse
import csv
import hashlib
import io
import shutil
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

URL = "https://zenodo.org/api/records/13741936/files/data.zip/content"
MD5 = "7faafd0d78d831c7eb4d555641a83a62"
N_TRAIN, N_TEST, N_CLASSES = 39209, 12630, 43


def download(dest):
    print(f"Downloading {URL} (320 MB)")
    with urllib.request.urlopen(URL, timeout=60) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def to_ppm(z, name, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.open(io.BytesIO(z.read(name))).convert("RGB").save(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--zip", help="use this data.zip instead of downloading it")
    args = p.parse_args()

    base = Path(args.root) / "gtsrb"
    if (base / "GTSRB" / "Training").is_dir() and (base / "GTSRB" / "Final_Test" / "Images").is_dir():
        print(f"GTSRB already in {base}")
        return
    base.mkdir(parents=True, exist_ok=True)
    zpath = Path(args.zip) if args.zip else base / "zenodo_data.zip"
    if not zpath.exists():
        download(zpath)
    if md5(zpath) != MD5:
        raise SystemExit(f"MD5 mismatch for {zpath}; delete it and retry")

    tmp = base / "_building"
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zpath) as z:
        train = [n for n in z.namelist() if n.startswith("Train/") and n.endswith(".png")]
        for i, name in enumerate(train):
            _, cls, fname = name.split("/")
            to_ppm(z, name, tmp / "GTSRB" / "Training" / f"{int(cls):05d}" / fname.replace(".png", ".ppm"))
            if i % 10000 == 0:
                print(f"  train {i}/{len(train)}")
        rows = list(csv.DictReader(io.TextIOWrapper(z.open("Test.csv"), encoding="utf-8")))
        with open(tmp / "GT-final_test.csv", "w", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["Filename", "ClassId"])
            for row in rows:
                name = "Test/" + row["Path"].rsplit("/", 1)[-1]
                fname = Path(name).name.replace(".png", ".ppm")
                to_ppm(z, name, tmp / "GTSRB" / "Final_Test" / "Images" / fname)
                w.writerow([fname, int(row["ClassId"])])

    counts = Counter(int(row["ClassId"]) for row in rows)
    if len(train) != N_TRAIN or len(rows) != N_TEST or len(counts) != N_CLASSES:
        raise SystemExit(f"unexpected sizes: {len(train)} train, {len(rows)} test, {len(counts)} classes")
    for item in tmp.iterdir():
        shutil.rmtree(base / item.name, ignore_errors=True)
        item.rename(base / item.name)
    tmp.rmdir()
    if not args.zip:
        zpath.unlink()
    print(f"GTSRB ready in {base}: {len(train)} train, {len(rows)} test images, {len(counts)} classes")


if __name__ == "__main__":
    main()
