"""Stanford Cars from the Internet Archive, in the layout torchvision's StanfordCars loader reads.

torchvision downloads Stanford Cars from ai.stanford.edu, whose files no longer exist (404 when
checked on 2026-12-04; torchvision 0.15 still tries them, newer versions no longer do). The Internet
Archive saved the four original files on 2022-12-12. This script downloads them from there and
checks each against the MD5 that torchvision 0.15 uses for the original, so the files are the
original ones, byte for byte. It writes, under <root>/stanford_cars:
    devkit/                          cars_meta.mat (196 class names), cars_train_annos.mat, ...
    cars_train/<00001-08144>.jpg     8,144 training images
    cars_test/<00001-08041>.jpg      8,041 test images
    cars_test_annos_withlabels.mat   the test labels
The archives are extracted in a temporary folder, checked against the annotations, and moved into
place at the end, devkit last (torchvision looks for it first). So an interrupted run never leaves a
half-built dataset that torchvision would accept; running it again finishes the job.

Usage: python cars_from_wayback.py <datasets root> [--keep-archives]
A file already in <root>/stanford_cars with the right MD5 is not downloaded again, so the four files
can also be downloaded on another computer and copied there first. The three archives (2 GB) are
deleted at the end unless --keep-archives is given.
"""
import argparse
import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

import scipy.io as sio

WAYBACK = "https://web.archive.org/web/20221212052731id_/https://ai.stanford.edu/~jkrause/"
# name: (path on the original server, MD5 in torchvision 0.15's StanfordCars)
FILES = {
    "car_devkit.tgz": ("cars/car_devkit.tgz", "c3b158d763b6e2245038c8ad08e45376"),
    "cars_train.tgz": ("car196/cars_train.tgz", "065e5b463ae28d29e77c1b4b166cfe61"),
    "cars_test.tgz": ("car196/cars_test.tgz", "4ce7ebf6a94d07f1952d94dd34c4d501"),
    "cars_test_annos_withlabels.mat": ("car196/cars_test_annos_withlabels.mat", "b0a2b23655a3edd16d84508592a98d10"),
}
ARCHIVES = ("car_devkit.tgz", "cars_train.tgz", "cars_test.tgz")
N_TRAIN, N_TEST, N_CLASSES = 8144, 8041, 196


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(base, name, attempts=3):
    """Download one file into base unless it is already there with the right MD5."""
    path, expected = FILES[name]
    dest = base / name
    if dest.exists() and md5(dest) == expected:
        print(f"{name}: already downloaded, MD5 OK")
        return
    part = base / (name + ".part")
    for attempt in range(1, attempts + 1):
        print(f"Downloading {name} from the Internet Archive (attempt {attempt})")
        try:
            with urllib.request.urlopen(WAYBACK + path, timeout=120) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
        except OSError as e:  # URLError, HTTPError and timeouts are all OSErrors
            print(f"  failed: {e}")
            continue
        if md5(part) == expected:
            part.replace(dest)
            print(f"{name}: MD5 OK")
            return
        print(f"  MD5 mismatch for {name}")
    part.unlink(missing_ok=True)
    raise SystemExit(f"Could not download {name} with the right MD5 from {WAYBACK + path}")


def extract(archive, dest):
    """Extract a .tgz, refusing anything but plain files and folders inside dest."""
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            p = Path(m.name)
            if p.is_absolute() or ".." in p.parts or not (m.isfile() or m.isdir()):
                raise SystemExit(f"{archive.name}: unexpected entry {m.name}")
        if hasattr(tarfile, "data_filter"):  # Python 3.12+, and recent 3.8-3.11 releases
            t.extractall(dest, filter="data")
        else:
            t.extractall(dest)


def check(tmp, base):
    """The checks torchvision's loader relies on: every annotated image exists, and nothing else."""
    classes = sio.loadmat(tmp / "devkit" / "cars_meta.mat", squeeze_me=True)["class_names"]
    if len(classes) != N_CLASSES:
        raise SystemExit(f"cars_meta.mat has {len(classes)} classes instead of {N_CLASSES}")
    annotations = {
        "cars_train": sio.loadmat(tmp / "devkit" / "cars_train_annos.mat", squeeze_me=True)["annotations"],
        "cars_test": sio.loadmat(base / "cars_test_annos_withlabels.mat", squeeze_me=True)["annotations"],
    }
    for folder, n in (("cars_train", N_TRAIN), ("cars_test", N_TEST)):
        annos = annotations[folder]
        names = {str(a["fname"]) for a in annos}
        labels = {int(a["class"]) for a in annos}
        on_disk = {p.name for p in (tmp / folder).iterdir()}
        if len(annos) != n or names != on_disk or labels != set(range(1, N_CLASSES + 1)):
            raise SystemExit(f"{folder}: {len(annos)} annotations, {len(on_disk)} files on disk and "
                             f"{len(labels)} classes; expected {n}, the same files, and {N_CLASSES}")
        print(f"{folder}: {n} images in {N_CLASSES} classes, all annotated")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--keep-archives", action="store_true", help="keep the three .tgz files")
    args = p.parse_args()

    base = Path(args.root) / "stanford_cars"
    if (base / "devkit").is_dir():
        print(f"Stanford Cars already in {base}")
        return
    base.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        fetch(base, name)

    # Without devkit/, anything left here comes from an interrupted run: start the build over.
    tmp = base / "_building"
    for leftover in (tmp, base / "cars_train", base / "cars_test"):
        shutil.rmtree(leftover, ignore_errors=True)
    tmp.mkdir()
    for name in ARCHIVES:
        print(f"Extracting {name}")
        extract(base / name, tmp)
    check(tmp, base)
    for name in ("cars_train", "cars_test", "devkit"):  # devkit last: torchvision checks it first
        (tmp / name).rename(base / name)
    shutil.rmtree(tmp)
    if not args.keep_archives:
        for name in ARCHIVES:
            (base / name).unlink()
    print(f"Stanford Cars ready in {base}")


if __name__ == "__main__":
    main()
