import csv
import io
import os
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile

import kagglehub
from torchvision import datasets

import config

# kaggle datasets of handwritten math symbols, with the folders we use
XAINANO = ("xainano/handwrittenmathsymbols", ["(", ")", "+", "-", "times"])
SAGYAM = ("sagyamthapa/handwritten-math-symbols", ["add", "sub", "mul", "div"])

# zenodo downloads, more handwritten symbols and real handwritten numbers
HASYV2 = "https://zenodo.org/api/records/259444/files/HASYv2.tar.bz2/content"
HASYV2_SYMBOLS = ["+", "-", "\\times", "\\div", "\\ast"]  # the ones we use
CVL = "https://zenodo.org/api/records/1492173/files/{}/content"
CVL_FILES = ["cvl-strings-train.zip", "cvl-strings-eval.zip"]


def download_mnist():
    """The 70,000 handwritten digits, through torchvision."""
    for train in (True, False):
        datasets.MNIST(config.DATA_DIR, train=train, download=True)


def download_xainano():
    """Brackets, plus, minus and times signs from the CROHME competition."""
    out = os.path.join(config.DATA_DIR, "xainano")
    dataset, folders = XAINANO
    archive = os.path.join(kagglehub.dataset_download(dataset), "data.rar")

    os.makedirs(out, exist_ok=True)
    patterns = [f"extracted_images/{folder}/*" for folder in folders]
    result = subprocess.run(["tar", "-xf", archive, "-C", out, *patterns], check=False)
    if result.returncode != 0:
        raise SystemExit(f"could not unpack {archive}, unpack it into {out}/")


def download_sagyam():
    """Plus, minus, times and divide signs."""
    out = os.path.join(config.DATA_DIR, "sagyam")
    dataset, folders = SAGYAM
    source = os.path.join(kagglehub.dataset_download(dataset), "dataset")
    for folder in folders:
        shutil.copytree(os.path.join(source, folder), os.path.join(out, folder))


def download_hasyv2():
    """HASYv2 handwritten symbols. Only the labels and the symbols we use are kept."""
    out = os.path.join(config.DATA_DIR, "hasyv2")
    archive, _ = urllib.request.urlretrieve(HASYV2)
    with tarfile.open(archive) as tar:
        # the labels say which image is which symbol
        labels = tar.extractfile("hasy-data-labels.csv").read().decode()
        wanted = {"hasy-data-labels.csv"}
        for row in csv.DictReader(io.StringIO(labels)):
            if row["latex"] in HASYV2_SYMBOLS:
                wanted.add(row["path"])

        members = [member for member in tar.getmembers() if member.name in wanted]
        tar.extractall(out, members=members, filter="data")


def download_cvl():
    """CVL handwritten digit strings, scans of real 5 to 7 digit numbers."""
    out = os.path.join(config.DATA_DIR, "cvl")
    os.makedirs(out, exist_ok=True)
    for name in CVL_FILES:
        archive, _ = urllib.request.urlretrieve(CVL.format(name))
        with zipfile.ZipFile(archive) as zip_file:
            zip_file.extractall(out)


def main():
    config.ensure_dirs()

    # skip anything that is already there
    steps = [
        ("MNIST", "MNIST", download_mnist),
        ("xainano", "xainano", download_xainano),
        ("sagyam", "sagyam", download_sagyam),
        ("HASYv2", "hasyv2", download_hasyv2),
        ("CVL digit strings", "cvl", download_cvl),
    ]
    for name, folder, download in steps:
        if os.path.isdir(os.path.join(config.DATA_DIR, folder)):
            print(f"{name}: already downloaded")
            continue
        print(f"downloading {name}...")
        download()

    # count the files in each folder, as a quick check
    for folder in sorted(os.listdir(config.DATA_DIR)):
        path = os.path.join(config.DATA_DIR, folder)
        if os.path.isdir(path):
            count = sum(len(files) for _, _, files in os.walk(path))
            print(f"{folder}: {count:,} files")


if __name__ == "__main__":
    main()
