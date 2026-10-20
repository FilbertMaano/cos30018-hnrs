import collections
import csv
import hashlib
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torchvision import datasets

import config
import dataset
from preprocess import INK_THRESHOLD, center_like_mnist

# each source names its folders differently, so map them onto our symbols.
# every symbol uses every source that has it, so no class comes from one
# dataset alone
XAINANO = {"(": "(", ")": ")", "+": "+", "-": "-", "times": "×"}
SAGYAM = {"add": "+", "sub": "-", "mul": "×", "div": "÷"}
HASYV2 = {"+": "+", "-": "-", "\\times": "×", "\\div": "÷", "\\ast": "×"}

# xainano's "div" folder is left out, about half of it is forward slashes

OUT_DIR = config.MATH_SYMBOLS_DIR
IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp")


def to_mnist_style(path):
    """Load an image and centre its writing in a 28x28 image, the way MNIST is."""
    pixels = np.array(Image.open(path).convert("L"))

    # the border is background, so a bright border means dark writing on light
    # paper, and MNIST is the other way around
    border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    if border.mean() > 127:
        pixels = 255 - pixels

    return center_like_mnist(pixels)


def find_source_files():
    """List every image to read, as (path, symbol) pairs."""
    files = []

    # xainano and sagyam store each symbol in its own folder
    for folder, mapping in (
        (os.path.join(config.DATA_DIR, "xainano", "extracted_images"), XAINANO),
        (os.path.join(config.DATA_DIR, "sagyam"), SAGYAM),
    ):
        for name, symbol in mapping.items():
            path = os.path.join(folder, name)
            if not os.path.isdir(path):
                continue
            # skip anything that is not an image, such as .DS_Store
            files += [
                (os.path.join(path, f), symbol)
                for f in sorted(os.listdir(path))
                if f.lower().endswith(IMAGE_TYPES)
            ]

    # hasyv2 lists its labels in a csv instead
    labels_file = os.path.join(config.DATA_DIR, "hasyv2", "hasy-data-labels.csv")
    if os.path.isfile(labels_file):
        with open(labels_file) as handle:
            for row in csv.DictReader(handle):
                if row["latex"] in HASYV2:
                    path = os.path.join(config.DATA_DIR, "hasyv2", row["path"])
                    files.append((path, HASYV2[row["latex"]]))

    return files


def load_images(files):
    """Convert every image, dropping the duplicates and the blanks.

    Hashing the converted image, and only which pixels are written on, means
    the same drawing counts once however it was saved or shaded.
    """
    images = []
    symbols = []
    # one set per symbol, so one symbol cannot hide another drawn the same way
    seen = collections.defaultdict(set)
    skipped = collections.Counter()

    for path, symbol in files:
        converted = to_mnist_style(path)
        if converted is None:
            skipped["blank"] += 1
            continue

        fingerprint = hashlib.md5((converted > INK_THRESHOLD).tobytes()).digest()
        if fingerprint in seen[symbol]:
            skipped["duplicate"] += 1
            continue

        seen[symbol].add(fingerprint)
        images.append(converted)
        symbols.append(symbol)

    return images, symbols, skipped


def split_and_save(images, labels):
    """Split into 90% training and 10% test, then save.

    Only two parts, because dataset.py takes the validation set out of the
    training data afterwards, the same way it does for MNIST.
    """
    # stratify, so each part keeps the same mix of symbols
    train, test = train_test_split(
        range(len(labels)),
        test_size=0.1,
        stratify=labels,
        random_state=config.RANDOM_SEED,
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    for name, indices in (("train", train), ("test", test)):
        torch.save(
            {
                "images": torch.from_numpy(np.stack([images[i] for i in indices])),
                "labels": torch.tensor([labels[i] for i in indices]),
            },
            os.path.join(OUT_DIR, f"{name}.pt"),
        )
    return {"train": train, "test": test}


def save_samples(images, labels, path):
    """Save a few images of each symbol, so the conversion can be checked by eye."""
    # picked at random, because the files are read one source at a time and the
    # first few of each symbol would all come from the same dataset
    chooser = random.Random(config.RANDOM_SEED)
    found = sorted(set(labels))
    columns = 8
    figure, axes = plt.subplots(
        len(found), columns, figsize=(columns, len(found)), squeeze=False
    )

    for row, label in enumerate(found):
        rows_for_label = [i for i, value in enumerate(labels) if value == label]
        picks = chooser.sample(rows_for_label, min(columns, len(rows_for_label)))
        for column in range(columns):
            panel = axes[row][column]
            panel.axis("off")
            if column < len(picks):
                panel.imshow(images[picks[column]], cmap="gray", vmin=0, vmax=255)
        axes[row][0].set_title(
            dataset.CLASSES["math_symbols"][label], loc="left", fontsize=9
        )

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def make_symbol_folder():
    """Fill data/symbol_folder with 20 test images of each symbol.

    The app builds numbers and expressions from these images. Test images
    only, so the models have never seen them.
    """
    mnist = datasets.MNIST(config.DATA_DIR, train=False, download=True)
    operators = torch.load(os.path.join(OUT_DIR, "test.pt"))
    images = torch.cat([mnist.data, operators["images"]]).numpy()
    labels = torch.cat([mnist.targets, operators["labels"]]).numpy()

    # one subfolder per symbol, such as data/symbol_folder/7/
    for label, symbol in enumerate(dataset.CLASSES["math_symbols"]):
        folder = os.path.join(config.SYMBOL_FOLDER, symbol)
        os.makedirs(folder, exist_ok=True)
        for number, index in enumerate(np.flatnonzero(labels == label)[:20]):
            Image.fromarray(images[index]).save(os.path.join(folder, f"{number}.png"))


def main():
    config.ensure_dirs()
    classes = dataset.CLASSES["math_symbols"]

    files = find_source_files()

    # a missing download would leave a symbol with no images at all, and the
    # models would silently never be able to predict it
    found = {symbol for _, symbol in files}
    missing = [symbol for symbol in classes[10:] if symbol not in found]
    if missing:
        raise SystemExit(f"no images found for {' '.join(missing)}, see the README")

    print(f"reading {len(files)} images from three sources")

    images, symbols, skipped = load_images(files)
    print(
        f"kept {len(images)}, dropped {skipped['duplicate']} duplicates "
        f"and {skipped['blank']} blank images"
    )

    labels = [classes.index(symbol) for symbol in symbols]
    splits = split_and_save(images, labels)

    # show how many images each symbol ended up with
    counts = collections.Counter(labels)
    print(f"\n{'symbol':>7}{'images':>8}")
    for label in sorted(counts):
        print(f"{classes[label]:>7}{counts[label]:>8}")
    print(
        f"\ntrain={len(splits['train'])}  test={len(splits['test'])}  "
        f"saved to {OUT_DIR}/"
    )

    samples = os.path.join(config.RESULTS_DIR, "math_symbols_samples.png")
    save_samples(images, labels, samples)
    print(f"sample images saved to {samples}")

    make_symbol_folder()
    print(f"single-symbol images saved to {config.SYMBOL_FOLDER}/")


if __name__ == "__main__":
    main()
