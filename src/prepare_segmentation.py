import os
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from torchvision import datasets

import config
import dataset
import preprocess
from preprocess import INK_THRESHOLD

OUT_DIR = config.SEGMENTATION_DIR
HEIGHT, WIDTH = config.CANVAS_HEIGHT, config.CANVAS_WIDTH
SIZES = {"train": 20000, "test": 2000}
MAX_SYMBOLS = 10
TOUCH_DISTANCE = 2  # this close or closer counts as touching
TOUCH_CHANCE = 0.1  # chance that two neighbours touch
NOISY_CHANCE = 0.5  # chance that a canvas looks like a photo

# people write operators smaller than digits, and brackets taller
RELATIVE_SIZE = {"+": 0.7, "-": 0.6, "×": 0.7, "÷": 0.7, "(": 1.15, ")": 1.15}


def load_symbols(split):
    """Every 28x28 symbol image for one split, grouped by label."""
    mnist = datasets.MNIST(config.DATA_DIR, train=(split == "train"), download=True)
    operators = torch.load(
        os.path.join(config.MATH_SYMBOLS_DIR, f"{split}.pt"), weights_only=True
    )
    # the digits and operators together in one list
    images = torch.cat([mnist.data, operators["images"]]).numpy()
    labels = torch.cat([mnist.targets, operators["labels"]]).numpy()

    # grouped by symbol, so a random 7 can be picked
    return {label: images[labels == label] for label in np.unique(labels)}


def random_expression(chooser):
    """Return a random one-line expression such as 12+(3×45)."""
    while True:
        terms = []
        # 1 to 3 numbers of up to 4 digits, 1 or 2 numbers more often than 3
        for _ in range(chooser.choice([1, 1, 2, 2, 3])):
            term = str(chooser.randint(0, 10 ** chooser.randint(1, 4) - 1))
            # sometimes a number is in brackets, such as (12)
            if chooser.random() < 0.2:
                term = f"({term})"
            terms.append(term)
            # an operator after each number
            terms.append(chooser.choice("+-×÷"))

        # drop the operator the loop ends on
        text = "".join(terms[:-1])
        # start again if it is too long
        if len(text) <= MAX_SYMBOLS:
            return text


def crop_to_ink(image):
    """Cut away the empty border around a symbol."""
    rows, columns = np.where(image > INK_THRESHOLD)
    return image[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]


def draw_canvas(text, symbols, chooser):
    """Write an expression on a blank canvas.

    Returns the image, the box around each symbol as (left, top, right, bottom)
    in pixels, and whether any two symbols touch.
    """
    # a random handwritten image for each symbol
    classes = dataset.CLASSES["math_symbols"]
    pieces = []
    for character in text:
        pool = symbols[classes.index(character)]
        pieces.append(crop_to_ink(pool[chooser.randrange(len(pool))]))

    # one writer per canvas, so the same size and pen throughout
    scale = chooser.uniform(0.8, 1.4)
    thick_pen = chooser.random() < 0.3

    # usually a small gap between symbols, sometimes touching
    gaps = [
        chooser.randint(-3, 0)
        if chooser.random() < TOUCH_CHANCE
        else chooser.randint(1, 10)
        for _ in range(len(pieces) - 1)
    ]

    # shrink the writing until it fits
    while True:
        resized = []
        for character, piece in zip(text, pieces):
            # each symbol a little bigger or smaller, operators and brackets resized
            size = chooser.uniform(0.9, 1.1) * scale * RELATIVE_SIZE.get(character, 1)
            height, width = piece.shape
            new_size = (max(1, round(width * size)), max(1, round(height * size)))
            piece = np.array(Image.fromarray(piece).resize(new_size))
            if thick_pen:
                piece = ndimage.grey_dilation(piece, size=(2, 2))
            resized.append(piece)
        total = sum(piece.shape[1] for piece in resized) + sum(gaps)
        if total <= WIDTH - 8:
            break
        scale *= 0.9

    # a blank canvas, starting at a random point on the left
    image = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    masks = []
    boxes = []
    x = chooser.randint(4, WIDTH - 4 - total)
    for index, piece in enumerate(resized):
        height, width = piece.shape
        # symbols sit near the middle line
        y = (HEIGHT - height) // 2 + chooser.randint(-4, 4)

        # where symbols overlap, keep the brighter ink
        region = image[y : y + height, x : x + width]
        np.maximum(region, piece, out=region)

        # the box around the symbol, and its pixels for the touching check
        mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        mask[y : y + height, x : x + width] = piece > INK_THRESHOLD
        masks.append(mask)
        boxes.append((x, y, x + width, y + height))

        # move right past the symbol and the gap, never off the left edge
        if index < len(gaps):
            x = max(0, x + width + gaps[index])

    return image, boxes, symbols_touch(masks)


def symbols_touch(masks):
    """Whether any two symbols touch or come within TOUCH_DISTANCE pixels."""
    count = np.sum(masks, axis=0)  # how many symbols cover each pixel
    # grow every other symbol by TOUCH_DISTANCE and check if it reaches this one
    for symbol in masks:
        others = (count - symbol) > 0
        near_others = ndimage.binary_dilation(
            others, structure=np.ones((3, 3)), iterations=TOUCH_DISTANCE
        )
        if (symbol & near_others).any():
            return True
    return False


def add_noise(image, chooser):
    """Make a canvas look like a photo of paper. The boxes stay the same."""
    pixels = image.astype(np.float32) * chooser.uniform(0.6, 1.0)  # faded pen
    pixels = ndimage.gaussian_filter(pixels, sigma=chooser.uniform(0.0, 1.0))  # blur

    # uneven lighting
    ramp = np.linspace(0, chooser.uniform(0, 60), WIDTH)
    if chooser.random() < 0.5:
        ramp = ramp[::-1]
    pixels += ramp

    numbers = np.random.default_rng(chooser.randrange(2**32))
    pixels += numbers.normal(0, chooser.uniform(0, 20), pixels.shape)  # grain

    return pixels.clip(0, 255).astype(np.uint8)


def build_split(split, chooser):
    """Generate every canvas for one split."""
    symbols = load_symbols(split)
    images, texts, boxes, touching, noisy = [], [], [], [], []

    for _ in range(SIZES[split]):
        text = random_expression(chooser)
        image, symbol_boxes, is_touching = draw_canvas(text, symbols, chooser)

        # half the canvases look like photos
        is_noisy = chooser.random() < NOISY_CHANCE
        if is_noisy:
            image = add_noise(image, chooser)

        images.append(image)
        texts.append(text)
        boxes.append(symbol_boxes)
        touching.append(is_touching)
        noisy.append(is_noisy)

    return {
        "images": torch.from_numpy(np.stack(images)),
        "texts": texts,
        "boxes": boxes,
        "touching": torch.tensor(touching),
        "noisy": torch.tensor(noisy),
    }


def cut_symbols(saved):
    """Cut every symbol out of the canvases, for the classifier to train on."""
    classes = dataset.CLASSES["math_symbols"]
    images = []
    labels = []
    for image, boxes, text in zip(
        saved["images"].numpy(), saved["boxes"], saved["texts"]
    ):
        crops = preprocess.crop_symbols(image, boxes)
        # skip the canvas if a symbol was too faint to cut out
        if len(crops) != len(text):
            continue
        images += crops
        labels += [classes.index(symbol) for symbol in text]

    return {
        "images": torch.from_numpy(np.stack(images)),
        "labels": torch.tensor(labels),
    }


def save_samples(saved, path, count=8):
    """Save a few canvases with their boxes."""
    figure, axes = plt.subplots(count, 1, figsize=(6, count * 0.9))
    for row, panel in enumerate(axes):
        panel.imshow(saved["images"][row], cmap="gray", vmin=0, vmax=255)
        for x0, y0, x1, y1 in saved["boxes"][row]:
            # boxes run along pixel edges
            panel.add_patch(
                plt.Rectangle(
                    (x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, color="red"
                )
            )
        panel.set_title(saved["texts"][row], loc="left", fontsize=8)
        panel.axis("off")

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    config.ensure_dirs()
    if not os.path.isfile(os.path.join(config.MATH_SYMBOLS_DIR, "train.pt")):
        raise SystemExit("run prepare_math_symbols.py first, see the README")

    chooser = random.Random(config.RANDOM_SEED)  # same canvases every run
    os.makedirs(OUT_DIR, exist_ok=True)

    # the training canvases, then the test canvases
    for split in SIZES:
        saved = build_split(split, chooser)
        torch.save(saved, os.path.join(OUT_DIR, f"{split}.pt"))

        print(
            f"{split}: {len(saved['texts'])} canvases, "
            f"{saved['touching'].float().mean():.0%} with touching symbols, "
            f"{saved['noisy'].float().mean():.0%} noisy"
        )

        # only the training canvases are cut up, the test ones stay unseen
        if split == "train":
            crops = cut_symbols(saved)
            torch.save(crops, os.path.join(OUT_DIR, "crops.pt"))
            print(f"cut {len(crops['labels'])} symbols out for the classifier")

    # a few test canvases, the last split made
    samples = os.path.join(config.RESULTS_DIR, "segmentation_samples.png")
    save_samples(saved, samples)
    print(f"saved to {OUT_DIR}/, sample canvases in {samples}")


if __name__ == "__main__":
    main()
