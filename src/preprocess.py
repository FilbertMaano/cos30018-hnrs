import cv2
import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu

import config

BOX_SIZE = 20  # MNIST digits fit in a 20x20 box
INK_THRESHOLD = 50  # brighter than this is writing
MAX_SIDE = 1000  # larger images are shrunk to this, for speed
SYMBOL_HEIGHT = 21  # median digit height in the segmentation dataset


def to_grayscale(image):
    """Convert a photo or drawing to grayscale, shrinking large images."""
    image = Image.fromarray(np.asarray(image))
    # put a see-through drawing on white paper
    if image.mode in ("RGBA", "LA"):
        paper = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(paper, image.convert("RGBA"))
    image = image.convert("L")
    # shrink large images, keeping their shape
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    return np.array(image)


def even_lighting(gray):
    """Remove shadows and uneven light, so the paper is evenly white."""
    # estimate the blank paper (closing)
    size = max(3, min(gray.shape) // 3)
    kernel = np.ones((size, size), np.uint8)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)

    # divide by it to cancel the lighting
    return cv2.divide(gray, background, scale=255)


def binarize(gray):
    """Turn dark ink on paper into white ink (255) on black (0)."""
    # Otsu's method picks the threshold
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return ink


def typical_symbol_height(ink):
    """The median height of the large pieces of ink."""
    # find each separate piece of ink
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    heights = stats[1:, cv2.CC_STAT_HEIGHT]  # row 0 is the background
    # skip small pieces, such as - and the dots of ÷
    return np.median(heights[heights >= heights.max() / 2])


def fit_to_canvas(ink):
    """Crop to the writing, scale it and centre it on the 64x256 canvas."""
    # start with an empty black canvas
    height, width = config.CANVAS_HEIGHT, config.CANVAS_WIDTH
    canvas = np.zeros((height, width), dtype=np.uint8)

    # crop to the writing
    if not ink.any():
        return canvas  # nothing written
    x, y, w, h = cv2.boundingRect(ink)
    ink = ink[y : y + h, x : x + w]

    # scale symbols to the training size, or smaller to fit
    scale = min(
        SYMBOL_HEIGHT / typical_symbol_height(ink),
        (width - 8) / ink.shape[1],
        (height - 4) / ink.shape[0],
    )
    # resize smoothly (Lanczos)
    new_width = max(1, round(ink.shape[1] * scale))
    new_height = max(1, round(ink.shape[0] * scale))
    resized = Image.fromarray(ink).resize((new_width, new_height), Image.LANCZOS)

    # centre it on the canvas
    top = (height - new_height) // 2
    left = (width - new_width) // 2
    canvas[top : top + new_height, left : left + new_width] = np.array(resized)
    return canvas


def to_canvas(image):
    """Prepare a photo or drawing of one line of writing for segmentation."""
    gray = to_grayscale(image)
    gray = even_lighting(gray)
    ink = binarize(gray)
    return fit_to_canvas(ink)


def center_like_mnist(pixels):
    """Centre a symbol in a 28x28 image, the way MNIST does."""
    # crop to the writing
    rows, columns = np.where(pixels > INK_THRESHOLD)
    if len(rows) == 0:
        return None  # blank image
    pixels = pixels[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]

    # scale the longer side to 20 pixels
    height, width = pixels.shape
    scale = BOX_SIZE / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = np.array(Image.fromarray(pixels).resize(size, Image.LANCZOS))

    # brighten, so thin strokes don't fade to grey
    resized = (resized * (255.0 / max(resized.max(), 1))).clip(0, 255)
    resized = Image.fromarray(resized.astype(np.uint8))

    # paste into the middle of a 28x28 image
    canvas = Image.new("L", (config.IMAGE_SIZE, config.IMAGE_SIZE), 0)
    canvas.paste(
        resized,
        ((config.IMAGE_SIZE - size[0]) // 2, (config.IMAGE_SIZE - size[1]) // 2),
    )
    return np.array(canvas)


def crop_symbols(image, boxes):
    """Cut each box out of the image as a 28x28 MNIST-style crop.

    A box with no writing in it is skipped.
    """
    crops = []
    for x0, y0, x1, y1 in boxes:
        pixels = image[y0:y1, x0:x1]
        # blank the background, cutting just under Otsu's threshold to keep the
        # soft edges of the strokes
        if pixels.max() > pixels.min():
            pixels = np.where(pixels > 0.8 * threshold_otsu(pixels), pixels, 0)
        crop = center_like_mnist(pixels.astype(np.uint8))
        if crop is not None:
            crops.append(crop)
    return crops
