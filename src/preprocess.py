import numpy as np
from PIL import Image

import config

BOX_SIZE = 20  # MNIST digits fit in a 20x20 box
INK_THRESHOLD = 50  # brighter than this is writing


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
