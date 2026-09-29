import cv2
import numpy as np
from .techniques import binarize_adaptive_clean, center_digit


def preprocess(image, center=True):
    """
    Final pipeline: grayscale -> adaptive threshold + speck removal
    -> (crop to digit -> scale to 20x20 -> centre in 28x28) or plain resize
    -> normalize.
    Output: 28x28 float32 in [0, 1], white digit on black (MNIST style).
    """
    binary = binarize_adaptive_clean(image)

    if center:
        out = center_digit(binary)
    else:
        out = cv2.resize(binary, (28, 28), interpolation=cv2.INTER_AREA)

    return out.astype(np.float32) / 255.0


