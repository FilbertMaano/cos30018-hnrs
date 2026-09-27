import cv2
import numpy as np
from .techniques import binarize_adaptive_clean, center_digit


def preprocess_adaptive_binarized(image):
    """
    updated pipeline: grayscale -> adaptive threshold + speck removal -> resize -> normalize.
    Output: 28x28 float32 array in [0, 1], white digit on black (MNIST style).
    """
    binary = binarize_adaptive_clean(image)
    resized = cv2.resize(binary, (28, 28), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0

def preprocess_adaptive_centered(image):
    """
    Pipeline with centering: adaptive threshold + speck removal -> crop to digit
    -> scale to 20x20 -> centre in 28x28 -> normalize.
    Output: 28x28 float32 in [0, 1], white digit on black (MNIST style).
    """
    binary = binarize_adaptive_clean(image)
    centered = center_digit(binary)
    return centered.astype(np.float32) / 255.0


