import cv2
import numpy as np


def preprocess_basic(image):
    """
    Basic preprocessing pipeline: grayscale -> resize to 28x28 -> normalize.

    Args:
        image: input image as a numpy array (can be color or grayscale,
               any size). This is what cv2.imread() gives you.

    Returns:
        A 28x28 numpy array of float32 values in range [0, 1].
    """
    # 1. Grayscale (only convert if it's a color image)
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2. Resize to 28x28 (MNIST's format)
    image = cv2.resize(image, (28, 28), interpolation=cv2.INTER_AREA)

    # 3. Normalize pixel values from [0,255] to [0,1]
    image = image.astype(np.float32) / 255.0

    return image