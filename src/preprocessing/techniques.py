import cv2
import numpy as np


def to_gray(image):
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def invert(image):
    """Flip pixel values: dark-on-light becomes light-on-dark."""
    return cv2.bitwise_not(image)


def threshold_fixed(image, value=127):
    """Global threshold. Output: white digit on black background (0/255)."""
    gray = cv2.GaussianBlur(to_gray(image), (5, 5), 0)
    _, result = cv2.threshold(gray, value, 255, cv2.THRESH_BINARY_INV)
    return result


def threshold_otsu(image):
    """Otsu's method picks the threshold automatically per image."""
    gray = cv2.GaussianBlur(to_gray(image), (5, 5), 0)
    _, result = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return result


def threshold_adaptive(image, block_size=31, c=10):
    """Adaptive threshold: picks a separate cutoff for each small region.
    Handles uneven lighting. Output: white digit on black background.
    """
    gray = cv2.GaussianBlur(to_gray(image), (5, 5), 0)
    return cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size, c
    )


def remove_small_blobs(binary, min_area=30):
    """Removes small white specks from a binary (0/255) image."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary)
    for i in range(1, n):  # 0 is the background
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == i] = 255
    return cleaned


def threshold_adaptive_clean(image, block_size=51, c=15, min_area=100):
    """Adaptive threshold followed by small-speck removal.
      c=15 and block_size=51 were tuned to reduce background noise compared to the adaptive."""
    result = threshold_adaptive(image, block_size, c)
    return remove_small_blobs(result, min_area)


def denoise_median(image, ksize=3):
    """Median blur removes salt-and-pepper style specks."""
    return cv2.medianBlur(image, ksize)

def crop_and_center(binary, size=28, digit_size=20):
    """
    Crop a binary (0/255, white digit on black) image to the digit's bounding box,
    scale it so the longest side is digit_size px (keeping aspect ratio),
    and centre it on a size x size canvas. This matches MNIST's layout
    (20x20 digit with ~4px padding).
    """
    coords = cv2.findNonZero(binary)
    if coords is None:  # nothing left after thresholding
        return np.zeros((size, size), dtype=np.uint8)

    x, y, w, h = cv2.boundingRect(coords)
    digit = binary[y:y + h, x:x + w]

    scale = digit_size / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    digit = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((size, size), dtype=np.uint8)
    x_off = (size - new_w) // 2
    y_off = (size - new_h) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = digit
    return canvas

