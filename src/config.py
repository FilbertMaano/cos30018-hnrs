import os

import torch

DATA_DIR = "data"
MATH_SYMBOLS_DIR = os.path.join(DATA_DIR, "math_symbols")
SEGMENTATION_DIR = os.path.join(DATA_DIR, "segmentation")
SYMBOL_FOLDER = os.path.join(DATA_DIR, "symbol_folder")  # single-symbol images
CHECKPOINT_DIR = "checkpoints"
RESULTS_DIR = "results"
IMAGE_SIZE = 28
CANVAS_HEIGHT, CANVAS_WIDTH = 64, 256  # room for up to 10 symbols on one line

DEFAULT_BATCH_SIZE = 64
RANDOM_SEED = 42


def ensure_dirs():
    """Create the project's folders if they don't exist yet."""
    for folder in (DATA_DIR, CHECKPOINT_DIR, RESULTS_DIR):
        os.makedirs(folder, exist_ok=True)


def get_device():
    """Return the best available device: MPS, then CUDA, then CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
