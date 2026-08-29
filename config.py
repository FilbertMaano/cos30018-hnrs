import os

DATA_DIR = "data"
IMAGE_SIZE = 28

DEFAULT_BATCH_SIZE = 64
RANDOM_SEED = 42


def ensure_dirs():
    """Create the project's folders if they don't exist yet."""
    os.makedirs(DATA_DIR, exist_ok=True)
