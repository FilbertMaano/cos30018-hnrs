import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

import config


def get_dataloaders(batch_size=None):
    """Load MNIST and split it into train, validation, and test DataLoaders."""
    if batch_size is None:
        batch_size = config.DEFAULT_BATCH_SIZE

    config.ensure_dirs()

    transform = transforms.ToTensor()  # scales pixels from 0-255 to 0.0-1.0

    train_full = datasets.MNIST(
        config.DATA_DIR, train=True, download=True, transform=transform
    )
    test_set = datasets.MNIST(
        config.DATA_DIR, train=False, download=True, transform=transform
    )

    val_size = int(len(train_full) * 0.1)
    train_size = len(train_full) - val_size

    # Fixed seed
    generator = torch.Generator().manual_seed(config.RANDOM_SEED)
    train_set, val_set = random_split(
        train_full, [train_size, val_size], generator=generator
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders()
    print(
        f"train={len(train_loader.dataset)}  "
        f"val={len(val_loader.dataset)}  test={len(test_loader.dataset)}"
    )
