import argparse
import os

import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms

import config

CLASSES = {
    "mnist": "0123456789",
    "math_symbols": "0123456789()+-×÷",
}


class SavedSymbols(Dataset):
    """28x28 symbol images saved by prepare_math_symbols.py or
    prepare_segmentation.py.

    Returns a PIL image and a label, the same as torchvision's MNIST, so they
    can share the same transforms.
    """

    def __init__(self, path, transform):
        if not os.path.isfile(path):
            raise SystemExit(f"{path} is missing, see the README for the data steps")
        saved = torch.load(path, weights_only=True)
        self.images = saved["images"]
        self.labels = saved["labels"]
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = Image.fromarray(self.images[index].numpy(), mode="L")
        return self.transform(image), int(self.labels[index])


def thicken(image):
    """Make every stroke about two pixels wider, like a thicker pen."""
    return torch.nn.functional.max_pool2d(image, kernel_size=3, stride=1, padding=1)


def get_transforms(augment=False):
    """Prepare images, augment training images if requested."""
    transform = transforms.ToTensor()  # scales pixels from 0-255 to 0.0-1.0

    train_transform = transform
    if augment:
        train_transform = transforms.Compose(
            [
                # slight rotations, shifts, and zoom
                transforms.RandomAffine(
                    degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)
                ),
                transform,
                # half the time a thicker pen, so pen width is not a clue
                transforms.RandomApply([transforms.Lambda(thicken)], p=0.5),
            ]
        )

    return train_transform, transform


def build_set(dataset_name, split, transform):
    """Build the training or test set for one dataset.

    The digits always come from MNIST. The math_symbols dataset adds the six
    operators on top, which take labels 10 to 15, and its training set also
    has the symbols cut out of the expressions.
    """
    mnist = datasets.MNIST(
        config.DATA_DIR, train=(split == "train"), download=True, transform=transform
    )
    if dataset_name == "mnist":
        return mnist

    parts = [
        mnist,
        SavedSymbols(os.path.join(config.MATH_SYMBOLS_DIR, f"{split}.pt"), transform),
    ]
    if split == "train":
        crops = os.path.join(config.SEGMENTATION_DIR, "crops.pt")
        parts.append(SavedSymbols(crops, transform))
    return ConcatDataset(parts)


def get_dataloaders(batch_size=None, augment=False, dataset_name="mnist"):
    """Return training, validation and test batches for one dataset.

    With augment=True the training images are randomly shifted, rotated and
    scaled each epoch. Validation and test images are always left alone.
    """
    if dataset_name not in CLASSES:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    if batch_size is None:
        batch_size = config.DEFAULT_BATCH_SIZE

    config.ensure_dirs()
    train_transform, transform = get_transforms(augment)

    train_full = build_set(dataset_name, "train", train_transform)
    test_set = build_set(dataset_name, "test", transform)

    val_size = int(len(train_full) * 0.1)
    train_size = len(train_full) - val_size

    # fixed seed
    generator = torch.Generator().manual_seed(config.RANDOM_SEED)
    train_set, val_set = random_split(
        train_full, [train_size, val_size], generator=generator
    )

    if augment:
        # the validation set shares this data, so rebuild it without augmentation
        plain = build_set(dataset_name, "train", transform)
        val_set = Subset(plain, val_set.indices)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check dataset loading and split sizes."
    )
    parser.add_argument("--dataset", choices=list(CLASSES), default="mnist")
    args = parser.parse_args()
    train_loader, val_loader, test_loader = get_dataloaders(dataset_name=args.dataset)
    print(
        f"train={len(train_loader.dataset)}  "
        f"val={len(val_loader.dataset)}  test={len(test_loader.dataset)}"
    )
