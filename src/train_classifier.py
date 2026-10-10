import argparse
import os
import time

import torch
from torch import nn

import config
import dataset
import models


def compute_accuracy(model, loader, device):
    """Return the fraction of images the model classifies correctly."""
    model.eval()  # evaluation mode
    correct = 0
    total = 0

    # gradients are only needed for training
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run one pass over the training set and return the average loss."""
    model.train()  # training mode
    total_loss = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()  # reset gradients
        outputs = model(images)  # forward pass (make predictions)
        loss = criterion(outputs, labels)  # compute loss (how wrong predictions are)
        loss.backward()  # compute gradients
        optimizer.step()  # adjust learning weights

        total_loss += loss.item()

    return total_loss / len(loader)


def train_model(
    model_name,
    dataset_name="mnist",
    epochs=10,
    learning_rate=0.001,
    batch_size=None,
    augment=False,
    lr_schedule=False,
):
    """Train a model and save the best weights to checkpoints/<dataset>/."""
    config.ensure_dirs()
    device = config.get_device()

    torch.manual_seed(config.RANDOM_SEED)  # so repeated runs give the same result

    if batch_size is None:
        batch_size = config.DEFAULT_BATCH_SIZE

    train_loader, val_loader, test_loader = dataset.get_dataloaders(
        batch_size=batch_size, augment=augment, dataset_name=dataset_name
    )

    classes = dataset.CLASSES[dataset_name]
    model = models.MODELS[model_name](num_classes=len(classes)).to(device)
    num_params = sum(p.numel() for p in model.parameters())

    criterion = nn.CrossEntropyLoss()  # standard loss for multi-class classification
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # lower the learning rate smoothly towards zero, so the last epochs settle
    # instead of bouncing around the best weights
    scheduler = None
    if lr_schedule:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # show the settings for this run before training starts
    print(f"model={model_name}  dataset={dataset_name}  params={num_params:,}")
    print(f"device={device}  classes={len(classes)}")
    print(
        f"epochs={epochs}  lr={learning_rate}  "
        f"batch_size={batch_size}  augment={augment}  lr_schedule={lr_schedule}\n"
    )

    # track the best epoch and record metrics along the way
    best_accuracy = -1.0
    best_state = None
    history = []

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_accuracy = compute_accuracy(model, val_loader, device)

        if scheduler is not None:
            scheduler.step()

        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_accuracy": val_accuracy}
        )
        print(
            f"epoch {epoch}/{epochs}  loss {train_loss:.4f}  val acc {val_accuracy:.4f}"
        )

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            # stored on CPU so the checkpoint loads on any machine
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    training_time = time.time() - start_time

    # compute accuracy of the best model on the test set
    model.load_state_dict(best_state)
    test_accuracy = compute_accuracy(model, test_loader, device)
    print(
        f"\nbest val acc {best_accuracy:.4f}  "
        f"test acc {test_accuracy:.4f}  ({training_time:.0f}s)"
    )

    # each setting is saved separately so the runs can be compared, for
    # example vgg.pt, vgg_aug.pt and vgg_aug_lr.pt
    checkpoint_name = (
        model_name + ("_aug" if augment else "") + ("_lr" if lr_schedule else "")
    )
    folder = os.path.join(config.CHECKPOINT_DIR, dataset_name)
    os.makedirs(folder, exist_ok=True)

    # save the weights, history, and other metrics
    torch.save(
        {
            "model_name": model_name,
            "dataset_name": dataset_name,
            "classes": classes,
            "augment": augment,
            "lr_schedule": lr_schedule,
            "random_seed": config.RANDOM_SEED,
            "state_dict": best_state,
            "val_accuracy": best_accuracy,
            "test_accuracy": test_accuracy,
            "num_params": num_params,
            "training_time": training_time,
            "history": history,
        },
        os.path.join(folder, f"{checkpoint_name}.pt"),
    )


def main():
    parser = argparse.ArgumentParser(description="Train a model.")
    parser.add_argument("--model", choices=list(models.MODELS), default="mlp")
    parser.add_argument("--dataset", choices=list(dataset.CLASSES), default="mnist")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--lr-schedule", action="store_true")
    args = parser.parse_args()

    train_model(
        args.model,
        args.dataset,
        args.epochs,
        args.lr,
        args.batch_size,
        args.augment,
        args.lr_schedule,
    )


if __name__ == "__main__":
    main()
