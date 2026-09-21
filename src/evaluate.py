import csv
import os

import matplotlib.pyplot as plt
import torch

import config
import models

EVAL_DIR = os.path.join(config.RESULTS_DIR, "evaluation")

RUNS = {
    "no augmentation": ("", "#2a78d6"),
    "with augmentation": ("_aug", "#eb6834"),
}


def load_checkpoint(name):
    """Load everything train.py saved for one model."""
    path = os.path.join(config.CHECKPOINT_DIR, f"{name}.pt")
    return torch.load(path, map_location="cpu")


def score_models():
    """Collect the numbers train.py recorded for every trained model."""
    rows = []
    for architecture in models.MODELS:
        for suffix, _ in RUNS.values():
            name = f"{architecture}{suffix}"
            checkpoint = load_checkpoint(name)
            accuracy = checkpoint["test_accuracy"]
            rows.append(
                {
                    "model": name,
                    "params": checkpoint["num_params"],
                    "epochs": len(checkpoint["history"]),
                    "accuracy": round(accuracy, 4),
                    # errors out of 10,000
                    "errors": round((1 - accuracy) * 10000),
                    "seconds": round(checkpoint["training_time"]),
                }
            )

    return sorted(rows, key=lambda row: row["accuracy"])


def write_comparison(rows, path):
    """Save the same table as a csv, so runs can be compared over time."""
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_learning_curves(path):
    """Plot training loss and validation accuracy against epoch, one column
    per architecture, so the training runs can be compared side by side."""
    architectures = list(models.MODELS)

    # one column per model, loss on the top row and accuracy below
    figure, axes = plt.subplots(
        2, len(architectures), figsize=(14, 6), sharex=True, sharey="row"
    )

    for column, architecture in enumerate(architectures):
        loss_axes, accuracy_axes = axes[0][column], axes[1][column]

        for label, (suffix, colour) in RUNS.items():
            # get numbers from checkpoints
            history = load_checkpoint(f"{architecture}{suffix}")["history"]
            epochs = [point["epoch"] for point in history]
            losses = [point["train_loss"] for point in history]
            accuracies = [point["val_accuracy"] for point in history]

            # only the accuracy line is labelled
            loss_axes.plot(epochs, losses, color=colour, linewidth=2)
            accuracy_axes.plot(
                epochs, accuracies, color=colour, linewidth=2, label=label
            )

        loss_axes.set_title(architecture)
        accuracy_axes.set_xlabel("epoch")

        for panel in (loss_axes, accuracy_axes):
            panel.grid(alpha=0.3)
            panel.spines[["top", "right"]].set_visible(False)
            # epochs are whole numbers
            panel.xaxis.get_major_locator().set_params(integer=True)

    axes[0][0].set_ylabel("training loss")
    axes[1][0].set_ylabel("validation accuracy")

    # legend for whole figure
    handles, labels = axes[1][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False)

    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    config.ensure_dirs()
    os.makedirs(EVAL_DIR, exist_ok=True)

    rows = score_models()
    write_comparison(rows, os.path.join(EVAL_DIR, "comparison.csv"))
    plot_learning_curves(os.path.join(EVAL_DIR, "learning_curves.png"))
    print(f"\nsaved to {EVAL_DIR}/")


if __name__ == "__main__":
    main()
