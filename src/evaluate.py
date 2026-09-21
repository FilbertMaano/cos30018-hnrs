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


def load_history(name):
    """Load the per-epoch record saved alongside a trained model."""
    path = os.path.join(config.CHECKPOINT_DIR, f"{name}.pt")
    return torch.load(path, map_location="cpu")["history"]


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
            history = load_history(f"{architecture}{suffix}")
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

    path = os.path.join(EVAL_DIR, "learning_curves.png")
    plot_learning_curves(path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
