import csv
import os

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import classification_report, confusion_matrix

import config
import dataset
import models

EVAL_DIR = os.path.join(config.RESULTS_DIR, "evaluation")

RUNS = {
    "no augmentation": ("", "#2a78d6"),
    "with augmentation": ("_aug", "#eb6834"),
    "augmentation + schedule": ("_aug_lr", "#1baf7a"),
}


def has_checkpoint(dataset_name, name):
    """Whether this run was trained for this dataset.

    Not every setting is used on every dataset, so a missing file means that
    run was simply never done, not that something is wrong.
    """
    path = os.path.join(config.CHECKPOINT_DIR, dataset_name, f"{name}.pt")
    return os.path.isfile(path)


def load_checkpoint(dataset_name, name):
    """Load everything train_classifier.py saved for one model."""
    path = os.path.join(config.CHECKPOINT_DIR, dataset_name, f"{name}.pt")
    return torch.load(path, map_location="cpu")


def score_models(dataset_name, test_size):
    """Get the numbers recorded in checkpoints."""
    rows = []
    for architecture in models.MODELS:
        for suffix, _ in RUNS.values():
            name = f"{architecture}{suffix}"
            if not has_checkpoint(dataset_name, name):
                continue
            checkpoint = load_checkpoint(dataset_name, name)
            accuracy = checkpoint["test_accuracy"]
            rows.append(
                {
                    "model": name,
                    "params": checkpoint["num_params"],
                    "epochs": len(checkpoint["history"]),
                    "accuracy": round(accuracy, 4),
                    "errors": round((1 - accuracy) * test_size),
                    "seconds": round(checkpoint["training_time"]),
                }
            )

    return sorted(rows, key=lambda row: row["accuracy"])


def build_model(checkpoint, dataset_name):
    """Rebuild a trained model from its saved weights."""
    model = models.MODELS[checkpoint["model_name"]](
        num_classes=len(dataset.CLASSES[dataset_name])
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model


def get_predictions(model, loader, device):
    """Return the true labels and the model's predictions for a dataset."""
    model.eval()
    true_labels = []
    predictions = []

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            true_labels.extend(labels.tolist())

    return true_labels, predictions


def predict_all(dataset_name, loader, device):
    """Run every trained model over the test set once.
    Used for the per-class scores and the confusion matrix."""
    results = {}
    for architecture in models.MODELS:
        for suffix, _ in RUNS.values():
            name = f"{architecture}{suffix}"
            if not has_checkpoint(dataset_name, name):
                continue
            model = build_model(load_checkpoint(dataset_name, name), dataset_name).to(
                device
            )
            results[name] = get_predictions(model, loader, device)

    return results


def score_per_class(results, class_names):
    """Calculate precision, recall and F1 for each class, for every model."""
    rows = []
    for name, (true_labels, predictions) in results.items():
        classes = list(range(len(class_names)))

        # score for each class
        report = classification_report(
            true_labels,
            predictions,
            labels=classes,
            output_dict=True,
            zero_division=0,
        )

        # one row per class
        for label in classes:
            scores = report[str(label)]
            rows.append(
                {
                    "model": name,
                    "class": class_names[label],
                    # of the images it called this symbol, how many were right
                    "precision": round(scores["precision"], 4),
                    # of the real images of this symbol, how many it found
                    "recall": round(scores["recall"], 4),
                    # precision and recall balanced into one number
                    "f1": round(scores["f1-score"], 4),
                    # how many test images of this symbol there are
                    "support": int(scores["support"]),
                }
            )

    return rows


def write_csv(rows, path):
    """Save a list of rows as a csv."""
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_confusion_matrix(name, true_labels, predictions, class_names, path):
    """Show which classes a model mixes up with which."""
    # rows are the true class, columns are what the model guessed
    classes = list(range(len(class_names)))
    matrix = confusion_matrix(true_labels, predictions, labels=classes)
    positions = range(len(classes))

    # a 16 class grid needs more room than a 10 class one
    side = 5 + len(classes) * 0.15
    figure, axes = plt.subplots(figsize=(side + 0.5, side))

    mistakes = matrix.copy()
    mistakes[positions, positions] = 0
    top = max(mistakes.max(), 1)
    axes.imshow(matrix, cmap="Blues", vmax=top)

    for row in positions:
        for column in positions:
            count = matrix[row][column]
            if count == 0:
                continue
            colour = "white" if count >= top / 2 else "black"
            axes.text(
                column,
                row,
                count,
                ha="center",
                va="center",
                fontsize=8,
                color=colour,
            )

    axes.set_xticks(positions, class_names)
    axes.set_yticks(positions, class_names)
    axes.set_xlabel("Predicted label")
    axes.set_ylabel("True label")
    axes.set_title(f"Confusion matrix: {name}")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_learning_curves(dataset_name, path):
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
            if not has_checkpoint(dataset_name, f"{architecture}{suffix}"):
                continue
            # get numbers from checkpoints
            history = load_checkpoint(dataset_name, f"{architecture}{suffix}")[
                "history"
            ]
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


def evaluate_dataset(dataset_name, device):
    """Write the table, the per-class scores and the charts for one dataset."""
    out = os.path.join(EVAL_DIR, dataset_name)
    os.makedirs(out, exist_ok=True)
    class_names = dataset.CLASSES[dataset_name]
    _, _, test_loader = dataset.get_dataloaders(dataset_name=dataset_name)

    # comparison table
    rows = score_models(dataset_name, len(test_loader.dataset))
    write_csv(rows, os.path.join(out, "comparison.csv"))

    # run every model over the test set once, then reuse the predictions
    results = predict_all(dataset_name, test_loader, device)

    # per class comparison table
    write_csv(score_per_class(results, class_names), os.path.join(out, "per_class.csv"))

    # confusion matrix for the most accurate model
    best = max(rows, key=lambda row: row["accuracy"])["model"]
    true_labels, predictions = results[best]
    plot_confusion_matrix(
        best,
        true_labels,
        predictions,
        class_names,
        os.path.join(out, "confusion_matrix.png"),
    )

    # learning curves
    plot_learning_curves(dataset_name, os.path.join(out, "learning_curves.png"))
    print(f"saved to {out}/")


def main():
    config.ensure_dirs()
    device = config.get_device()

    # evaluate every dataset that has been trained
    for dataset_name in sorted(dataset.CLASSES):
        folder = os.path.join(config.CHECKPOINT_DIR, dataset_name)
        if os.path.isdir(folder):
            evaluate_dataset(dataset_name, device)


if __name__ == "__main__":
    main()
