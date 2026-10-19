import csv
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

import config
import models
import train_segmentation

DATASET_NAME = train_segmentation.DATASET_NAME
EVAL_DIR = os.path.join(config.RESULTS_DIR, "evaluation")

RUNS = {
    "no augmentation": ("", "#2a78d6"),
    "with augmentation": ("_aug", "#eb6834"),
    "augmentation + schedule": ("_aug_lr", "#1baf7a"),
}


def has_checkpoint(name):
    """Whether this run was trained.

    Not every setting is used on every model, so a missing file means that
    run was simply never done, not that something is wrong.
    """
    path = os.path.join(config.CHECKPOINT_DIR, DATASET_NAME, f"{name}.pt")
    return os.path.isfile(path)


def load_checkpoint(name):
    """Load everything train_segmentation.py saved for one model."""
    path = os.path.join(config.CHECKPOINT_DIR, DATASET_NAME, f"{name}.pt")
    return torch.load(path, map_location="cpu")


def build_model(checkpoint):
    """Rebuild a trained model from its saved weights."""
    model = models.SEGMENTATION_MODELS[checkpoint["model_name"]]()
    model.load_state_dict(checkpoint["state_dict"])
    return model


def run_models(test_loader, device):
    """Run every trained model over the test canvases once.

    Used for every table and chart below. Also times each model, which includes
    turning its output into boxes.
    """
    results = {}
    for architecture in models.SEGMENTATION_MODELS:
        for suffix, _ in RUNS.values():
            name = f"{architecture}{suffix}"
            if not has_checkpoint(name):
                continue
            checkpoint = load_checkpoint(name)
            model = build_model(checkpoint).to(device)

            start = time.time()
            indices, found = train_segmentation.predict_boxes(model, test_loader, device)
            seconds = time.time() - start

            # the loader is not shuffled, so the boxes line up with the canvases
            assert indices == list(range(len(found)))
            results[name] = {
                "checkpoint": checkpoint,
                "found": found,
                "seconds": seconds,
            }

    return results


def score_models(results, test_set):
    """Score every model on all the test canvases."""
    rows = []
    for name, result in results.items():
        scores = train_segmentation.score_canvases(result["found"], test_set.boxes)
        checkpoint = result["checkpoint"]
        rows.append(
            {
                "model": name,
                "params": checkpoint["num_params"],
                "epochs": len(checkpoint["history"]),
                # of the boxes it drew, how many were real
                "precision": round(scores["precision"], 4),
                # of the real boxes, how many it found
                "recall": round(scores["recall"], 4),
                # precision and recall balanced into one number
                "f1": round(scores["f1"], 4),
                # how well the boxes it found sit on the real ones
                "mean_iou": round(scores["mean_iou"], 4),
                # canvases with the right number of symbols found
                "count_accuracy": round(scores["count_accuracy"], 4),
                # canvases where every box was right
                "perfect": round(scores["perfect"], 4),
                "ms_per_canvas": round(result["seconds"] / len(test_set) * 1000, 2),
                "seconds": round(checkpoint["training_time"]),
            }
        )

    return sorted(rows, key=lambda row: row["f1"])


def score_conditions(results, test_set):
    """Score every model again on each kind of canvas.

    Canvases where symbols touch are the hardest to split, and noisy photos are
    the hardest to read, so both are scored on their own.
    """
    touching = test_set.touching.numpy()
    noisy = test_set.noisy.numpy()
    conditions = {
        "clean, separate": ~noisy & ~touching,
        "clean, touching": ~noisy & touching,
        "noisy, separate": noisy & ~touching,
        "noisy, touching": noisy & touching,
    }

    rows = []
    for name, result in results.items():
        for condition, mask in conditions.items():
            chosen = np.where(mask)[0]
            if len(chosen) == 0:
                continue
            scores = train_segmentation.score_canvases(
                [result["found"][index] for index in chosen],
                [test_set.boxes[index] for index in chosen],
            )
            rows.append(
                {
                    "model": name,
                    "condition": condition,
                    # how many test canvases are like this
                    "canvases": len(chosen),
                    "precision": round(scores["precision"], 4),
                    "recall": round(scores["recall"], 4),
                    "f1": round(scores["f1"], 4),
                    "perfect": round(scores["perfect"], 4),
                }
            )

    return rows


def write_csv(rows, path):
    """Save a list of rows as a csv."""
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_predictions(name, found, test_set, path):
    """Show the boxes a model drew next to the real ones.

    Touching canvases on the left and separate ones on the right, so the
    difference between them is easy to see.
    """
    touching = test_set.touching.numpy()
    columns = [
        ("touching", np.where(touching)[0][:4]),
        ("separate", np.where(~touching)[0][:4]),
    ]

    figure, axes = plt.subplots(4, 2, figsize=(14, 6.4), squeeze=False)

    for column, (title, chosen) in enumerate(columns):
        for row in range(4):
            panel = axes[row][column]
            panel.axis("off")
            if row >= len(chosen):
                continue

            index = chosen[row]
            truth = test_set.boxes[index]
            predicted = found[index]
            matched = train_segmentation.match_boxes(predicted, truth)
            correct = len(matched) == len(truth) == len(predicted)

            panel.imshow(test_set.images[index], cmap="gray", vmin=0, vmax=255)
            for x0, y0, x1, y1 in truth:
                panel.add_patch(
                    plt.Rectangle(
                        (x0 - 0.5, y0 - 0.5),
                        x1 - x0,
                        y1 - y0,
                        fill=False,
                        edgecolor="#1baf7a",
                        linewidth=1.5,
                    )
                )
            for x0, y0, x1, y1 in predicted:
                panel.add_patch(
                    plt.Rectangle(
                        (x0 - 0.5, y0 - 0.5),
                        x1 - x0,
                        y1 - y0,
                        fill=False,
                        edgecolor="#e03a3a",
                        linewidth=1.2,
                        linestyle="--",
                    )
                )

            status = "all found" if correct else "missed or extra"
            noise = "noisy" if test_set.noisy[index] else "clean"
            panel.set_title(
                f"{test_set.texts[index]}   ({title}, {noise}): {status}", fontsize=9
            )

    figure.suptitle(f"{name}: green is the real boxes, red dashed is predicted")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_learning_curves(path):
    """Plot training loss and validation F1 against epoch, one column per
    architecture, so the training runs can be compared side by side."""
    architectures = list(models.SEGMENTATION_MODELS)

    # one column per model, loss on the top row and F1 below
    figure, axes = plt.subplots(
        2, len(architectures), figsize=(14, 6), sharex=True, sharey="row"
    )

    for column, architecture in enumerate(architectures):
        loss_axes, f1_axes = axes[0][column], axes[1][column]

        for label, (suffix, colour) in RUNS.items():
            if not has_checkpoint(f"{architecture}{suffix}"):
                continue
            # get numbers from checkpoints
            history = load_checkpoint(f"{architecture}{suffix}")["history"]
            epochs = [point["epoch"] for point in history]
            losses = [point["train_loss"] for point in history]
            f1_scores = [point["val_f1"] for point in history]

            # only the F1 line is labelled
            loss_axes.plot(epochs, losses, color=colour, linewidth=2, marker="o", markersize=3)
            f1_axes.plot(
                epochs, f1_scores, color=colour, linewidth=2, marker="o", markersize=3, label=label
            )

        loss_axes.set_title(architecture)
        f1_axes.set_xlabel("epoch")

        for panel in (loss_axes, f1_axes):
            panel.grid(alpha=0.3)
            panel.spines[["top", "right"]].set_visible(False)
            # epochs are whole numbers
            panel.xaxis.get_major_locator().set_params(integer=True)

    axes[0][0].set_ylabel("training loss")
    axes[1][0].set_ylabel("validation F1")

    # legend for whole figure
    handles, labels = axes[1][0].get_legend_handles_labels()
    for column in range(1, len(architectures)):
        more_handles, more_labels = axes[1][column].get_legend_handles_labels()
        for handle, label in zip(more_handles, more_labels):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)

    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def evaluate(device):
    """Write the tables and the charts for the segmentation models."""
    out = os.path.join(EVAL_DIR, DATASET_NAME)
    os.makedirs(out, exist_ok=True)

    test_set = train_segmentation.SegmentationSet("test")
    test_loader = DataLoader(
        test_set, batch_size=config.DEFAULT_BATCH_SIZE, shuffle=False
    )

    # run every model over the test set once, then reuse the boxes
    results = run_models(test_loader, device)
    if not results:
        raise SystemExit("no trained segmentation models, run train_segmentation.py")

    # comparison table
    rows = score_models(results, test_set)
    write_csv(rows, os.path.join(out, "comparison.csv"))

    # table for each kind of canvas
    write_csv(
        score_conditions(results, test_set), os.path.join(out, "by_condition.csv")
    )

    # the boxes drawn by the best model
    best = max(rows, key=lambda row: row["f1"])["model"]
    plot_predictions(
        best, results[best]["found"], test_set, os.path.join(out, "predictions.png")
    )

    # learning curves
    plot_learning_curves(os.path.join(out, "learning_curves.png"))
    print(f"best model: {best}")
    print(f"saved to {out}/")


def main():
    config.ensure_dirs()
    device = config.get_device()
    evaluate(device)


if __name__ == "__main__":
    main()