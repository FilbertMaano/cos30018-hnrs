import argparse
import copy
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, random_split

import config
import models

DATASET_NAME = "segmentation"
HEIGHT, WIDTH = config.CANVAS_HEIGHT, config.CANVAS_WIDTH

START_SIGMA = 1.0  # how blurred the "a symbol starts here" target is, in pixels
START_POS_WEIGHT = 10.0  # only a few columns start a symbol, so they count more
HEIGHT_WEIGHT = 5.0  # top and bottom errors are small numbers, so they count more

MAX_SHIFT_X, MAX_SHIFT_Y = 16, 6  # the most augmentation moves a canvas, in pixels

INSIDE_THRESHOLD = 0.5  # a column this likely to be in a symbol counts as inside
START_THRESHOLD = 0.5  # a column this likely to start a symbol counts as a start
MIN_START_GAP = 3  # two starts closer than this are the same symbol
IOU_THRESHOLD = 0.5  # how well a box must overlap the real one to count as found


def make_targets(boxes):
    """Turn the boxes of one canvas into what the model should output.

    Returns a 4 x WIDTH tensor, one column per pixel column of the canvas:
    inside a symbol, a symbol starts here, and the top and bottom of the symbol.
    """
    targets = torch.zeros(models.NUM_OUTPUTS, WIDTH)
    columns = torch.arange(WIDTH, dtype=torch.float32)

    for x0, y0, x1, y1 in boxes:
        targets[0, x0:x1] = 1.0
        # a small bump around the left edge instead of a single 1, so a start
        # that is a pixel out is only a little wrong
        bump = torch.exp(-((columns - x0) ** 2) / (2 * START_SIGMA**2))
        targets[1] = torch.maximum(targets[1], bump)
        targets[2, x0:x1] = y0 / HEIGHT
        targets[3, x0:x1] = y1 / HEIGHT

    return targets


def random_int(low, high):
    """A random whole number from low to high, both included."""
    return int(torch.randint(low, high + 1, (1,)))


def augment_canvas(image, boxes):
    """Shift a canvas and change its brightness. The boxes move with it."""
    # never push a symbol off the edge
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[2] for box in boxes)
    bottom = max(box[3] for box in boxes)
    shift_x = random_int(max(-left, -MAX_SHIFT_X), min(WIDTH - right, MAX_SHIFT_X))
    shift_y = random_int(max(-top, -MAX_SHIFT_Y), min(HEIGHT - bottom, MAX_SHIFT_Y))

    # pad by repeating the edge pixels, so the background carries on, then cut
    # the shifted canvas back out
    padded = F.pad(
        image[None, None],
        (MAX_SHIFT_X, MAX_SHIFT_X, MAX_SHIFT_Y, MAX_SHIFT_Y),
        mode="replicate",
    )[0, 0]
    row = MAX_SHIFT_Y - shift_y
    column = MAX_SHIFT_X - shift_x
    image = padded[row : row + HEIGHT, column : column + WIDTH]
    boxes = [(x0 + shift_x, y0 + shift_y, x1 + shift_x, y1 + shift_y)
             for x0, y0, x1, y1 in boxes]

    # half the time a fainter pen, half the time some grain
    if torch.rand(1) < 0.5:
        image = image * (0.7 + 0.3 * torch.rand(1))
    if torch.rand(1) < 0.5:
        image = image + torch.randn_like(image) * (0.05 * torch.rand(1))

    return image.clamp(0, 1), boxes


class SegmentationSet(Dataset):
    """The canvases saved by prepare_segmentation.py.

    Returns the canvas, what the model should output for it, and the index of
    the canvas, so its real boxes can be looked up when scoring.
    """

    def __init__(self, split, augment=False):
        path = os.path.join(config.SEGMENTATION_DIR, f"{split}.pt")
        if not os.path.isfile(path):
            raise SystemExit(f"{path} is missing, see the README for the data steps")
        saved = torch.load(path, weights_only=True)
        self.images = saved["images"]  # N x 64 x 256, pixels 0-255
        self.texts = saved["texts"]
        self.boxes = saved["boxes"]
        self.touching = saved["touching"]
        self.noisy = saved["noisy"]
        self.augment = augment

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        image = self.images[index].float() / 255.0  # pixels from 0-255 to 0.0-1.0
        boxes = self.boxes[index]
        if self.augment:
            image, boxes = augment_canvas(image, boxes)
        return image.unsqueeze(0), make_targets(boxes), index

    def with_augment(self, augment):
        """The same canvases with augmentation switched on or off."""
        other = copy.copy(self)  # shares the images, so they are not loaded twice
        other.augment = augment
        return other


def get_dataloaders(batch_size=None, augment=False):
    """Return training, validation and test batches of canvases.

    With augment=True the training canvases are randomly shifted and have their
    brightness changed each epoch. Validation and test canvases are left alone.
    """
    if batch_size is None:
        batch_size = config.DEFAULT_BATCH_SIZE

    plain = SegmentationSet("train")
    train_full = plain.with_augment(augment)
    test_set = SegmentationSet("test")

    val_size = int(len(train_full) * 0.1)
    train_size = len(train_full) - val_size

    # fixed seed
    generator = torch.Generator().manual_seed(config.RANDOM_SEED)
    train_set, val_set = random_split(
        train_full, [train_size, val_size], generator=generator
    )
    # the validation canvases share this data, so take them from the plain copy
    val_set = Subset(plain, val_set.indices)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


def segmentation_loss(outputs, targets):
    """How wrong the four outputs are, added into one number."""
    # inside a symbol, and where one starts
    inside_loss = F.binary_cross_entropy_with_logits(outputs[:, 0], targets[:, 0])
    start_loss = F.binary_cross_entropy_with_logits(
        outputs[:, 1],
        targets[:, 1],
        pos_weight=torch.tensor(START_POS_WEIGHT, device=outputs.device),
    )

    # the top and bottom only matter in the columns that are inside a symbol
    inside = targets[:, 0].unsqueeze(1)
    height_error = (outputs[:, 2:] - targets[:, 2:]).abs() * inside
    height_loss = height_error.sum() / (2 * inside.sum()).clamp(min=1)

    return inside_loss + start_loss + HEIGHT_WEIGHT * height_loss


def decode_boxes(output):
    """Turn the 4 x WIDTH output for one canvas into a list of boxes.

    Each box is (left, top, right, bottom) in pixels, from left to right.
    """
    output = np.asarray(output)
    inside = 1 / (1 + np.exp(-output[0])) >= INSIDE_THRESHOLD
    start = 1 / (1 + np.exp(-output[1]))
    tops = output[2] * HEIGHT
    bottoms = output[3] * HEIGHT

    # a start is a column more likely than both neighbours
    padded = np.pad(start, 1, constant_values=-1.0)
    peaks = np.where(
        (start >= START_THRESHOLD) & (start >= padded[:-2]) & (start > padded[2:])
    )[0]

    # the surest start first, dropping any that sit right next to one already kept
    starts = []
    for column in sorted(peaks, key=lambda column: -start[column]):
        if all(abs(column - kept) >= MIN_START_GAP for kept in starts):
            starts.append(int(column))
    starts.sort()

    boxes = []
    for number, left in enumerate(starts):
        # a symbol runs until the next one starts
        limit = starts[number + 1] if number + 1 < len(starts) else WIDTH
        right = left
        # follow its columns to the right, stepping over a single missing column
        while right < limit and (
            inside[right] or (right + 1 < limit and inside[right + 1])
        ):
            right += 1
        if right - left < 2:
            continue  # not wide enough to be a symbol

        # the model gives a top and bottom for every column, take the middle one.
        # a dash can be a single pixel tall, so a box is never shorter than that
        top = min(max(0, int(round(np.median(tops[left:right])))), HEIGHT - 1)
        bottom = int(round(np.median(bottoms[left:right])))
        bottom = min(HEIGHT, max(top + 1, bottom))
        boxes.append((left, top, right, bottom))

    return boxes


def box_iou(box_a, box_b):
    """How much two boxes overlap: the shared area over the combined area."""
    overlap_width = min(box_a[2], box_b[2]) - max(box_a[0], box_b[0])
    overlap_height = min(box_a[3], box_b[3]) - max(box_a[1], box_b[1])
    if overlap_width <= 0 or overlap_height <= 0:
        return 0.0
    shared = overlap_width * overlap_height
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return shared / (area_a + area_b - shared)


def match_boxes(predicted, truth):
    """Pair each predicted box with a real one, best overlap first.

    A real box can only be found once. Returns the overlap of every pair that
    is good enough to count.
    """
    pairs = sorted(
        (
            (box_iou(guess, real), guess_number, real_number)
            for guess_number, guess in enumerate(predicted)
            for real_number, real in enumerate(truth)
        ),
        reverse=True,
    )

    used_guesses = set()
    used_reals = set()
    matched = []
    for overlap, guess_number, real_number in pairs:
        if overlap < IOU_THRESHOLD:
            break
        if guess_number in used_guesses or real_number in used_reals:
            continue
        used_guesses.add(guess_number)
        used_reals.add(real_number)
        matched.append(overlap)

    return matched


def score_canvases(predictions, truths):
    """Score the boxes found on a set of canvases against the real boxes."""
    found = 0
    guessed = 0
    real = 0
    overlaps = []
    right_count = 0
    perfect = 0

    for predicted, truth in zip(predictions, truths):
        matched = match_boxes(predicted, truth)
        found += len(matched)
        guessed += len(predicted)
        real += len(truth)
        overlaps += matched
        right_count += len(predicted) == len(truth)
        # every symbol found, and nothing extra
        perfect += len(matched) == len(truth) == len(predicted)

    canvases = max(len(truths), 1)
    # of the boxes it drew, how many were real
    precision = found / max(guessed, 1)
    # of the real boxes, how many it found
    recall = found / max(real, 1)
    f1 = 2 * precision * recall / (precision + recall) if found else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_iou": float(np.mean(overlaps)) if overlaps else 0.0,
        # canvases where it found the right number of symbols
        "count_accuracy": right_count / canvases,
        # canvases where every box was right, which is what reading the
        # expression needs
        "perfect": perfect / canvases,
    }


def base_set(loader):
    """The SegmentationSet behind a loader, which may be a Subset of one."""
    data = loader.dataset
    return data.dataset if isinstance(data, Subset) else data


def predict_boxes(model, loader, device):
    """Run a model over a loader. Returns the canvas indices and the boxes found."""
    model.eval()
    indices = []
    found = []

    with torch.no_grad():
        for images, _, batch_indices in loader:
            outputs = model(images.to(device)).cpu().numpy()
            found.extend(decode_boxes(output) for output in outputs)
            indices.extend(batch_indices.tolist())

    return indices, found


def score_model(model, loader, device):
    """Return the scores of a model on every canvas in a loader."""
    indices, found = predict_boxes(model, loader, device)
    truths = [base_set(loader).boxes[index] for index in indices]
    return score_canvases(found, truths)


def train_one_epoch(model, loader, optimizer, device):
    """Run one pass over the training set and return the average loss."""
    model.train()  # training mode
    total_loss = 0.0

    for images, targets, _ in loader:
        images, targets = images.to(device), targets.to(device)

        optimizer.zero_grad()  # reset gradients
        outputs = model(images)  # forward pass (make predictions)
        loss = segmentation_loss(outputs, targets)  # how wrong predictions are
        loss.backward()  # compute gradients
        optimizer.step()  # adjust learning weights

        total_loss += loss.item()

    return total_loss / len(loader)


def train_model(
    model_name,
    epochs=10,
    learning_rate=0.001,
    batch_size=None,
    augment=False,
    lr_schedule=False,
):
    """Train a model and save the best weights to checkpoints/segmentation/."""
    config.ensure_dirs()
    device = config.get_device()

    torch.manual_seed(config.RANDOM_SEED)  # so repeated runs give the same result

    if batch_size is None:
        batch_size = config.DEFAULT_BATCH_SIZE

    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=batch_size, augment=augment
    )

    model = models.SEGMENTATION_MODELS[model_name]().to(device)
    num_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # lower the learning rate smoothly towards zero, so the last epochs settle
    # instead of bouncing around the best weights
    scheduler = None
    if lr_schedule:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # show the settings for this run before training starts
    print(f"model={model_name}  dataset={DATASET_NAME}  params={num_params:,}")
    print(
        f"device={device}  train={len(train_loader.dataset)}  "
        f"val={len(val_loader.dataset)}  test={len(test_loader.dataset)}"
    )
    print(
        f"epochs={epochs}  lr={learning_rate}  "
        f"batch_size={batch_size}  augment={augment}  lr_schedule={lr_schedule}\n"
    )

    # track the best epoch and record metrics along the way
    best_f1 = -1.0
    best_state = None
    history = []

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_scores = score_model(model, val_loader, device)

        if scheduler is not None:
            scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_f1": val_scores["f1"],
                "val_perfect": val_scores["perfect"],
            }
        )
        print(
            f"epoch {epoch}/{epochs}  loss {train_loss:.4f}  "
            f"val F1 {val_scores['f1']:.4f}  val perfect {val_scores['perfect']:.4f}"
        )

        if val_scores["f1"] > best_f1:
            best_f1 = val_scores["f1"]
            # stored on CPU so the checkpoint loads on any machine
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    training_time = time.time() - start_time

    # score the best model on the test set
    model.load_state_dict(best_state)
    test_scores = score_model(model, test_loader, device)
    print(
        f"\nbest val F1 {best_f1:.4f}  test F1 {test_scores['f1']:.4f}  "
        f"test perfect {test_scores['perfect']:.4f}  ({training_time:.0f}s)"
    )

    # each setting is saved separately so the runs can be compared, for
    # example vgg.pt, vgg_aug.pt and vgg_aug_lr.pt
    checkpoint_name = (
        model_name + ("_aug" if augment else "") + ("_lr" if lr_schedule else "")
    )
    folder = os.path.join(config.CHECKPOINT_DIR, DATASET_NAME)
    os.makedirs(folder, exist_ok=True)

    # save the weights, history, and other metrics
    torch.save(
        {
            "model_name": model_name,
            "dataset_name": DATASET_NAME,
            "augment": augment,
            "lr_schedule": lr_schedule,
            "random_seed": config.RANDOM_SEED,
            "state_dict": best_state,
            "val_f1": best_f1,
            "test_f1": test_scores["f1"],
            "test_scores": test_scores,
            "num_params": num_params,
            "training_time": training_time,
            "history": history,
        },
        os.path.join(folder, f"{checkpoint_name}.pt"),
    )


def main():
    parser = argparse.ArgumentParser(description="Train a segmentation model.")
    parser.add_argument(
        "--model", choices=list(models.SEGMENTATION_MODELS), default="mlp"
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--augment",
        action="store_true",
        help="random shifts, fainter pen and grain on the training canvases",
    )
    parser.add_argument("--lr-schedule", action="store_true")
    args = parser.parse_args()

    train_model(
        args.model,
        args.epochs,
        args.lr,
        args.batch_size,
        args.augment,
        args.lr_schedule,
    )


if __name__ == "__main__":
    main()