import os

import numpy as np
import torch

import config
import models
import preprocess
from expression import ExpressionError, calculate
from train_segmentation import decode_boxes

SEGMENTER = os.path.join(config.CHECKPOINT_DIR, "segmentation", "resnet_aug_lr.pt")
CLASSIFIER_DIR = os.path.join(config.CHECKPOINT_DIR, "math_symbols")


def list_classifiers():
    """The names of the trained classifiers, such as resnet_aug_lr."""
    return sorted(
        name[:-3] for name in os.listdir(CLASSIFIER_DIR) if name.endswith(".pt")
    )


def load_classifier(name="resnet_aug_lr"):
    """Load a trained classifier and its classes."""
    checkpoint = torch.load(
        os.path.join(CLASSIFIER_DIR, f"{name}.pt"), map_location="cpu"
    )
    classes = checkpoint["classes"]  # such as 0123456789()+-×÷
    classifier = models.MODELS[checkpoint["model_name"]](num_classes=len(classes))
    classifier.load_state_dict(checkpoint["state_dict"])
    return classifier.eval(), classes


def load_segmenter():
    """Load the trained segmentation model."""
    checkpoint = torch.load(SEGMENTER, map_location="cpu")
    segmenter = models.SEGMENTATION_MODELS[checkpoint["model_name"]]()
    segmenter.load_state_dict(checkpoint["state_dict"])
    return segmenter.eval()


def load_models():
    """Load the segmentation model, the best classifier and its classes."""
    classifier, classes = load_classifier()
    return load_segmenter(), classifier, classes


def find_boxes(canvas, segmenter):
    """The box around every symbol on the canvas, from left to right."""
    image = torch.from_numpy(canvas).float() / 255  # scale pixels to 0-1
    image = image[None, None]  # add batch and channel dimensions
    with torch.no_grad():
        output = segmenter(image)[0].numpy()  # remove the batch dimension

    # skip boxes with no ink
    boxes = []
    for x0, y0, x1, y1 in decode_boxes(output):
        if canvas[y0:y1, x0:x1].max() > preprocess.INK_THRESHOLD:
            boxes.append((x0, y0, x1, y1))
    return boxes


def classify(crops, classifier, classes):
    """Read each 28x28 crop, with the confidence of each symbol."""
    if not crops:
        return "", []
    # scale pixels to 0-1
    batch = torch.from_numpy(np.stack(crops)).float() / 255
    batch = batch.unsqueeze(1)  # add the channel dimension
    with torch.no_grad():
        scores = classifier(batch).softmax(dim=1)

    # best symbol and its confidence
    confidences, predictions = scores.max(dim=1)
    text = "".join(classes[p] for p in predictions)
    return text, confidences.tolist()


def read_canvas(canvas, segmenter, classifier, classes):
    """Read a 64x256 canvas, from finding the symbols to the answer."""
    boxes = find_boxes(canvas, segmenter)
    crops = preprocess.crop_symbols(canvas, boxes)
    text, confidences = classify(crops, classifier, classes)

    # work out the answer
    value, error = None, None
    if text:
        try:
            value = calculate(text)
        except ExpressionError as e:
            error = str(e)

    return {
        "canvas": canvas,
        "boxes": boxes,
        "crops": crops,
        "text": text,
        "confidences": confidences,
        "value": value,
        "error": error,
    }


def read_image(image, segmenter, classifier, classes):
    """Read a photo or drawing of a number or expression on one line.
    Returns every stage, so the app can show how the answer was reached.
    """
    # the preprocessing steps of preprocess.to_canvas, kept to show in the app
    gray = preprocess.to_grayscale(image)
    even = preprocess.even_lighting(gray)
    ink = preprocess.binarize(even)
    canvas = preprocess.fit_to_canvas(ink)

    result = read_canvas(canvas, segmenter, classifier, classes)
    result.update(gray=gray, even=even, ink=ink)
    return result
