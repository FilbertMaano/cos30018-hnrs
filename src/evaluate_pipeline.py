import csv
import os

import torch
from PIL import Image

import config
import pipeline
import preprocess

PHOTO_DIR = os.path.join(config.DATA_DIR, "test_images")
OUT_DIR = os.path.join(config.RESULTS_DIR, "evaluation", "pipeline")
KINDS = ["digit", "number", "expression"]


def load_photos():
    """The team's test photos, and what is written on each from labels.csv."""
    with open(os.path.join(PHOTO_DIR, "labels.csv"), encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    images, texts = [], []
    for row in rows:
        images.append(Image.open(os.path.join(PHOTO_DIR, row["file"])).convert("RGB"))
        texts.append(row["text"])
    return images, texts


def kind(text):
    """Whether a text is a single digit, a number or an expression."""
    if not text.isdigit():
        return "expression"
    return "digit" if len(text) == 1 else "number"


def score(name, test_set, texts, reads):
    """One row of the results table for each kind of text."""
    rows = []
    for group in KINDS:
        picked = [i for i, text in enumerate(texts) if kind(text) == group]
        if not picked:
            continue
        right = sum(reads[i] == texts[i] for i in picked)
        rows.append(
            {
                "classifier": name,
                "test_set": test_set,
                "kind": group,
                "images": len(picked),
                "exact_match": round(right / len(picked), 4),  # every symbol right
            }
        )
    return rows


def main():
    segmenter = pipeline.load_segmenter()
    photos, photo_texts = load_photos()
    test = torch.load(os.path.join(config.SEGMENTATION_DIR, "test.pt"))
    canvases = [image.numpy() for image in test["images"]]

    rows = []
    for name in pipeline.list_classifiers():
        print(f"evaluating {name}")
        classifier, classes = pipeline.load_classifier(name)

        # the team's photos, through the whole pipeline
        reads = [
            pipeline.read_image(image, segmenter, classifier, classes)["text"]
            for image in photos
        ]
        rows += score(name, "photos", photo_texts, reads)

        # synthetic canvases, with the boxes the segmentation model finds
        reads = [
            pipeline.read_canvas(canvas, segmenter, classifier, classes)["text"]
            for canvas in canvases
        ]
        rows += score(name, "synthetic", test["texts"], reads)

        # synthetic canvases, with the true boxes, so only the classifier can be wrong
        reads = []
        for canvas, boxes in zip(canvases, test["boxes"]):
            crops = preprocess.crop_symbols(canvas, boxes)
            text, _ = pipeline.classify(crops, classifier, classes)
            reads.append(text)
        rows += score(name, "synthetic, true boxes", test["texts"], reads)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "comparison.csv")
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"saved to {path}")


if __name__ == "__main__":
    main()
