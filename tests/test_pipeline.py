import os
import sys

import numpy as np
import torch
from torchvision import datasets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)  # the models and data are read from the project folder

import pipeline

SEGMENTER, CLASSIFIER, CLASSES = pipeline.load_models()


def read(image):
    """Run the whole system on one image."""
    return pipeline.read_image(image, SEGMENTER, CLASSIFIER, CLASSES)


def mnist_on_paper(digits):
    """MNIST digits side by side, as dark writing on white paper."""
    mnist = datasets.MNIST("data", train=False, download=True)
    images = [mnist.data[mnist.targets == d][0] for d in digits]  # first of each
    line = torch.cat(images, dim=1).numpy()
    return 255 - np.pad(line, 20)


def test_reads_a_number():
    result = read(mnist_on_paper([4, 0, 9, 6]))
    assert result["text"] == "4096"
    assert result["value"] == 4096


def test_works_out_an_expression():
    # a test canvas of 22-46, as dark writing on white paper
    test = torch.load("data/segmentation/test.pt", weights_only=True)
    paper = 255 - test["images"][6].numpy()

    result = read(paper)
    assert result["text"] == "22-46"
    assert result["value"] == -24


def test_blank_image_reads_nothing():
    blank = np.full((50, 200), 255, dtype=np.uint8)
    result = read(blank)
    assert result["text"] == ""
    assert result["value"] is None
