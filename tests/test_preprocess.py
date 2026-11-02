import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from preprocess import to_canvas


def paper_with_a_stroke():
    """White paper with one dark vertical stroke, like a written 1."""
    paper = np.full((200, 600), 230, dtype=np.uint8)
    paper[60:140, 100:110] = 30
    return paper


def test_canvas_is_white_ink_on_black():
    canvas = to_canvas(paper_with_a_stroke())
    assert canvas.shape == (64, 256)
    assert np.median(canvas) == 0  # most pixels are black background
    assert canvas.max() == 255  # white ink


def test_see_through_drawing_is_read():
    drawing = np.zeros((250, 900, 4), dtype=np.uint8)  # see-through, like the Draw tab
    drawing[100:160, 300:310] = (0, 0, 0, 255)  # one black stroke
    assert to_canvas(drawing).max() == 255


def test_shadow_is_not_read_as_ink():
    # the light fades across the page, so the right side is dark
    photo = (paper_with_a_stroke() * np.linspace(1, 0.45, 600)).astype(np.uint8)
    canvas = to_canvas(photo)
    # the ink should only be the stroke, less than 20 pixels wide
    columns = np.where(canvas.any(axis=0))[0]
    assert columns.max() - columns.min() < 20


def test_blank_image_gives_empty_canvas():
    blank = np.full((50, 200), 255, dtype=np.uint8)
    assert to_canvas(blank).max() == 0
