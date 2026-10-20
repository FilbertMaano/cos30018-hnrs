import os
import random

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw

import config
import dataset
import pipeline
import prepare_segmentation

ZOOM = 4  # enlarges the small 64x256 canvas

# blank white canvas, which also selects the brush
PAPER = np.full((250, 900, 4), 255, dtype=np.uint8)
BLANK = {"background": PAPER, "layers": [], "composite": PAPER}


def build_from_folder(text):
    """Generate a 64x256 canvas from the digit folder."""
    if not os.path.isdir(config.SYMBOL_FOLDER):
        raise gr.Error("Digit folder not found. Run src/prepare_math_symbols.py first.")
    text = text.replace(" ", "").replace("*", "×").replace("/", "÷")
    classes = dataset.CLASSES["math_symbols"]
    for symbol in text:
        if symbol not in classes:
            raise gr.Error(f"Unsupported symbol: {symbol!r}")

    # load the images, grouped by class
    symbols = []
    for symbol in classes:
        folder = os.path.join(config.SYMBOL_FOLDER, symbol)
        files = [name for name in os.listdir(folder) if name.endswith(".png")]
        symbols.append(
            [np.array(Image.open(os.path.join(folder, name))) for name in files]
        )

    # compose it like the segmentation training data
    canvas, _, _ = prepare_segmentation.draw_canvas(text, symbols, random.Random())
    return canvas


def draw_boxes(canvas, boxes):
    """The enlarged canvas with red bounding boxes."""
    height, width = canvas.shape
    image = Image.fromarray(canvas).convert("RGB")
    image = image.resize((width * ZOOM, height * ZOOM), Image.NEAREST)
    draw = ImageDraw.Draw(image)
    for x0, y0, x1, y1 in boxes:
        draw.rectangle(
            [x0 * ZOOM, y0 * ZOOM, x1 * ZOOM, y1 * ZOOM], outline="red", width=2
        )
    return image


def describe(result):
    """Format the result, such as 26-3×(17-4) = -13."""
    text, value = result["text"], result["value"]
    if not text:
        return "## No symbols detected"
    if result["error"]:
        return f"## {text}\nError: {result['error']}"
    if text.isdigit():
        return f"## {text}"  # a plain number
    if isinstance(value, float):
        value = round(value, 4)
    return f"## {text} = {value}"


def show(result, steps):
    """Return all outputs for the page."""
    # each crop with its prediction and confidence, such as "7  98%"
    symbols = []
    for crop, symbol, confidence in zip(
        result["crops"], result["text"], result["confidences"]
    ):
        symbols.append((crop, f"{symbol}  {confidence:.0%}"))
    return (
        describe(result),
        steps,
        draw_boxes(result["canvas"], result["boxes"]),
        symbols,
    )


def recognise_image(image, name):
    """Run the full pipeline on a photo or drawing."""
    if image is None:
        raise gr.Error("Please upload an image.")
    classifier, classes = CLASSIFIERS[name]
    result = pipeline.read_image(image, SEGMENTER, classifier, classes)
    steps = [
        (result["gray"], "grayscale"),
        (result["even"], "lighting correction"),
        (result["ink"], "binarization (Otsu)"),
        (result["canvas"], "resized to 64x256"),
    ]
    return show(result, steps)


def recognise_drawing(drawing, name):
    """Run the full pipeline on the drawing."""
    return recognise_image(drawing["composite"], name)


def recognise_built(text, name):
    """Generate and read an image from the digit folder."""
    canvas = build_from_folder(text)
    # already a clean canvas, so preprocessing is skipped
    classifier, classes = CLASSIFIERS[name]
    result = pipeline.read_canvas(canvas, SEGMENTER, classifier, classes)
    steps = [(canvas, "already 64x256, preprocessing skipped")]
    return 255 - canvas, *show(result, steps)


SEGMENTER = pipeline.load_segmenter()
# load every trained classifier once
CLASSIFIERS = {
    name: pipeline.load_classifier(name) for name in pipeline.list_classifiers()
}

with gr.Blocks(title="Handwritten Number Recognition System (HNRS)") as demo:
    gr.Markdown("# Handwritten Number Recognition System (HNRS)")
    model = gr.Dropdown(
        list(CLASSIFIERS), value="resnet_aug_lr", label="Classifier model"
    )

    with gr.Tab("Draw"):
        drawing = gr.Sketchpad(
            value=BLANK,
            show_label=False,
            type="numpy",
            canvas_size=(900, 250),
            # fixed black brush, close to the training stroke width
            brush=gr.Brush(default_size=8, colors=["#000000"], color_mode="fixed"),
        )
        draw_button = gr.Button("Recognise", variant="primary")

    with gr.Tab("Upload image"):
        upload = gr.Image(show_label=False, type="numpy", sources=["upload"])
        upload_button = gr.Button("Recognise", variant="primary")

    with gr.Tab("Generate from digit folder"):
        with gr.Row():
            text = gr.Textbox(show_label=False, value="26-3*(17-4)", scale=4)
            build_button = gr.Button("Generate and recognise", variant="primary")
        built = gr.Image(show_label=False, interactive=False)

    answer = gr.Markdown()

    with gr.Accordion("Processing steps", open=False):
        gr.Markdown("**1. Preprocessing**")
        steps = gr.Gallery(
            show_label=False,
            columns=4,
            height=200,
            object_fit="contain",
            fit_columns=False,
        )
        gr.Markdown("**2. Segmentation**")
        boxes = gr.Image(show_label=False)
        gr.Markdown("**3. Classification**")
        symbols = gr.Gallery(
            show_label=False,
            columns=10,
            height=180,
            object_fit="contain",
            fit_columns=False,
        )

    outputs = [answer, steps, boxes, symbols]
    draw_button.click(recognise_drawing, inputs=[drawing, model], outputs=outputs)
    upload_button.click(recognise_image, inputs=[upload, model], outputs=outputs)
    build_button.click(recognise_built, inputs=[text, model], outputs=[built, *outputs])

if __name__ == "__main__":
    demo.launch(show_error=True)
