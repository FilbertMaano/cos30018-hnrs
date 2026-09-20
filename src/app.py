import glob
import os

import gradio as gr
import joblib
import numpy as np
import torch
from PIL import Image
from skimage.feature import hog

import config
import models  # team's CNN model classes (models.MODELS)



def discover_checkpoints():
    """Return {display_name: (path, kind)} for every checkpoint found.

    kind is 'classical' for .joblib files (classical_models.py) or
    'cnn' for .pt files (train.py).
    """
    found = {}
    for path in sorted(glob.glob(os.path.join(config.CHECKPOINT_DIR, "*.joblib"))):
        name = os.path.splitext(os.path.basename(path))[0]
        found[f"{name} (classical)"] = (path, "classical")
    for path in sorted(glob.glob(os.path.join(config.CHECKPOINT_DIR, "*.pt"))):
        name = os.path.splitext(os.path.basename(path))[0]
        found[f"{name} (CNN)"] = (path, "cnn")
    return found


CHECKPOINTS = discover_checkpoints()
MODEL_CHOICES = list(CHECKPOINTS.keys()) or ["No checkpoints found"]

_loaded_cache = {}


def load_model(display_name):
    """Load a checkpoint by display name, caching it so repeated predictions
    don't re-read the file from disk."""
    if display_name in _loaded_cache:
        return _loaded_cache[display_name]

    path, kind = CHECKPOINTS[display_name]

    if kind == "classical":
        checkpoint = joblib.load(path)
        loaded = {
            "kind": "classical",
            "model": checkpoint["model"],
            "features": checkpoint["features"],
        }
    else:
        checkpoint = torch.load(path, map_location="cpu")
        model = models.MODELS[checkpoint["model_name"]]()
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        loaded = {"kind": "cnn", "model": model}

    _loaded_cache[display_name] = loaded
    return loaded



def to_grayscale(img_array):
    """Step 1: collapse colour channels to a single intensity channel."""
    return np.array(Image.fromarray(img_array).convert("L"))


def invert_if_needed(gray, force_invert):
    """Step 2: MNIST digits are white strokes on a black background.

    Photos and canvas drawings are usually the opposite, so we invert when
    the image looks dark-on-light. A manual override is exposed in the GUI
    because auto-detection can guess wrong on unusual images.
    """
    mean_intensity = float(gray.mean())
    auto_invert = mean_intensity > 127  # mostly bright => dark ink on light paper
    do_invert = auto_invert if force_invert is None else force_invert
    out = 255 - gray if do_invert else gray
    return out, do_invert, mean_intensity


def crop_to_digit(img, threshold=30):
    """Step 3: crop away the empty margin so the digit fills the frame.

    Without this, a small digit drawn in the corner of a large canvas ends up
    as a few pixels after resizing, which is a common cause of wrong
    predictions.
    """
    mask = img > threshold
    if not mask.any():
        return img, False
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    return img[r0:r1 + 1, c0:c1 + 1], True


def center_in_box(cropped):
    """Step 4: match MNIST's layout — digit scaled to fit a 20x20 box,
    then centred inside a 28x28 frame with a 4px border."""
    size = config.IMAGE_SIZE           # 28
    inner = int(size * 20 / 28)        # 20

    h, w = cropped.shape
    if h == 0 or w == 0:
        return np.zeros((size, size), dtype=np.uint8)

    scale = inner / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized = np.array(Image.fromarray(cropped).resize((new_w, new_h)))

    canvas = np.zeros((size, size), dtype=np.uint8)
    top = (size - new_h) // 2
    left = (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


def run_pipeline(img_array, force_invert):
    """Run every preprocessing stage, returning the final 28x28 input plus
    the intermediate images and notes for display."""
    gray = to_grayscale(img_array)
    inverted, did_invert, mean_intensity = invert_if_needed(gray, force_invert)
    cropped, found_ink = crop_to_digit(inverted)
    final = center_in_box(cropped)

    if found_ink:
        crop_note = f"3. Crop to ink: cropped to {cropped.shape[1]}x{cropped.shape[0]}"
    else:
        crop_note = "3. Crop to ink: no ink found — the image may be blank"

    notes = [
        f"1. Grayscale: {gray.shape[1]}x{gray.shape[0]} pixels, mean brightness {mean_intensity:.0f}/255",
        f"2. Invert: {'applied' if did_invert else 'skipped'} (model expects a white digit on black)",
        crop_note,
        f"4. Centre: scaled into a 20x20 box inside {config.IMAGE_SIZE}x{config.IMAGE_SIZE}, matching MNIST layout",
    ]

    stages = [
        (gray, "1. Grayscale"),
        (inverted, "2. Inverted"),
        (cropped, "3. Cropped to digit"),
        (final, "4. Final model input (28x28)"),
    ]
    return final, stages, notes



def extract_hog_single(img_28x28):
    feat = hog(
        img_28x28,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )
    return feat.reshape(1, -1)


def predict(final_img, model_choice):
    """Return (predicted_digit, confidence_or_None, feature_note)."""
    loaded = load_model(model_choice)

    if loaded["kind"] == "classical":
        if loaded["features"] == "hog":
            features = extract_hog_single(final_img)
            note = f"5. Features: HOG vector of length {features.shape[1]}"
        else:
            features = (final_img.astype(np.float32) / 255.0).reshape(1, -1)
            note = f"5. Features: raw pixels, flattened to {features.shape[1]} values"

        prediction = loaded["model"].predict(features)[0]

        confidence = None
        if hasattr(loaded["model"], "predict_proba"):
            confidence = float(loaded["model"].predict_proba(features).max())
        return prediction, confidence, note

    # CNN path
    tensor = torch.tensor(final_img, dtype=torch.float32) / 255.0
    tensor = tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, 28, 28)
    with torch.no_grad():
        logits = loaded["model"](tensor)
        prediction = logits.argmax(dim=1).item()
        confidence = float(torch.softmax(logits, dim=1).max())
    note = "5. Features: none — the CNN learns its own from the 28x28 image"
    return prediction, confidence, note


def recognise(img_array, model_choice, invert_mode):
    """Full flow: preprocess, show every stage, then predict."""
    if img_array is None:
        return "Provide an image first.", [], ""
    if model_choice not in CHECKPOINTS:
        return "No valid checkpoint selected — train a model first.", [], ""

    force_invert = {"Auto": None, "Always invert": True, "Never invert": False}[invert_mode]

    final_img, stages, notes = run_pipeline(img_array, force_invert)
    prediction, confidence, feature_note = predict(final_img, model_choice)

    notes.append(feature_note)
    notes.append(f"6. Model: {model_choice}")

    result = f"Predicted digit: {prediction}"
    if confidence is not None:
        result += f"\nConfidence: {confidence:.1%}"
    result += f"\nModel: {model_choice}"

    return result, stages, "\n".join(notes)


def handle_upload(uploaded_image, model_choice, invert_mode):
    return recognise(uploaded_image, model_choice, invert_mode)


def handle_drawing(drawing, model_choice, invert_mode):
    if drawing is None:
        return "Draw a digit first.", [], ""
    img = drawing["composite"] if isinstance(drawing, dict) else drawing
    return recognise(np.array(img), model_choice, invert_mode)


def clear_canvas():
    """Wipe the whole canvas and reset the result/process panels."""
    return None, "", [], ""



with gr.Blocks(title="Handwritten Number Recognition System (HNRS)") as demo:
    gr.Markdown("# Handwritten Number Recognition System (HNRS)")
    gr.Markdown(
        "Upload or draw a digit. The **Process** panel shows every stage the "
        "image goes through before the model sees it."
    )

    if MODEL_CHOICES == ["No checkpoints found"]:
        gr.Markdown(
            "**No trained models found in `checkpoints/`.** "
            "Train one first with `train.py` or `classical_models.py`."
        )

    with gr.Row():
        model_choice = gr.Dropdown(
            choices=MODEL_CHOICES, value=MODEL_CHOICES[0], label="Model"
        )
        invert_mode = gr.Radio(
            choices=["Auto", "Always invert", "Never invert"],
            value="Auto",
            label="Invert colours",
            info="MNIST is a white digit on black. Override if auto-detect guesses wrong.",
        )

    with gr.Tab("Upload Image"):
        upload_input = gr.Image(label="Upload image", type="numpy")
        upload_button = gr.Button("Recognise", variant="primary")

    with gr.Tab("Draw"):
        draw_input = gr.Sketchpad(
            label="Draw a digit",
            type="numpy",
            eraser=False,  # no partial eraser — use Clear to wipe the canvas
        )
        with gr.Row():
            draw_button = gr.Button("Recognise", variant="primary")
            clear_button = gr.Button("Clear canvas")

    gr.Markdown("## Result")
    result_text = gr.Textbox(label="Prediction", lines=3)

    gr.Markdown("## Process")
    stage_gallery = gr.Gallery(
        label="Preprocessing stages", columns=4, height=200, object_fit="contain"
    )
    stage_notes = gr.Textbox(label="What happened at each stage", lines=7)

    upload_button.click(
        handle_upload,
        inputs=[upload_input, model_choice, invert_mode],
        outputs=[result_text, stage_gallery, stage_notes],
    )
    draw_button.click(
        handle_drawing,
        inputs=[draw_input, model_choice, invert_mode],
        outputs=[result_text, stage_gallery, stage_notes],
    )
    clear_button.click(
        clear_canvas,
        inputs=None,
        outputs=[draw_input, result_text, stage_gallery, stage_notes],
    )

if __name__ == "__main__":
    demo.launch()