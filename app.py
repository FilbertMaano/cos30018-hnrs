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
    """Return {display_name: (path, kind)} for every checkpoint found,
    kind is 'classical' for .joblib or 'cnn' for .pt files."""
    found = {}
    for path in glob.glob(os.path.join(config.CHECKPOINT_DIR, "*.joblib")):
        name = os.path.splitext(os.path.basename(path))[0]
        found[f"{name} (classical)"] = (path, "classical")
    for path in glob.glob(os.path.join(config.CHECKPOINT_DIR, "*.pt")):
        name = os.path.splitext(os.path.basename(path))[0]
        found[f"{name} (CNN)"] = (path, "cnn")
    return found


CHECKPOINTS = discover_checkpoints()
MODEL_CHOICES = list(CHECKPOINTS.keys()) or ["No checkpoints found"]

# Cache loaded models so we don't reload from disk on every prediction
_loaded_cache = {}


def load_model(display_name):
    if display_name in _loaded_cache:
        return _loaded_cache[display_name]

    path, kind = CHECKPOINTS[display_name]

    if kind == "classical":
        checkpoint = joblib.load(path)
        loaded = {"kind": "classical", "model": checkpoint["model"], "features": checkpoint["features"]}
    else:
        checkpoint = torch.load(path, map_location="cpu")
        model_name = checkpoint["model_name"]
        model = models.MODELS[model_name]()
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        loaded = {"kind": "cnn", "model": model}

    _loaded_cache[display_name] = loaded
    return loaded


def preprocess_image(img_array: np.ndarray) -> np.ndarray:
    """Grayscale + resize to the model's expected input size (config.IMAGE_SIZE)."""
    pil_img = Image.fromarray(img_array).convert("L")
    pil_img = pil_img.resize((config.IMAGE_SIZE, config.IMAGE_SIZE))
    return np.array(pil_img)


def extract_hog_single(img_28x28: np.ndarray) -> np.ndarray:
    feat = hog(
        img_28x28,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )
    return feat.reshape(1, -1)


def run_prediction(img_array: np.ndarray, model_choice: str):
    if img_array is None:
        return "No image provided yet.", None
    if model_choice not in CHECKPOINTS:
        return "No valid checkpoint selected. Train a model first.", None

    processed = preprocess_image(img_array)
    loaded = load_model(model_choice)

    if loaded["kind"] == "classical":
        if loaded["features"] == "hog":
            features = extract_hog_single(processed)
        else:
            features = (processed.astype(np.float32) / 255.0).reshape(1, -1)
        prediction = loaded["model"].predict(features)[0]
        result_text = f"Predicted digit: {prediction}\nModel: {model_choice}"

    else:  # cnn
        tensor = torch.tensor(processed, dtype=torch.float32) / 255.0
        tensor = tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, 28, 28)
        with torch.no_grad():
            logits = loaded["model"](tensor)
            prediction = logits.argmax(dim=1).item()
            confidence = torch.softmax(logits, dim=1).max().item()
        result_text = f"Predicted digit: {prediction}\nModel: {model_choice}\nConfidence: {confidence:.2%}"

    return result_text, processed


def predict_from_upload(uploaded_image, model_choice):
    return run_prediction(uploaded_image, model_choice)


def predict_from_drawing(drawing, model_choice):
    if drawing is None:
        return "Draw a digit first.", None
    img = drawing["composite"] if isinstance(drawing, dict) else drawing
    return run_prediction(np.array(img), model_choice)


with gr.Blocks(title="Handwritten Number Recognition System (HNRS)") as demo:
    gr.Markdown("# Handwritten Number Recognition System (HNRS)")
    gr.Markdown("Upload an image, or draw a digit directly below, then get a prediction.")

    if MODEL_CHOICES == ["No checkpoints found"]:
        gr.Markdown("**No trained models found in `checkpoints/`. Train one first (see train.py / classical_models.py).**")

    model_choice = gr.Dropdown(choices=MODEL_CHOICES, value=MODEL_CHOICES[0], label="Choose a model")

    with gr.Tab("Upload Image"):
        upload_input = gr.Image(label="Upload Image", type="numpy")
        upload_button = gr.Button("Predict")
        upload_output_text = gr.Textbox(label="Result")
        upload_output_img = gr.Image(label="Preprocessed (28x28)")
        upload_button.click(
            predict_from_upload,
            inputs=[upload_input, model_choice],
            outputs=[upload_output_text, upload_output_img],
        )

    with gr.Tab("Draw"):
        draw_input = gr.Sketchpad(label="Draw a digit", type="numpy")
        draw_button = gr.Button("Predict")
        draw_output_text = gr.Textbox(label="Result")
        draw_output_img = gr.Image(label="Preprocessed (28x28)")
        draw_button.click(
            predict_from_drawing,
            inputs=[draw_input, model_choice],
            outputs=[draw_output_text, draw_output_img],
        )

if __name__ == "__main__":
    demo.launch()