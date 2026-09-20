import os
import sys

import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from preprocessing.basic import preprocess_basic
from preprocessing.pipeline import preprocess_updated
from preprocessing.pipeline import preprocess_centered

folder = os.path.join(ROOT, "data", "test_images")
out_folder = os.path.join(ROOT, "results", "updated")
os.makedirs(out_folder, exist_ok=True)

print("Image folder:", folder)
if not os.path.isdir(folder):
    sys.exit("Image folder not found. Check that your photos are in data/test_images")

# Find images in the folder and all its subfolders
files = []
for dirpath, _, names in os.walk(folder):
    for n in names:
        if n.lower().endswith((".jpg", ".jpeg", ".png")):
            files.append(os.path.join(dirpath, n))
files.sort()

print(f"Found {len(files)} images")
if not files:
    sys.exit("No .jpg/.jpeg/.png files in that folder or its subfolders")

saved = 0
for path in files:
    filename = os.path.relpath(path, folder)  
    img = cv2.imread(path)
    if img is None:
        print(f"Could not read {filename}")
        continue

    basic = preprocess_basic(img)
    updated = preprocess_updated(img)
    centered = preprocess_centered(img)

    # Sanity checks on the output format teammates rely on
    ok = (updated.shape == (28, 28) and updated.dtype == np.float32
          and updated.min() >= 0.0 and updated.max() <= 1.0)
    print(f"{filename}: shape={updated.shape}, dtype={updated.dtype}, "
          f"min={updated.min():.2f}, max={updated.max():.2f} -> {'OK' if ok else 'CHECK'}")

    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title(os.path.basename(filename), fontsize=8)
    axes[1].imshow(basic, cmap="gray")
    axes[1].set_title("preprocess_basic()")
    axes[2].imshow(updated, cmap="gray")
    axes[2].set_title("preprocess_updated()")
    axes[3].imshow(centered, cmap="gray")
    axes[3].set_title("preprocess_centered()")
    
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()

    # Flatten subfolder names into the filename so nothing gets overwritten
    safe_name = os.path.splitext(filename)[0].replace(os.sep, "_")
    out_path = os.path.join(out_folder, f"updated_{safe_name}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    saved += 1

print(f"Saved {saved} comparison images to {out_folder}")