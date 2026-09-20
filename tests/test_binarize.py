import os
import sys

import cv2
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from preprocessing.techniques import to_gray, threshold_fixed, threshold_otsu

folder = os.path.join(ROOT, "data", "test_images")
out_folder = os.path.join(ROOT, "results", "binarization")
os.makedirs(out_folder, exist_ok=True)

for filename in sorted(os.listdir(folder)):
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img = cv2.imread(os.path.join(folder, filename))
    if img is None:
        print(f"Could not read {filename}")
        continue

    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    axes[0].imshow(to_gray(img), cmap='gray'); axes[0].set_title(filename)
    axes[1].imshow(threshold_fixed(img), cmap='gray'); axes[1].set_title("Fixed (127)")
    axes[2].imshow(threshold_otsu(img), cmap='gray'); axes[2].set_title("Otsu")
    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    fig.savefig(os.path.join(out_folder, f"compare_{os.path.splitext(filename)[0]}.png"), dpi=150)
    plt.close(fig)

print("Saved to", out_folder)