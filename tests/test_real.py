import os
import sys

import cv2
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from preprocessing import preprocess_basic

folder = os.path.join(ROOT, "data", "test_images")

print("Looking in:", folder)

for filename in sorted(os.listdir(folder)):
    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img = cv2.imread(os.path.join(folder, filename))
    if img is None:
        print(f"Could not read {filename}")
        continue

    processed = preprocess_basic(img)

    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[0].set_title(filename)
    axes[0].axis('off')
    axes[1].imshow(processed, cmap='gray')
    axes[1].set_title("preprocess_basic()")
    axes[1].axis('off')
    plt.tight_layout()
    plt.show()