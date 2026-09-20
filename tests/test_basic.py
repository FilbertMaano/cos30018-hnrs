import os
import sys

import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from preprocessing import preprocess_basic

# Load MNIST just to grab a sample image to test with
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Grab one sample image (already 28x28, already grayscale — good baseline test)
sample_image = x_train[0]
sample_label = y_train[0]

# Run it through your preprocessing function
processed_image = preprocess_basic(sample_image)

# Show before and after side by side
fig, axes = plt.subplots(1, 2, figsize=(6, 3))

axes[0].imshow(sample_image, cmap='gray')
axes[0].set_title(f"Original (label: {sample_label})")
axes[0].axis('off')

axes[1].imshow(processed_image, cmap='gray')
axes[1].set_title("After preprocess_basic()")
axes[1].axis('off')

plt.tight_layout()
plt.show()

# Sanity checks — these should always pass for a correct pipeline
print("Output shape:", processed_image.shape)      # expect (28, 28)
print("Output dtype:", processed_image.dtype)       # expect float32
print("Min/Max values:", processed_image.min(), processed_image.max())  # expect 0.0 to 1.0