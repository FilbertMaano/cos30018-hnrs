import argparse
import os
import time

import joblib
import numpy as np
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

import config
import dataset


def dataloader_to_numpy(loader):
    """Flatten a torch DataLoader's images/labels into numpy arrays for scikit-learn."""
    images_list, labels_list = [], []
    for images, labels in loader:
        # images: (batch, 1, 28, 28) tensor in [0, 1] -> flatten to (batch, 784) numpy
        images_list.append(images.view(images.size(0), -1).numpy())
        labels_list.append(labels.numpy())
    X = np.concatenate(images_list, axis=0)
    y = np.concatenate(labels_list, axis=0)
    return X, y


def extract_hog_features(X_flat):
    """Convert flattened (N, 784) pixel arrays into HOG feature vectors."""
    features = []
    for row in X_flat:
        img = (row.reshape(config.IMAGE_SIZE, config.IMAGE_SIZE) * 255).astype(np.uint8)
        feat = hog(
            img,
            orientations=9,
            pixels_per_cell=(4, 4),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
        )
        features.append(feat)
    return np.array(features)


CLASSICAL_MODELS = {
    "logreg": {"features": "raw", "estimator": lambda: LogisticRegression(max_iter=200)},
    "naive_bayes": {"features": "raw", "estimator": lambda: GaussianNB()},
    "knn_hog": {"features": "hog", "estimator": lambda: KNeighborsClassifier(n_neighbors=5)},
    "svm_hog": {"features": "hog", "estimator": lambda: SVC(kernel="rbf")},
}


def train_classical_model(model_name, n_samples=None):
    """Train a classical ML model on MNIST and save it to checkpoints/, matching
    train.py's convention of one checkpoint file per model with recorded metrics."""
    config.ensure_dirs()

    if model_name not in CLASSICAL_MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from {list(CLASSICAL_MODELS)}")

    spec = CLASSICAL_MODELS[model_name]

    print(f"model={model_name}  features={spec['features']}")
    print("Loading MNIST via dataset.get_dataloaders()...")
    train_loader, val_loader, test_loader = dataset.get_dataloaders()

    X_train, y_train = dataloader_to_numpy(train_loader)
    X_test, y_test = dataloader_to_numpy(test_loader)

    if n_samples:
        X_train, y_train = X_train[:n_samples], y_train[:n_samples]

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    if spec["features"] == "hog":
        print("Extracting HOG features...")
        X_train_feat = extract_hog_features(X_train)
        X_test_feat = extract_hog_features(X_test)
    else:
        X_train_feat, X_test_feat = X_train, X_test

    model = spec["estimator"]()

    start_train = time.time()
    model.fit(X_train_feat, y_train)
    training_time = time.time() - start_train

    start_infer = time.time()
    y_pred = model.predict(X_test_feat)
    inference_time = time.time() - start_infer

    test_accuracy = accuracy_score(y_test, y_pred)

    print(
        f"\ntest acc {test_accuracy:.4f}  "
        f"train_time {training_time:.2f}s  inference_time {inference_time:.4f}s"
    )
    print(classification_report(y_test, y_pred, digits=3))

    # Save model + metadata, mirroring train.py's checkpoint dict structure
    checkpoint = {
        "model_name": model_name,
        "features": spec["features"],
        "model": model,
        "test_accuracy": test_accuracy,
        "training_time": training_time,
        "inference_time": inference_time,
    }
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, f"{model_name}.joblib")
    joblib.dump(checkpoint, checkpoint_path)
    print(f"Saved checkpoint to {checkpoint_path}")


def main():
    parser = argparse.ArgumentParser(description="Train a classical ML model on MNIST.")
    parser.add_argument("--model", choices=list(CLASSICAL_MODELS), default="svm_hog")
    parser.add_argument(
        "--n-samples", type=int, default=None,
        help="Optionally cap the number of training samples for faster dev runs.",
    )
    args = parser.parse_args()

    train_classical_model(args.model, args.n_samples)


if __name__ == "__main__":
    main()