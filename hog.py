import time
import numpy as np
from skimage.feature import hog
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load MNIST
print("Loading MNIST...")
mnist = fetch_openml("mnist_784", version=1, as_frame=False)
X, y = mnist["data"], mnist["target"]

N_SAMPLES = 10000  # keep consistent with Week 3 for fair comparison
X, y = X[:N_SAMPLES], y[:N_SAMPLES]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# 2. Extract HOG features (images are 784 = 28x28 flattened)
def extract_hog_features(X):
    features = []
    for row in X:
        img = row.reshape(28, 28)
        feat = hog(
            img,
            orientations=9,
            pixels_per_cell=(4, 4),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
        )
        features.append(feat)
    return np.array(features)

print("Extracting HOG features (train)...")
X_train_hog = extract_hog_features(X_train)
print("Extracting HOG features (test)...")
X_test_hog = extract_hog_features(X_test)
print(f"HOG feature vector length: {X_train_hog.shape[1]}")

models = {
    "SVM (RBF) on HOG": SVC(kernel="rbf"),
    "KNN (k=5) on HOG": KNeighborsClassifier(n_neighbors=5),
}

results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    start_train = time.time()
    model.fit(X_train_hog, y_train)
    train_time = time.time() - start_train

    start_infer = time.time()
    y_pred = model.predict(X_test_hog)
    infer_time = time.time() - start_infer

    acc = accuracy_score(y_test, y_pred)

    results.append({
        "model": name,
        "accuracy": acc,
        "train_time_sec": train_time,
        "inference_time_sec": infer_time,
    })

    print(f"{name}: accuracy={acc:.4f}, train_time={train_time:.2f}s, inference_time={infer_time:.4f}s")
    print(classification_report(y_test, y_pred, digits=3))

# Summary table
print("\n" + "=" * 60)
print(f"{'Model':<25}{'Accuracy':<12}{'Train (s)':<12}{'Infer (s)':<12}")
print("=" * 60)
for r in results:
    print(f"{r['model']:<25}{r['accuracy']:<12.4f}{r['train_time_sec']:<12.2f}{r['inference_time_sec']:<12.4f}")

print("\nCompare against Week 3 raw-pixel results:")
print(f"{'KNN (k=5) raw pixels':<25}{'0.9375':<12}{'0.01':<12}{'1.5523':<12}")