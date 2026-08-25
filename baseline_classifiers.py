"For testing only, delete this file after testing is complete."

import time
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

# 1. Load MNIST
print("Loading MNIST...")
mnist = fetch_openml("mnist_784", version=1, as_frame=False)
X, y = mnist["data"], mnist["target"]

# Use a subset for speed during development (remove/increase for final results)
N_SAMPLES = 10000
X, y = X[:N_SAMPLES], y[:N_SAMPLES]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# Normalize pixel values to [0, 1]
X_train = X_train / 255.0
X_test = X_test / 255.0

models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
}

results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train

    start_infer = time.time()
    y_pred = model.predict(X_test)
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