# Q2 Part B – Random Forest experiments on Intel Image Classification dataset

import os
import time

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


BASE_DIR = r"C:/Users/Alvis/Documents/MLProject/archive" 
TRAIN_DIR = os.path.join(BASE_DIR, "seg_train", "seg_train")
TEST_DIR  = os.path.join(BASE_DIR, "seg_test", "seg_test")


def load_intel_images(train_dir, test_dir, img_size=(64, 64)):
    """
    Load images from Intel Image Classification dataset,
    resize to img_size, scale pixels to [0,1], and flatten.

    Returns:
        X : np.ndarray, shape (n_samples, n_features)
        y : np.ndarray, shape (n_samples,)
        label_to_index : dict mapping class name -> integer label
    """
    X = []
    y = []
    label_to_index = {}

    def process_split(split_dir):
        nonlocal X, y, label_to_index
        for class_name in os.listdir(split_dir):
            class_path = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_path):
                continue

            # create numeric label if new class
            if class_name not in label_to_index:
                label_to_index[class_name] = len(label_to_index)
            label_idx = label_to_index[class_name]

            for fname in os.listdir(class_path):
                if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                img_path = os.path.join(class_path, fname)

                # open, convert to RGB, resize
                img = Image.open(img_path).convert("RGB")
                img = img.resize(img_size)

                arr = np.array(img, dtype=np.float32) / 255.0  # scale to [0,1]
                X.append(arr.flatten())
                y.append(label_idx)

    print("Loading training images...")
    process_split(train_dir)
    print("Loading test images...")
    process_split(test_dir)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    print("Total samples:", X.shape[0])
    print("Number of classes:", len(label_to_index))
    print("Label mapping:", label_to_index)

    return X, y, label_to_index



X, y, label_to_index = load_intel_images(TRAIN_DIR, TEST_DIR, img_size=(64, 64))

# Standard train/test split (80/20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print("Train shape:", X_train.shape, " Test shape:", X_test.shape)


n_estimators_list = [1, 10, 50, 100, 300]
rf_accuracies = []

for n in n_estimators_list:
    print(f"\nTraining Random Forest with n_estimators={n} ...")
    rf = RandomForestClassifier(
        n_estimators=n,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    rf_accuracies.append(acc)
    print(f"Test accuracy (n_estimators={n}): {acc:.4f}")

# Plot: accuracy vs n_estimators
plt.figure()
plt.plot(n_estimators_list, rf_accuracies, marker="o")
plt.xlabel("Number of trees (n_estimators)")
plt.ylabel("Test accuracy")
plt.title("Random Forest on Intel Images: Accuracy vs n_estimators")
plt.grid(True)
plt.show()

# ----- Single Decision Tree -----
dt = DecisionTreeClassifier(random_state=42)

print("\nTraining single Decision Tree (default)...")
start_dt = time.perf_counter()
dt.fit(X_train, y_train)
end_dt = time.perf_counter()

y_pred_dt = dt.predict(X_test)
dt_acc = accuracy_score(y_test, y_pred_dt)
dt_time = end_dt - start_dt

print("=== Decision Tree (default) ===")
print(f"Test accuracy:  {dt_acc:.4f}")
print(f"Training time: {dt_time:.4f} seconds")

# ----- Random Forest (default parameters) -----
rf_default = RandomForestClassifier(random_state=42, n_jobs=-1)

print("\nTraining Random Forest (default)...")
start_rf = time.perf_counter()
rf_default.fit(X_train, y_train)
end_rf = time.perf_counter()

y_pred_rf = rf_default.predict(X_test)
rf_acc = accuracy_score(y_test, y_pred_rf)
rf_time = end_rf - start_rf

print("=== Random Forest (default) ===")
print(f"Test accuracy:  {rf_acc:.4f}")
print(f"Training time: {rf_time:.4f} seconds")

# 6. Short summary for your report

print("\n=== Summary: Decision Tree vs Random Forest (Intel Images) ===")
print(f"Decision Tree  - Accuracy: {dt_acc:.4f}, Train time: {dt_time:.4f} s")
print(f"Random Forest  - Accuracy: {rf_acc:.4f}, Train time: {rf_time:.4f} s")
