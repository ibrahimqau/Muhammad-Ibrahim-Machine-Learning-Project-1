# Q2 Part B – Random Forest experiments on Heart Disease UCI dataset

import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


DATA_PATH = "C:/Users/Alvis/Documents/MLProject/heart_cleveland_upload.csv"   # <-- change if your file name is different

df = pd.read_csv(DATA_PATH)


# Features (X) and label (y)
X = df.drop(columns=["condition"])
y = df["condition"]

# Train/test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train size:", X_train.shape, " Test size:", X_test.shape)


n_estimators_list = [1, 10, 50, 100, 300]
rf_accuracies = []

for n in n_estimators_list:
    rf = RandomForestClassifier(
        n_estimators=n,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    rf_accuracies.append(acc)
    print(f"Random Forest (n_estimators={n}) - Test accuracy: {acc:.3f}")

# Plot test accuracy vs n_estimators
plt.figure()
plt.plot(n_estimators_list, rf_accuracies, marker="o")
plt.xlabel("Number of trees (n_estimators)")
plt.ylabel("Test accuracy")
plt.title("Random Forest: Test accuracy vs n_estimators")
plt.grid(True)
plt.show()


# ---- Decision Tree (default) ----
dt = DecisionTreeClassifier(random_state=42)

start_dt = time.perf_counter()
dt.fit(X_train, y_train)
end_dt = time.perf_counter()

y_pred_dt = dt.predict(X_test)
dt_acc = accuracy_score(y_test, y_pred_dt)
dt_train_time = end_dt - start_dt

print("\n=== Single Decision Tree (default) ===")
print(f"Test accuracy: {dt_acc:.3f}")
print(f"Training time: {dt_train_time:.6f} seconds")

# ---- Random Forest (default) ----
rf_default = RandomForestClassifier(random_state=42, n_jobs=-1)

start_rf = time.perf_counter()
rf_default.fit(X_train, y_train)
end_rf = time.perf_counter()

y_pred_rf = rf_default.predict(X_test)
rf_acc = accuracy_score(y_test, y_pred_rf)
rf_train_time = end_rf - start_rf

print("\n=== Random Forest (default) ===")
print(f"Test accuracy: {rf_acc:.3f}")
print(f"Training time: {rf_train_time:.6f} seconds")

print("\n=== Summary: Decision Tree vs Random Forest ===")
print(f"Decision Tree - Accuracy: {dt_acc:.3f}, Train time: {dt_train_time:.6f} s")
print(f"Random Forest - Accuracy: {rf_acc:.3f}, Train time: {rf_train_time:.6f} s")
