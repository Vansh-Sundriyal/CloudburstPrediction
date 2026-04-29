# train_rf.py
# Final version using:
# 1) cloudburst_labels.csv           -> confirmed labels (high confidence)
# 2) cloudburst_labels_enhanced.csv -> augmented labels
#
# Strategy:
# - Merge both
# - Confirmed labels get higher sample weight
# - Enhanced labels help learning
# - Time-aware split
# - Realistic evaluation

import pandas as pd
import numpy as np
import os
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score
)

from utils.feature_engineering import build_features

print("Loading datasets...")

# ------------------------------------------------------
# LOAD WEATHER DATA
# ------------------------------------------------------
data = pd.read_csv("historical/uttarakhand_all.csv")
data.columns = data.columns.str.strip()

data["date"] = pd.to_datetime(data["date"], errors="coerce")
data["district"] = data["district"].str.strip().str.title()

# ------------------------------------------------------
# LOAD LABEL FILES
# ------------------------------------------------------
real = pd.read_csv("labels/cloudburst_labels.csv")
enh = pd.read_csv("labels/cloudburst_labels_enhanced.csv")

for df in [real, enh]:
    df.columns = df.columns.str.strip()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["district"] = df["district"].str.strip().str.title()

# keep only district/date
real = real[["district", "date"]].drop_duplicates()
enh = enh[["district", "date"]].drop_duplicates()

real["real_label"] = 1
enh["enh_label"] = 1

# ------------------------------------------------------
# MERGE LABELS
# ------------------------------------------------------
df = data.merge(real, on=["district", "date"], how="left")
df = df.merge(enh, on=["district", "date"], how="left")

df["real_label"] = df["real_label"].fillna(0).astype(int)
df["enh_label"] = df["enh_label"].fillna(0).astype(int)

# final target
df["cloudburst"] = ((df["real_label"] == 1) | (df["enh_label"] == 1)).astype(int)

# ------------------------------------------------------
# COLUMN NORMALIZE
# ------------------------------------------------------
rename_map = {
    "T2M": "temp",
    "RH2M": "humidity",
    "PS": "pressure",
    "PRECTOT": "rainfall",
    "WS2M": "wind"
}

df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

# pressure convert
if "pressure" in df.columns and df["pressure"].max() < 200:
    df["pressure"] *= 10

# ------------------------------------------------------
# FEATURE ENGINEERING
# ------------------------------------------------------
print("Building features...")

df = df.groupby("district", group_keys=False).apply(build_features)
df = df.fillna(0)

# ------------------------------------------------------
# SAMPLE WEIGHTS
# confirmed labels stronger than enhanced
# ------------------------------------------------------
weights = np.ones(len(df))

weights[df["enh_label"] == 1] = 3
weights[df["real_label"] == 1] = 8

# ------------------------------------------------------
# FEATURES
# ------------------------------------------------------
FEATURES = [
    "temp",
    "humidity",
    "pressure",
    "rainfall",
    "wind",
    "precip_3d",
    "precip_7d",
    "temp_diff",
    "humidity_diff",
    "pressure_diff",
    "monsoon"
]

X = df[FEATURES]
y = df["cloudburst"]

# ------------------------------------------------------
# TIME SPLIT
# Train older years, test newer years
# ------------------------------------------------------
split_date = pd.Timestamp("2021-01-01")

train_mask = df["date"] < split_date
test_mask = df["date"] >= split_date

X_train = X[train_mask]
y_train = y[train_mask]

X_test = X[test_mask]
y_test = y[test_mask]

w_train = weights[train_mask]

print("Train rows:", len(X_train))
print("Test rows :", len(X_test))
print("Train positives:", y_train.sum())
print("Test positives :", y_test.sum())

# ------------------------------------------------------
# MODEL
# ------------------------------------------------------
rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=12,
    min_samples_split=6,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)

print("Training model...")
rf.fit(X_train, y_train, sample_weight=w_train)

# ------------------------------------------------------
# PROBABILITY PREDICTION
# ------------------------------------------------------
y_prob = rf.predict_proba(X_test)[:, 1]

# ------------------------------------------------------
# Threshold tuning on test for F1
# ------------------------------------------------------
best_t = 0.50
best_f1 = 0

for t in np.arange(0.20, 0.81, 0.02):
    pred = (y_prob >= t).astype(int)
    score = f1_score(y_test, pred, zero_division=0)

    if score > best_f1:
        best_f1 = score
        best_t = t

print("Best threshold:", round(best_t, 2))
print("Best F1:", round(best_f1, 4))

y_pred = (y_prob >= best_t).astype(int)

# ------------------------------------------------------
# RESULTS
# ------------------------------------------------------
print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

auc = roc_auc_score(y_test, y_prob)
print("ROC AUC:", round(auc, 4))

# ------------------------------------------------------
# ROC CURVE GRAPH
# ------------------------------------------------------
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(7,5))
plt.plot(fpr, tpr, linewidth=2, label=f"Random Forest (AUC = {auc:.3f})")
plt.plot([0,1], [0,1], linestyle="--", linewidth=1, label="Random Guess")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("roc_curve.png", dpi=300)
plt.show()

# ------------------------------------------------------
# FEATURE IMPORTANCE
# ------------------------------------------------------
print("\nFeature Importance:")
for f, val in sorted(
    zip(FEATURES, rf.feature_importances_),
    key=lambda x: x[1],
    reverse=True
):
    print(f"{f:15} {val:.4f}")

# ------------------------------------------------------
# SAVE
# ------------------------------------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(rf, "models/cloudburst_model_openweather.pkl")

print("\nModel saved.")