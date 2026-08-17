"""
Model Training & Evaluation - UCI Heart Disease Dataset
Compares Logistic Regression, Random Forest, and XGBoost
with proper methodology: stratified split, cross-validation,
class imbalance handling, and multiple evaluation metrics.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

DATA_PATH = "../data/heart.csv"
MODEL_DIR = "../models"
RESULTS_DIR = "../results"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

RANDOM_STATE = 42

# ---------------------------------------------------------
# 1. Load and split data (stratified -> preserves class ratio)
# ---------------------------------------------------------
df = pd.read_csv(DATA_PATH)
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")
print(f"Train class balance:\n{y_train.value_counts(normalize=True).round(3)}")

# ---------------------------------------------------------
# 2. Scale features (needed for Logistic Regression;
#    tree models don't strictly need it but doesn't hurt)
# ---------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")

# ---------------------------------------------------------
# 3. Define models
#    - class_weight='balanced' handles the mild class imbalance
#      (54.5% vs 45.5%) without needing SMOTE oversampling here,
#      since the imbalance is mild rather than severe.
# ---------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=5, class_weight="balanced",
        random_state=RANDOM_STATE
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        eval_metric="logloss", random_state=RANDOM_STATE,
        scale_pos_weight=(y_train.value_counts()[0] / y_train.value_counts()[1])
    ),
}

# ---------------------------------------------------------
# 4. Train, cross-validate, and evaluate each model
# ---------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results = {}
roc_data = {}

for name, model in models.items():
    # Logistic Regression benefits from scaled features; trees can use raw
    if name == "Logistic Regression":
        Xtr, Xte = X_train_scaled, X_test_scaled
    else:
        Xtr, Xte = X_train, X_test

    # 5-fold cross-validation on training set (checks stability, not just
    # a single lucky train/test split)
    cv_scores = cross_val_score(model, Xtr, y_train, cv=cv, scoring="roc_auc")

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_proba = model.predict_proba(Xte)[:, 1]

    metrics = {
        "cv_roc_auc_mean": round(cv_scores.mean(), 4),
        "cv_roc_auc_std": round(cv_scores.std(), 4),
        "test_accuracy": round(accuracy_score(y_test, y_pred), 4),
        "test_precision": round(precision_score(y_test, y_pred), 4),
        "test_recall": round(recall_score(y_test, y_pred), 4),
        "test_f1": round(f1_score(y_test, y_pred), 4),
        "test_roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }
    results[name] = metrics
    roc_data[name] = roc_curve(y_test, y_proba)

    print(f"\n{'='*60}\n{name}\n{'='*60}")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"\n  Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
    print(f"\n  Classification Report:\n{classification_report(y_test, y_pred)}")

    # save trained model
    fname = name.lower().replace(" ", "_")
    joblib.dump(model, f"{MODEL_DIR}/{fname}.pkl")

# ---------------------------------------------------------
# 5. Save comparison table
# ---------------------------------------------------------
results_df = pd.DataFrame(results).T
results_df.to_csv(f"{RESULTS_DIR}/model_comparison.csv")
print(f"\n{'='*60}\nMODEL COMPARISON TABLE\n{'='*60}")
print(results_df)

with open(f"{RESULTS_DIR}/model_comparison.json", "w") as f:
    json.dump(results, f, indent=2)

# ---------------------------------------------------------
# 6. ROC curve comparison plot
# ---------------------------------------------------------
plt.figure(figsize=(7, 6))
for name, (fpr, tpr, _) in roc_data.items():
    auc = results[name]["test_roc_auc"]
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/roc_comparison.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# 7. Confusion matrices side by side
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, model) in zip(axes, models.items()):
    Xte = X_test_scaled if name == "Logistic Regression" else X_test
    y_pred = model.predict(Xte)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"])
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/confusion_matrices.png", dpi=150)
plt.close()

# save test split for SHAP script to reuse
X_test.to_csv(f"{MODEL_DIR}/X_test.csv", index=False)
y_test.to_csv(f"{MODEL_DIR}/y_test.csv", index=False)
X_train.to_csv(f"{MODEL_DIR}/X_train.csv", index=False)

print(f"\nAll models saved to {MODEL_DIR}/, results saved to {RESULTS_DIR}/")
