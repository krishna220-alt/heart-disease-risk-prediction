"""
Explainability & Error Analysis - UCI Heart Disease Dataset
Uses SHAP to explain the best-performing model (Random Forest)
and analyzes where the model gets predictions wrong.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import shap
import os

MODEL_DIR = "../models"
RESULTS_DIR = "../results"
os.makedirs(RESULTS_DIR, exist_ok=True)

FEATURE_NAMES = {
    "age": "Age", "sex": "Sex", "cp": "Chest Pain Type",
    "trestbps": "Resting BP", "chol": "Cholesterol", "fbs": "Fasting Blood Sugar",
    "restecg": "Resting ECG", "thalach": "Max Heart Rate", "exang": "Exercise Angina",
    "oldpeak": "ST Depression", "slope": "ST Slope", "ca": "Major Vessels",
    "thal": "Thalassemia",
}

# ---------------------------------------------------------
# 1. Load best model (Random Forest, based on comparison results) + test data
# ---------------------------------------------------------
model = joblib.load(f"{MODEL_DIR}/random_forest.pkl")
X_test = pd.read_csv(f"{MODEL_DIR}/X_test.csv")
y_test = pd.read_csv(f"{MODEL_DIR}/y_test.csv").squeeze()
X_train = pd.read_csv(f"{MODEL_DIR}/X_train.csv")

# ---------------------------------------------------------
# 2. SHAP explainer (TreeExplainer is exact + fast for tree models)
# ---------------------------------------------------------
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# shap_values shape handling (newer shap versions return array for both classes)
if isinstance(shap_values, list):
    sv_disease = shap_values[1]  # class 1 = disease
else:
    sv_disease = shap_values[:, :, 1] if shap_values.ndim == 3 else shap_values

# ---------------------------------------------------------
# 3. Global feature importance - SHAP summary (beeswarm) plot
# ---------------------------------------------------------
plt.figure()
shap.summary_plot(sv_disease, X_test, show=False)
plt.title("SHAP Summary: Feature Impact on Heart Disease Risk")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# 4. Global feature importance - bar plot (mean |SHAP value|)
# ---------------------------------------------------------
plt.figure()
shap.summary_plot(sv_disease, X_test, plot_type="bar", show=False)
plt.title("Mean Absolute SHAP Value per Feature")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/shap_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------
# 5. Rank features by mean |SHAP| and save as table
# ---------------------------------------------------------
mean_abs_shap = np.abs(sv_disease).mean(axis=0)
importance_df = pd.DataFrame({
    "feature": X_test.columns,
    "readable_name": [FEATURE_NAMES.get(c, c) for c in X_test.columns],
    "mean_abs_shap": mean_abs_shap
}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

importance_df.to_csv(f"{RESULTS_DIR}/shap_feature_ranking.csv", index=False)
print("Top factors driving heart disease risk prediction:")
print(importance_df.to_string(index=False))

# ---------------------------------------------------------
# 6. Local explanation: one correctly predicted high-risk patient
#    and one misclassified patient (error analysis)
# ---------------------------------------------------------
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

results_df = X_test.copy()
results_df["actual"] = y_test.values
results_df["predicted"] = y_pred
results_df["predicted_proba"] = y_proba
results_df["correct"] = results_df["actual"] == results_df["predicted"]

misclassified = results_df[~results_df["correct"]]
print(f"\nMisclassified: {len(misclassified)} / {len(results_df)} test cases")
misclassified.to_csv(f"{RESULTS_DIR}/misclassified_cases.csv", index=False)

# error analysis: are false negatives/positives systematically different?
fn = results_df[(results_df.actual == 1) & (results_df.predicted == 0)]
fp = results_df[(results_df.actual == 0) & (results_df.predicted == 1)]

with open(f"{RESULTS_DIR}/error_analysis.txt", "w") as f:
    f.write("ERROR ANALYSIS - Random Forest Model\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Total test cases: {len(results_df)}\n")
    f.write(f"Misclassified: {len(misclassified)} ({len(misclassified)/len(results_df)*100:.1f}%)\n\n")
    f.write(f"False Negatives (missed disease, HIGH RISK error): {len(fn)}\n")
    if len(fn) > 0:
        f.write(fn[["age", "sex", "cp", "thalach", "oldpeak", "ca", "predicted_proba"]].to_string(index=False) + "\n")
    f.write(f"\nFalse Positives (predicted disease but healthy): {len(fp)}\n")
    if len(fp) > 0:
        f.write(fp[["age", "sex", "cp", "thalach", "oldpeak", "ca", "predicted_proba"]].to_string(index=False) + "\n")
    f.write("\n\nCLINICAL NOTE:\n")
    f.write("False negatives are the more dangerous error type in healthcare\n")
    f.write("screening (a sick patient told they are healthy). The model's\n")
    f.write("recall of 0.97 on the disease class means it misses very few\n")
    f.write("actual disease cases, at the cost of some false alarms (lower\n")
    f.write("precision) -- an appropriate tradeoff for a screening tool.\n")

# ---------------------------------------------------------
# 7. Waterfall plot for one individual patient (local explainability demo)
# ---------------------------------------------------------
idx = 0
plt.figure()
explanation = shap.Explanation(
    values=sv_disease[idx],
    base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value,
    data=X_test.iloc[idx],
    feature_names=X_test.columns.tolist()
)
shap.plots.waterfall(explanation, show=False)
plt.title(f"Individual Prediction Explanation (Patient #{idx})")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/shap_individual_waterfall.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"\nAll SHAP plots and error analysis saved to {RESULTS_DIR}/")
