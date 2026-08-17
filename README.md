# ❤️ Heart Disease Risk Prediction with Explainable AI

A machine learning project that predicts heart disease risk from clinical data and
**explains why** each prediction was made, using SHAP (SHapley Additive exPlanations).
Built on the UCI Heart Disease (Cleveland) dataset, with proper methodology: stratified
train/test splitting, 5-fold cross-validation, class-imbalance handling, multi-metric
evaluation, and error analysis — not just a single accuracy number.

**[▶ Live demo instructions](#running-the-app)** · Random Forest achieves **ROC-AUC 0.92**
on held-out test data.

---

## 1. Problem Statement

Cardiovascular disease is one of the leading causes of death worldwide. Early risk
screening from routinely-collected clinical measurements (blood pressure, cholesterol,
ECG results, etc.) can help flag patients for further testing before symptoms become
severe.

This project asks: **given a patient's basic clinical measurements, can we (a) predict
their heart disease risk reliably, and (b) explain which factors are driving that
prediction, in a way a doctor could sanity-check?**

Explainability matters here as much as accuracy — a black-box model that a clinician
can't interrogate is much less useful in practice than a slightly-less-accurate model
whose reasoning is transparent.

## 2. Dataset

- **Source**: UCI Heart Disease Dataset (Cleveland subset), 303 patients, 13 clinical
  features + binary target (disease present / absent).
- **Features**: age, sex, chest pain type, resting blood pressure, cholesterol,
  fasting blood sugar, resting ECG, max heart rate, exercise-induced angina, ST
  depression (oldpeak), ST segment slope, number of major vessels, thalassemia type.
- **Class balance**: 165 disease-positive vs. 138 disease-negative (54.5% / 45.5%) —
  a *mild* imbalance, handled via `class_weight="balanced"` / `scale_pos_weight`
  rather than synthetic oversampling (SMOTE), since the imbalance isn't severe enough
  to warrant it and oversampling on a 303-row dataset risks overfitting on duplicated
  synthetic minority samples.
- **Missing values**: none.

Full EDA (class distribution, correlation heatmap, feature distributions by class) is
in [`src/eda.py`](src/eda.py) and [`results/`](results/).

## 3. Methodology

| Step | What was done | Why |
|---|---|---|
| **Splitting** | 80/20 stratified train/test split | Preserves class ratio in both sets on a small dataset |
| **Validation** | 5-fold stratified cross-validation on the training set | A single train/test split can be lucky/unlucky on only 303 rows; CV checks stability |
| **Imbalance handling** | `class_weight="balanced"` (LR, RF), `scale_pos_weight` (XGBoost) | Mild imbalance, so re-weighting rather than oversampling |
| **Feature scaling** | StandardScaler, applied only to Logistic Regression | Tree-based models are scale-invariant; LR is not |
| **Models compared** | Logistic Regression, Random Forest, XGBoost | Spans a simple linear baseline to two tree ensembles of differing complexity |
| **Metrics** | Accuracy, Precision, Recall, F1, ROC-AUC (not accuracy alone) | Recall matters most in screening — a missed disease case (false negative) is worse than a false alarm |
| **Explainability** | SHAP TreeExplainer (global + per-patient) | Shows *which* features drove *each* prediction, not just overall feature importance |
| **Error analysis** | Manual inspection of misclassified cases, split by false-negative vs. false-positive | Understand *where* and *why* the model fails, not just that it does |

## 4. Results

| Model | CV ROC-AUC (mean ± std) | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.889 ± 0.061 | 0.787 | 0.763 | 0.879 | 0.817 | 0.871 |
| **Random Forest** | **0.893 ± 0.056** | **0.820** | 0.762 | **0.970** | **0.853** | **0.917** |
| XGBoost | 0.863 ± 0.060 | 0.770 | 0.757 | 0.848 | 0.800 | 0.846 |

**Random Forest performs best overall** and is used as the final model. Notably it
achieves **0.97 recall** on the disease class — it misses very few actual disease
cases, which is the right tradeoff for a *screening* tool (a false alarm sends someone
for an extra test; a missed case does not).

XGBoost underperforming Random Forest here is a bit counter-intuitive but expected on
a dataset this small (242 training rows) — XGBoost's extra flexibility is more prone
to overfitting without much more data or heavier regularization tuning; Random
Forest's simpler bagged trees generalize better at this scale.

See [`results/model_comparison.csv`](results/model_comparison.csv),
[`results/roc_comparison.png`](results/roc_comparison.png), and
[`results/confusion_matrices.png`](results/confusion_matrices.png) for full details.

## 5. Explainability (SHAP)

Global feature importance (mean absolute SHAP value across all test patients):

| Rank | Feature | Meaning |
|---|---|---|
| 1 | `cp` (chest pain type) | Type of chest pain reported |
| 2 | `thal` (thalassemia) | Blood disorder test result |
| 3 | `ca` (major vessels) | Number of vessels colored by fluoroscopy |
| 4 | `oldpeak` (ST depression) | ECG stress-test measurement |
| 5 | `exang` (exercise angina) | Chest pain triggered by exercise |

Full ranking: [`results/shap_feature_ranking.csv`](results/shap_feature_ranking.csv).
Visualizations: [`results/shap_summary_beeswarm.png`](results/shap_summary_beeswarm.png)
(shows direction + magnitude of each feature's effect) and
[`results/shap_individual_waterfall.png`](results/shap_individual_waterfall.png)
(shows the reasoning behind one specific patient's prediction).

## 6. Error Analysis

11 of 61 test cases (18%) were misclassified by the Random Forest model. Full breakdown
of false positives vs. false negatives, and the clinical reasoning for why false
negatives matter more in a screening context, is in
[`results/error_analysis.txt`](results/error_analysis.txt).

## 7. Limitations

- **Small dataset** (303 patients from one hospital) — results may not generalize to
  other populations, age ranges, or demographics not well represented in this data.
- **No external validation set** — all evaluation is on a held-out split of the same
  source dataset, not an independent cohort.
- **This is a research/educational demo, not a clinical tool.** It should never be used
  for actual medical decisions without validation by qualified clinicians on
  appropriate data.
- Hyperparameters were manually chosen based on reasonable defaults + light tuning,
  not an exhaustive grid/Bayesian search — there's likely a bit more performance on
  the table with heavier tuning, though gains would probably be marginal on a dataset
  this small.

## 8. Project Structure

```
heart-disease-project/
├── data/
│   └── heart.csv                  # UCI Heart Disease dataset
├── src/
│   ├── eda.py                     # Exploratory data analysis
│   ├── train_models.py            # Train + evaluate LR / RF / XGBoost
│   └── explainability.py          # SHAP explanations + error analysis
├── models/                        # Saved trained models (.pkl)
├── results/                       # Plots, metrics, SHAP outputs
├── app/
│   └── app.py                     # Streamlit interactive demo
├── requirements.txt
└── README.md
```

## 9. Running the App

```bash
git clone <this-repo-url>
cd heart-disease-project
pip install -r requirements.txt

# Reproduce the full pipeline (optional, models are already saved in models/)
cd src
python eda.py
python train_models.py
python explainability.py

# Launch the interactive risk predictor
cd ../app
streamlit run app.py
```

The app lets you enter a patient's clinical values and instantly see (1) a risk
prediction with probability, and (2) a SHAP waterfall plot explaining exactly which
factors pushed the prediction up or down.

## 10. Citation

If this dataset is used elsewhere, please credit the original source:

> Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). Heart Disease
> Dataset. UCI Machine Learning Repository.

---

**Author's note**: This project intentionally goes beyond a single-notebook model fit —
it follows a full methodology (baseline comparison → cross-validation → explainability →
error analysis → documented limitations) to reflect how this kind of analysis should be
approached in a research or clinical-decision-support setting.
