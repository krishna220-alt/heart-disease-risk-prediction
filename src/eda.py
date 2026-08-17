"""
Exploratory Data Analysis - UCI Heart Disease Dataset
Generates summary stats and saves plots to results/
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

DATA_PATH = "../data/heart.csv"
OUT_DIR = "../results"
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_style("whitegrid")

df = pd.read_csv(DATA_PATH)

# ---- Column meanings (for README/report use) ----
COLUMN_DESC = {
    "age": "Age in years",
    "sex": "1 = male, 0 = female",
    "cp": "Chest pain type (0-3)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (1 = true)",
    "restecg": "Resting ECG results (0-2)",
    "thalach": "Max heart rate achieved",
    "exang": "Exercise induced angina (1 = yes)",
    "oldpeak": "ST depression induced by exercise",
    "slope": "Slope of peak exercise ST segment",
    "ca": "Number of major vessels (0-3) colored by fluoroscopy",
    "thal": "Thalassemia (0-3 categories)",
    "target": "1 = heart disease present, 0 = absent",
}

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape}")
print(f"\nMissing values:\n{df.isnull().sum().sum()} total")
print(f"\nClass balance (target):\n{df['target'].value_counts()}")
print(f"Class ratio: {df['target'].value_counts(normalize=True).round(3).to_dict()}")

print("\n" + "=" * 60)
print("SUMMARY STATISTICS")
print("=" * 60)
print(df.describe().T)

# ---- Save summary stats to file ----
with open(f"{OUT_DIR}/eda_summary.txt", "w") as f:
    f.write("UCI HEART DISEASE DATASET - EDA SUMMARY\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Shape: {df.shape}\n\n")
    f.write("Class balance:\n")
    f.write(str(df['target'].value_counts()) + "\n\n")
    f.write("Class ratio (mild imbalance, 54.5% vs 45.5%):\n")
    f.write(str(df['target'].value_counts(normalize=True).round(3)) + "\n\n")
    f.write("Missing values: " + str(df.isnull().sum().sum()) + "\n\n")
    f.write("Summary statistics:\n")
    f.write(str(df.describe().T) + "\n")

# ---- Plot 1: Class distribution ----
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="target", palette=["#4C72B0", "#C44E52"])
plt.title("Target Class Distribution (0 = No Disease, 1 = Disease)")
plt.xlabel("Heart Disease")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/class_distribution.png", dpi=150)
plt.close()

# ---- Plot 2: Correlation heatmap ----
plt.figure(figsize=(11, 9))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/correlation_heatmap.png", dpi=150)
plt.close()

# ---- Plot 3: Age distribution by target ----
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="age", hue="target", kde=True, bins=20, palette=["#4C72B0", "#C44E52"])
plt.title("Age Distribution by Heart Disease Status")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/age_distribution.png", dpi=150)
plt.close()

# ---- Plot 4: Key clinical features by target ----
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
sns.boxplot(data=df, x="target", y="thalach", ax=axes[0, 0])
axes[0, 0].set_title("Max Heart Rate vs Disease")
sns.boxplot(data=df, x="target", y="oldpeak", ax=axes[0, 1])
axes[0, 1].set_title("ST Depression (oldpeak) vs Disease")
sns.boxplot(data=df, x="target", y="chol", ax=axes[1, 0])
axes[1, 0].set_title("Cholesterol vs Disease")
sns.boxplot(data=df, x="target", y="trestbps", ax=axes[1, 1])
axes[1, 1].set_title("Resting BP vs Disease")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/clinical_features_boxplots.png", dpi=150)
plt.close()

print(f"\nAll EDA plots + summary saved to {OUT_DIR}/")
