"""
Heart Disease Risk Prediction - Interactive Streamlit App
Run with: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="Heart Disease Risk Predictor", page_icon="❤️", layout="wide")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

@st.cache_resource
def load_model():
    model = joblib.load(f"{MODEL_DIR}/random_forest.pkl")
    return model

@st.cache_resource
def get_explainer(_model):
    return shap.TreeExplainer(_model)

model = load_model()
explainer = get_explainer(model)

st.title("❤️ Heart Disease Risk Predictor")
st.caption(
    "Trained on the UCI Heart Disease dataset (303 patients) using a Random Forest "
    "model (ROC-AUC ≈ 0.92). This is an educational/research demo, **not a medical "
    "diagnostic tool** — always consult a doctor."
)

st.divider()

col1, col2 = st.columns([1, 1.3])

with col1:
    st.subheader("Patient Information")

    age = st.slider("Age", 20, 90, 50)
    sex = st.selectbox("Sex", options=[("Male", 1), ("Female", 0)], format_func=lambda x: x[0])[1]
    cp = st.selectbox(
        "Chest Pain Type", options=[
            ("Typical angina", 0), ("Atypical angina", 1),
            ("Non-anginal pain", 2), ("Asymptomatic", 3)
        ], format_func=lambda x: x[0])[1]
    trestbps = st.slider("Resting Blood Pressure (mm Hg)", 80, 220, 120)
    chol = st.slider("Serum Cholesterol (mg/dl)", 100, 600, 240)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl?", options=[("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
    restecg = st.selectbox(
        "Resting ECG Result", options=[
            ("Normal", 0), ("ST-T wave abnormality", 1), ("Left ventricular hypertrophy", 2)
        ], format_func=lambda x: x[0])[1]
    thalach = st.slider("Max Heart Rate Achieved", 60, 220, 150)
    exang = st.selectbox("Exercise Induced Angina?", options=[("No", 0), ("Yes", 1)], format_func=lambda x: x[0])[1]
    oldpeak = st.slider("ST Depression (exercise vs rest)", 0.0, 6.5, 1.0, step=0.1)
    slope = st.selectbox(
        "Slope of Peak Exercise ST Segment", options=[
            ("Upsloping", 0), ("Flat", 1), ("Downsloping", 2)
        ], format_func=lambda x: x[0])[1]
    ca = st.selectbox("Number of Major Vessels Colored (0-3)", options=[0, 1, 2, 3])
    thal = st.selectbox(
        "Thalassemia", options=[
            ("Normal", 1), ("Fixed defect", 2), ("Reversible defect", 3)
        ], format_func=lambda x: x[0])[1]

    predict_btn = st.button("🔍 Predict Risk", type="primary", use_container_width=True)

with col2:
    st.subheader("Prediction & Explanation")

    if predict_btn:
        input_df = pd.DataFrame([{
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
            "chol": chol, "fbs": fbs, "restecg": restecg, "thalach": thalach,
            "exang": exang, "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
        }])

        proba = model.predict_proba(input_df)[0, 1]
        pred = model.predict(input_df)[0]

        if pred == 1:
            st.error(f"### ⚠️ Higher Risk of Heart Disease\n**Predicted probability: {proba*100:.1f}%**")
        else:
            st.success(f"### ✅ Lower Risk of Heart Disease\n**Predicted probability: {proba*100:.1f}%**")

        st.progress(min(int(proba * 100), 100))

        st.markdown("#### Why this prediction? (SHAP explanation)")
        st.caption("Red = pushes risk up, Blue = pushes risk down")

        shap_values = explainer.shap_values(input_df)
        if isinstance(shap_values, list):
            sv = shap_values[1][0]
            base_value = explainer.expected_value[1]
        elif shap_values.ndim == 3:
            sv = shap_values[0, :, 1]
            base_value = explainer.expected_value[1]
        else:
            sv = shap_values[0]
            base_value = explainer.expected_value

        explanation = shap.Explanation(
            values=sv, base_values=base_value,
            data=input_df.iloc[0], feature_names=input_df.columns.tolist()
        )

        fig, ax = plt.subplots(figsize=(8, 5))
        shap.plots.waterfall(explanation, show=False)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    else:
        st.info("👈 Fill in patient details and click **Predict Risk** to see the result and explanation.")

st.divider()
with st.expander("📊 About the model"):
    st.markdown("""
    - **Dataset**: UCI Heart Disease (Cleveland), 303 patients, 13 clinical features
    - **Model**: Random Forest (300 trees, max depth 5, class-weight balanced)
    - **Performance**: Test ROC-AUC ≈ 0.92, Recall on disease class ≈ 0.97
    - **Why Random Forest**: Best balance of ROC-AUC and recall among Logistic
      Regression, Random Forest, and XGBoost — see `results/model_comparison.csv`
      in the repo for the full comparison.
    - **Explainability**: SHAP (SHapley Additive exPlanations) TreeExplainer is
      used to show exactly which features pushed each prediction up or down,
      rather than treating the model as a black box.
    """)
