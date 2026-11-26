"""Smart Agriculture Crop Recommendation — Streamlit Web Application (Phase 8).

Loads the pre-trained joblib artifact from `models/best_crop_model.joblib`
and provides interactive crop recommendations without retraining any model.
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Agriculture Crop Recommendation",
    page_icon="🌱",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 60%, #43A047 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        color: #FFFFFF;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        font-size: 1rem;
        color: #E8F5E9;
    }
    .recommendation-card {
        background-color: #E8F5E9;
        border-left: 6px solid #2E7D32;
        padding: 1.2rem 1.5rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    .recommendation-crop {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1B5E20;
        margin: 0.2rem 0;
        text-transform: capitalize;
    }
    .disclaimer-box {
        background-color: #FFF8E1;
        border-left: 5px solid #F9A825;
        padding: 0.9rem 1.2rem;
        border-radius: 8px;
        font-size: 0.92rem;
        color: #4E342E;
        margin-top: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Canonical feature order matching the training notebook
DEFAULT_FEATURE_ORDER = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
ARTIFACT_PATH = Path(__file__).resolve().parent / "models" / "best_crop_model.joblib"


@st.cache_resource
def load_model_artifact(path: Path) -> dict:
    """Load the serialized joblib model bundle once and cache it."""
    return joblib.load(path)


# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>🌱 Smart Agriculture Crop Recommendation</h1>
        <p>
            Ensemble Machine Learning decision-support system recommending the most suitable crop
            from soil macronutrients (N, P, K), soil pH, and local climatic conditions.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Artifact Check & Loading
# ---------------------------------------------------------------------
if not ARTIFACT_PATH.exists():
    st.error(
        f"**Model artifact not found at:** `{ARTIFACT_PATH}`\n\n"
        "Please run `notebooks/crop_recommendation.ipynb` from top to bottom (through Phase 7) "
        "to generate `models/best_crop_model.joblib`, then refresh this page."
    )
    st.stop()

try:
    artifact = load_model_artifact(ARTIFACT_PATH)
except Exception as exc:
    st.error(f"Failed to load model artifact from `{ARTIFACT_PATH}`: {exc}")
    st.stop()

feature_names = artifact.get("feature_names", DEFAULT_FEATURE_ORDER)
selected_model_name = artifact["selected_model_name"]
best_model = artifact["best_model"]
all_models = artifact["all_models"]
metadata = artifact.get("metadata", {})

# ---------------------------------------------------------------------
# Sidebar: Model Overview
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("Model Information")
    st.markdown(f"**Primary Model:** `{selected_model_name}`")
    st.markdown(f"**Crop Classes:** `{len(artifact.get('target_class_names', []))}`")
    st.markdown(f"**Input Features:** `{len(feature_names)}`")

    eval_metrics = metadata.get("evaluation_metrics", {})
    if selected_model_name in eval_metrics:
        m = eval_metrics[selected_model_name]
        st.divider()
        st.subheader("Verified Performance")
        st.metric("5-Fold Stratified CV Acc", f"{m['Mean CV Accuracy'] * 100:.2f}%")
        st.metric("Held-Out Test Accuracy", f"{m['Test Accuracy'] * 100:.2f}%")
        st.metric("Macro F1-Score", f"{m['Macro F1-Score'] * 100:.2f}%")

    st.divider()
    st.caption("Models are pre-trained in Jupyter Notebook and loaded from disk for inference only.")

# ---------------------------------------------------------------------
# Input Controls (Ranges calibrated to Crop_recommendation.csv)
# ---------------------------------------------------------------------
st.subheader("1. Enter Soil Nutrient & Environmental Conditions")

col_soil, col_env = st.columns(2, gap="large")

with col_soil:
    st.markdown("**Soil Properties**")
    nitrogen = st.slider(
        "Nitrogen (N) — soil ratio",
        min_value=0.0,
        max_value=140.0,
        value=50.0,
        step=1.0,
        help="Dataset observed range: 0.0 – 140.0",
    )
    phosphorus = st.slider(
        "Phosphorus (P) — soil ratio",
        min_value=5.0,
        max_value=145.0,
        value=53.0,
        step=1.0,
        help="Dataset observed range: 5.0 – 145.0",
    )
    potassium = st.slider(
        "Potassium (K) — soil ratio",
        min_value=5.0,
        max_value=205.0,
        value=48.0,
        step=1.0,
        help="Dataset observed range: 5.0 – 205.0",
    )
    soil_ph = st.slider(
        "Soil pH",
        min_value=3.5,
        max_value=10.0,
        value=6.5,
        step=0.05,
        help="Dataset observed range: 3.50 – 9.94",
    )

with col_env:
    st.markdown("**Environmental Conditions**")
    temperature = st.slider(
        "Temperature (°C)",
        min_value=8.0,
        max_value=44.0,
        value=25.5,
        step=0.1,
        help="Dataset observed range: 8.83 – 43.68 °C",
    )
    humidity = st.slider(
        "Relative Humidity (%)",
        min_value=14.0,
        max_value=100.0,
        value=71.5,
        step=0.1,
        help="Dataset observed range: 14.26 – 99.98 %",
    )
    rainfall = st.slider(
        "Rainfall (mm)",
        min_value=20.0,
        max_value=300.0,
        value=103.5,
        step=0.5,
        help="Dataset observed range: 20.21 – 298.56 mm",
    )

st.write("")
recommend_clicked = st.button("🌾 Recommend Crop", type="primary", use_container_width=True)

# ---------------------------------------------------------------------
# Prediction & Results Display
# ---------------------------------------------------------------------
if recommend_clicked:
    raw_inputs = {
        "N": float(nitrogen),
        "P": float(phosphorus),
        "K": float(potassium),
        "temperature": float(temperature),
        "humidity": float(humidity),
        "ph": float(soil_ph),
        "rainfall": float(rainfall),
    }

    # Build 1-row DataFrame using the exact feature order saved with the model
    input_df = pd.DataFrame([[raw_inputs[col] for col in feature_names]], columns=feature_names)

    # Primary prediction from selected best model
    recommended_crop = str(best_model.predict(input_df)[0])
    probabilities = best_model.predict_proba(input_df)[0]
    classes = best_model.classes_

    top3_indices = np.argsort(probabilities)[::-1][:3]
    top3_df = pd.DataFrame({
        "Crop": [str(classes[i]).capitalize() for i in top3_indices],
        "Probability (%)": [float(probabilities[i] * 100.0) for i in top3_indices],
    })

    st.divider()
    st.subheader("2. Recommendation Results")

    st.markdown(
        f"""
        <div class="recommendation-card">
            <div style="font-size:0.95rem; color:#2E7D32; font-weight:600;">
                RECOMMENDED CROP ({selected_model_name})
            </div>
            <div class="recommendation-crop">{recommended_crop}</div>
            <div style="font-size:0.95rem; color:#1B5E20;">
                Model Confidence: <strong>{probabilities[top3_indices[0]] * 100:.2f}%</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_chart, col_models = st.columns([1.15, 1.0], gap="large")

    with col_chart:
        st.markdown(f"**Top 3 Crop Probabilities ({selected_model_name})**")
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        plot_df = top3_df.iloc[::-1]
        colors = ["#A5D6A7", "#66BB6A", "#2E7D32"]
        bars = ax.barh(plot_df["Crop"], plot_df["Probability (%)"], color=colors, height=0.55)
        ax.set_xlabel("Predicted Probability (%)")
        ax.set_xlim(0, 108)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=10, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            top3_df.style.format({"Probability (%)": "{:.2f}%"}),
            use_container_width=True,
            hide_index=True,
        )

    with col_models:
        st.markdown("**Individual & Ensemble Model Predictions**")
        model_order = ["KNN", "Random Forest", "Extra Trees", "Soft Voting"]
        comparison_rows = []
        for m_name in model_order:
            if m_name in all_models:
                m_est = all_models[m_name]
                m_pred = str(m_est.predict(input_df)[0]).capitalize()
                m_conf = float(m_est.predict_proba(input_df)[0].max() * 100.0)
                role = "Selected Best" if m_name == selected_model_name else (
                    "Ensemble" if m_name == "Soft Voting" else "Base Model"
                )
                comparison_rows.append({
                    "Model": m_name,
                    "Role": role,
                    "Predicted Crop": m_pred,
                    "Confidence (%)": m_conf,
                })

        comp_df = pd.DataFrame(comparison_rows)
        st.dataframe(
            comp_df.style.format({"Confidence (%)": "{:.2f}%"}),
            use_container_width=True,
            hide_index=True,
        )

        unique_preds = comp_df["Predicted Crop"].nunique()
        if unique_preds == 1:
            st.success("All four models agree on the same crop recommendation.")
        else:
            st.info(
                f"Models predicted {unique_preds} different crops for this borderline profile. "
                f"Review the Top 3 probabilities and local field conditions before deciding."
            )

# ---------------------------------------------------------------------
# Responsible AI Advisory Disclaimer
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="disclaimer-box">
        <strong>Advisory Disclaimer:</strong> This application is an academic machine learning
        <strong>decision-support tool</strong> trained on the 2,200-sample Crop Recommendation dataset.
        It does not account for soil texture, drainage, irrigation infrastructure, local pest/disease pressure,
        crop rotation history, or market prices. Always verify recommendations with certified local soil
        testing and qualified agricultural experts before making cultivation decisions.
    </div>
    """,
    unsafe_allow_html=True,
)
