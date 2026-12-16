import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.data_utils import load_or_create_dataset
from src.model import load_or_train_model, predict_risk
from src.database import init_db, save_prediction, get_predictions

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "healthcare_data.csv"
MODEL_PATH = ROOT / "models" / "diabetes_risk_model.joblib"
METRICS_PATH = ROOT / "reports" / "model_metrics.json"

st.set_page_config(
    page_title="Healthcare Predictive Analytics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main {background-color: #f7f9fc;}
    [data-testid="stMetric"] {
        background: white; padding: 16px; border-radius: 12px;
        border: 1px solid #e6eaf0;
    }
    .block-container {padding-top: 1.5rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def get_data():
    return load_or_create_dataset(DATA_PATH)

@st.cache_resource
def get_model():
    return load_or_train_model(DATA_PATH, MODEL_PATH, METRICS_PATH)

df = get_data()
model, metrics = get_model()
init_db(ROOT / "data" / "healthcare_records.db")

st.sidebar.title("🏥 Health Analytics")
st.sidebar.caption("Predictive Analytics Platform")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Explore Data", "Risk Prediction", "Model Performance", "Saved Records", "About"],
)
st.sidebar.divider()
st.sidebar.caption("Demo project • Synthetic data only")

if page == "Dashboard":
    st.title("Healthcare Predictive Analytics Dashboard")
    st.write("Explore synthetic patient data and diabetes-risk patterns.")
    total = len(df)
    high_risk = int(df["diabetes"].sum())
    avg_glucose = df["glucose"].mean()
    avg_bmi = df["bmi"].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Demo patient records", f"{total:,}")
    c2.metric("Positive risk labels", f"{high_risk:,}", f"{high_risk/total:.1%} of records")
    c3.metric("Average glucose", f"{avg_glucose:.1f} mg/dL")
    c4.metric("Average BMI", f"{avg_bmi:.1f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Diabetes label distribution")
        counts = df["diabetes"].map({0: "Lower-risk label", 1: "Higher-risk label"}).value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        counts.plot(kind="bar", ax=ax)
        ax.set_ylabel("Number of records")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.subheader("Glucose distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data=df, x="glucose", hue="diabetes", bins=25, kde=True, ax=ax)
        ax.set_xlabel("Glucose (mg/dL)")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Recent sample records")
    st.dataframe(df.head(10), use_container_width=True)

elif page == "Explore Data":
    st.title("Explore Healthcare Data")
    st.write("Filter and inspect the generated synthetic dataset.")
    min_age, max_age = int(df.age.min()), int(df.age.max())
    age_range = st.slider("Age range", min_age, max_age, (min_age, max_age))
    subset = df[df.age.between(*age_range)]
    label = st.selectbox("Filter by label", ["All", "Lower-risk label", "Higher-risk label"])
    if label == "Lower-risk label":
        subset = subset[subset.diabetes == 0]
    elif label == "Higher-risk label":
        subset = subset[subset.diabetes == 1]
    st.metric("Matching records", len(subset))
    st.dataframe(subset, use_container_width=True)
    st.download_button(
        "Download filtered data (CSV)",
        subset.to_csv(index=False).encode("utf-8"),
        file_name="healthcare_filtered_data.csv",
        mime="text/csv",
    )

    st.subheader("Correlation heatmap")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="Blues", fmt=".2f", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

elif page == "Risk Prediction":
    st.title("Diabetes Risk Prediction")
    st.warning("For educational demonstration only. This tool is not a medical device and cannot diagnose or rule out disease.")
    st.write("Enter sample health indicators to see the model's estimated class probability.")
    with st.form("prediction_form"):
        a, b, c = st.columns(3)
        with a:
            pregnancies = st.number_input("Pregnancies", 0, 20, 1)
            glucose = st.number_input("Glucose (mg/dL)", 40, 250, 120)
            blood_pressure = st.number_input("Diastolic blood pressure (mmHg)", 30, 150, 72)
        with b:
            skin_thickness = st.number_input("Skin thickness (mm)", 0, 100, 20)
            insulin = st.number_input("Insulin (mu U/mL)", 0, 900, 80)
            bmi = st.number_input("BMI", 10.0, 80.0, 28.0, step=0.1)
        with c:
            diabetes_pedigree = st.number_input("Diabetes pedigree function", 0.05, 3.0, 0.5, step=0.05)
            age = st.number_input("Age (years)", 18, 100, 35)
        submitted = st.form_submit_button("Estimate risk", type="primary")

    if submitted:
        values = {
            "pregnancies": pregnancies, "glucose": glucose,
            "blood_pressure": blood_pressure, "skin_thickness": skin_thickness,
            "insulin": insulin, "bmi": bmi,
            "diabetes_pedigree": diabetes_pedigree, "age": age,
        }
        probability = predict_risk(model, values)
        predicted_class = int(probability >= 0.5)
        st.subheader("Model output")
        st.metric("Estimated positive-class probability", f"{probability:.1%}")
        if predicted_class:
            st.error("The model classified this sample in its higher-risk category.")
        else:
            st.success("The model classified this sample in its lower-risk category.")
        st.caption("This is a model classification, not an individual medical risk assessment.")
        save_prediction(ROOT / "data" / "healthcare_records.db", values, probability, predicted_class)
        st.info("Demo prediction saved locally in SQLite.")

elif page == "Model Performance":
    st.title("Model Performance")
    st.write("Metrics are calculated on a held-out test split of synthetic data.")
    cols = st.columns(4)
    for col, key, title in zip(
        cols, ["accuracy", "precision", "recall", "f1_score"],
        ["Accuracy", "Precision", "Recall", "F1-score"]
    ):
        col.metric(title, f"{metrics.get(key, 0):.3f}")
    st.subheader("Confusion matrix")
    cm = metrics.get("confusion_matrix", [[0, 0], [0, 0]])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Predicted 0", "Predicted 1"],
                yticklabels=["Actual 0", "Actual 1"], ax=ax)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Actual")
    st.pyplot(fig)
    plt.close(fig)
    st.subheader("Feature importance (absolute logistic-regression coefficients)")
    importance = pd.DataFrame({
        "Feature": metrics.get("features", []),
        "Importance": metrics.get("feature_importance", []),
    }).sort_values("Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(importance["Feature"], importance["Importance"])
    ax.set_xlabel("Absolute coefficient")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Performance on synthetic data does not establish clinical validity.")

elif page == "Saved Records":
    st.title("Saved Demo Predictions")
    records = get_predictions(ROOT / "data" / "healthcare_records.db")
    if records.empty:
        st.info("No predictions have been saved yet. Use the Risk Prediction page first.")
    else:
        st.dataframe(records, use_container_width=True)
        st.download_button(
            "Download saved predictions",
            records.to_csv(index=False).encode("utf-8"),
            "saved_demo_predictions.csv",
            "text/csv",
        )

elif page == "About":
    st.title("About this project")
    st.markdown("""
    **Healthcare Predictive Analytics Platform** is an educational portfolio project.

    - Generates a reproducible synthetic healthcare dataset.
    - Trains a Scikit-learn logistic regression classifier.
    - Presents dataset analytics in a Streamlit dashboard.
    - Saves demo predictions in a local SQLite database.
    - Reports standard classification metrics.

    **Important:** This project is not intended for diagnosis, treatment, triage,
    or clinical decision-making. Do not enter real patient-identifiable information.
    """)
    st.code("Python • Pandas • NumPy • Scikit-learn • Streamlit • SQLite", language="text")
