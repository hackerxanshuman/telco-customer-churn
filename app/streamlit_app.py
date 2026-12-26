import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Telco Customer Churn Predictor",
    page_icon="📊",
    layout="centered"
)

st.title("📊 Telco Customer Churn Predictor")

st.write(
    "Predict whether a telecom customer is likely to leave "
    "the service using a trained Machine Learning model."
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS_DIR / "churn_model.pkl")
    feature_cols = joblib.load(MODELS_DIR / "feature_columns.pkl")
    return model, feature_cols

model, feature_cols = load_artifacts()

# Selected threshold from experimentation
THRESHOLD = 0.40

# --------------------------------------------------
# CUSTOMER INPUTS
# --------------------------------------------------

st.subheader("Customer Information")

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider("Tenure (months)", 0, 72, 12)

    monthly = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=200.0,
        value=70.0
    )

    total = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        max_value=10000.0,
        value=840.0
    )

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

with col2:
    internet = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    paperless = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

    senior = st.selectbox(
        "Senior Citizen",
        ["No", "Yes"]
    )

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button("🔮 Predict Churn", use_container_width=True):

    # Initialize all encoded features to zero
    row = {col: 0 for col in feature_cols}

    # Numerical features
    row["tenure"] = tenure
    row["MonthlyCharges"] = monthly
    row["TotalCharges"] = total

    # Contract encoding
    if contract == "One year":
        row["Contract_One year"] = 1

    elif contract == "Two year":
        row["Contract_Two year"] = 1

    # Internet service encoding
    if internet == "Fiber optic":
        row["InternetService_Fiber optic"] = 1

    elif internet == "No":
        row["InternetService_No"] = 1

    # Payment method encoding
    if payment == "Credit card (automatic)":
        row["PaymentMethod_Credit card (automatic)"] = 1

    elif payment == "Electronic check":
        row["PaymentMethod_Electronic check"] = 1

    elif payment == "Mailed check":
        row["PaymentMethod_Mailed check"] = 1

    # Paperless billing encoding
    if paperless == "Yes":
        row["PaperlessBilling_Yes"] = 1

    # Senior citizen encoding
    if senior == "Yes":
        row["SeniorCitizen"] = 1

    # Create DataFrame in exact training column order
    input_df = pd.DataFrame([row])
    input_df = input_df.reindex(columns=feature_cols, fill_value=0)

    # Predict probability
    probability = model.predict_proba(input_df)[0][1]

    st.markdown("---")
    st.subheader("Prediction Result")

    st.metric(
        "Churn Probability",
        f"{probability:.1%}"
    )

    st.progress(float(probability))

    if probability >= THRESHOLD:

        st.error(
            "⚠️ High Churn Risk"
        )

        st.write(
            "This customer may be at risk of leaving. "
            "Consider offering retention support."
        )

    else:

        st.success(
            "✅ Low Churn Risk"
        )

        st.write(
            "This customer is less likely to churn "
            "according to the model."
        )

    st.caption(
        f"Prediction threshold: {THRESHOLD:.2f}"
    )
