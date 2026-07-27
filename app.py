# ==========================================================
# Telecom Customer Churn Prediction App
# Part 1 - UI + Input Form
# ==========================================================

import streamlit as st
import pandas as pd
import joblib

# ==========================================================
# Load Model
# ==========================================================

model = joblib.load("telecom_churn_xgboost_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# ============================================
# Page Configuration
# ============================================

st.set_page_config(
    page_title="Telecom Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ============================================
# Title
# ============================================

st.title("📊 Telecom Customer Churn Prediction")

st.markdown("""
Predict whether a telecom customer is likely to churn using the trained
**XGBoost Machine Learning Model**.
""")

st.divider()



# ============================================
# 👤 Customer Information
# ============================================


st.header("👤 Customer Information")

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior = st.selectbox(
        "Senior Citizen",
        ["No", "Yes"]
    )

    partner = st.selectbox(
        "Partner",
        ["No", "Yes"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["No", "Yes"]
    )

with col2:

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        [
            "No",
            "Yes",
            "No phone service"
        ]
    )

# ============================================
# 🌐 Internet Services
# ============================================

st.header("🌐 Internet Services")

col3, col4 = st.columns(2)

with col3:

    internet = st.selectbox(
        "Internet Service",
        [
            "DSL",
            "Fiber optic",
            "No"
        ]
    )

    online_security = st.selectbox(
        "Online Security",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )

    online_backup = st.selectbox(
        "Online Backup",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )

with col4:

    device_protection = st.selectbox(
        "Device Protection",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )

    tech_support = st.selectbox(
        "Tech Support",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        [
            "Yes",
            "No",
            "No internet service"
        ]
    )

# ============================================
# 💳 Account Information
# ============================================

st.header("💳 Account Information")

col5, col6 = st.columns(2)

with col5:

    tenure = st.slider(
        "Tenure Months",
        0,
        72,
        12
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

    total_charges = tenure * monthly_charges

st.metric(
    "Estimated Total Charges",
    f"${total_charges:,.2f}"
)

with col6:

    contract = st.selectbox(
        "Contract",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

    paperless = st.selectbox(
        "Paperless Billing",
        [
            "Yes",
            "No"
        ]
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

st.divider()

predict = st.button("🔮 Predict Churn",use_container_width=True)

# ==========================================================
# Preprocessing Function
# ==========================================================

def preprocess_input():

    # Create dataframe with all feature columns
    input_df = pd.DataFrame(
        [[0] * len(feature_columns)],
        columns=feature_columns
    )

    # ======================================================
    # Numerical Features
    # ======================================================

    input_df["Tenure Months"] = tenure
    input_df["Monthly Charges"] = monthly_charges
    input_df["Total Charges"] = total_charges

    # ======================================================
    # Customer Information
    # ======================================================

    if gender == "Male":
        input_df["Gender_Male"] = 1

    if senior == "Yes":
        input_df["Senior Citizen_Yes"] = 1

    if partner == "Yes":
        input_df["Partner_Yes"] = 1

    if dependents == "Yes":
        input_df["Dependents_Yes"] = 1

    # ======================================================
    # Phone Service
    # ======================================================

    if phone_service == "Yes":
        input_df["Phone Service_Yes"] = 1

    if multiple_lines == "Yes":
        input_df["Multiple Lines_Yes"] = 1

    elif multiple_lines == "No phone service":
        input_df["Multiple Lines_No phone service"] = 1

    # ======================================================
    # Internet Service
    # ======================================================

    if internet == "Fiber optic":
        input_df["Internet Service_Fiber optic"] = 1

    elif internet == "No":
        input_df["Internet Service_No"] = 1

    # ======================================================
    # Online Security
    # ======================================================

    if online_security == "Yes":
        input_df["Online Security_Yes"] = 1

    elif online_security == "No internet service":
        input_df["Online Security_No internet service"] = 1

    # ======================================================
    # Online Backup
    # ======================================================

    if online_backup == "Yes":
        input_df["Online Backup_Yes"] = 1

    elif online_backup == "No internet service":
        input_df["Online Backup_No internet service"] = 1

    # ======================================================
    # Device Protection
    # ======================================================

    if device_protection == "Yes":
        input_df["Device Protection_Yes"] = 1

    elif device_protection == "No internet service":
        input_df["Device Protection_No internet service"] = 1

    # ======================================================
    # Tech Support
    # ======================================================

    if tech_support == "Yes":
        input_df["Tech Support_Yes"] = 1

    elif tech_support == "No internet service":
        input_df["Tech Support_No internet service"] = 1

    # ======================================================
    # Streaming TV
    # ======================================================

    if streaming_tv == "Yes":
        input_df["Streaming TV_Yes"] = 1

    elif streaming_tv == "No internet service":
        input_df["Streaming TV_No internet service"] = 1

    # ======================================================
    # Streaming Movies
    # ======================================================

    if streaming_movies == "Yes":
        input_df["Streaming Movies_Yes"] = 1

    elif streaming_movies == "No internet service":
        input_df["Streaming Movies_No internet service"] = 1

    # ======================================================
    # Contract
    # ======================================================

    if contract == "One year":
        input_df["Contract_One year"] = 1

    elif contract == "Two year":
        input_df["Contract_Two year"] = 1

    # ======================================================
    # Paperless Billing
    # ======================================================

    if paperless == "Yes":
        input_df["Paperless Billing_Yes"] = 1

    # ======================================================
    # Payment Method
    # ======================================================

    if payment == "Credit card (automatic)":
        input_df["Payment Method_Credit card (automatic)"] = 1

    elif payment == "Electronic check":
        input_df["Payment Method_Electronic check"] = 1

    elif payment == "Mailed check":
        input_df["Payment Method_Mailed check"] = 1

    return input_df

# ==========================================================
# Prediction
# ==========================================================

if predict:

    # Prepare data
    input_df = preprocess_input()

    # Prediction
    prediction = model.predict(input_df)[0]

    # Probability
    probability = model.predict_proba(input_df)[0][1]

    st.divider()

    st.header("Prediction Result")

    # ----------------------------------------
    # Prediction
    # ----------------------------------------

    if prediction == 1:

        st.error("⚠ Customer is likely to Churn")

    else:

        st.success("✅ Customer is likely to Stay")

    # ----------------------------------------
    # Probability
    # ----------------------------------------

    st.metric(
        "Churn Probability",
        f"{probability*100:.2f}%"
    )
    

st.divider()

# ==========================================
# Risk Level
# ==========================================

if probability < 0.30:

    st.success("🟢 Low Churn Risk")

elif probability < 0.70:

    st.warning("🟡 Medium Churn Risk")

else:

    st.error("🔴 High Churn Risk")

# ==========================================
# Business Recommendation
# ==========================================

st.subheader("📋 Business Recommendation")

if probability >= 0.70:

    st.markdown("""
✅ Contact customer within 48 hours

✅ Offer a long-term contract discount

✅ Provide Online Security or Tech Support bundle

✅ Assign customer to the retention team
""")

elif probability >= 0.30:

    st.markdown("""
✅ Monitor customer activity

✅ Send personalized promotional offers

✅ Encourage value-added services

✅ Improve customer engagement
""")

else:

    st.markdown("""
✅ Customer is currently at low churn risk

✅ Continue providing quality service

✅ Maintain regular customer engagement
""")

