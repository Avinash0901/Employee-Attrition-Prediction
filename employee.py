import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Set Streamlit page config
st.set_page_config(page_title="Employee Attrition Prediction", layout="wide")

st.title("Employee Attrition Prediction App")
st.write("Predict whether an employee is at risk of attrition based on key factors.")

# Load scaler and feature names (assuming these are same for all models)
scaler = joblib.load('scaler.pkl')
feature_names = joblib.load('feature_names.pkl')

# Dropdown to select model
model_options = {
    "Logistic Regression": "logistic_regression_model.pkl",
}

st.sidebar.header("Select Model and Enter Employee Details")
selected_model_name = st.sidebar.selectbox("Choose a Model", list(model_options.keys()))
selected_model_file = model_options[selected_model_name]

# Load selected model
model = joblib.load(selected_model_file)

# user inputs
age = st.sidebar.number_input("Age", min_value=18, max_value=60, value=30)
monthly_income = st.sidebar.number_input("Monthly Income", min_value=1000, max_value=200000, value=5000)
job_satisfaction = st.sidebar.selectbox("Job Satisfaction (1=Low, 4=Very High)", [1, 2, 3, 4])
overtime = st.sidebar.selectbox("OverTime (0=No, 1=Yes)", [0, 1])
years_at_company = st.sidebar.number_input("Years at Company", min_value=0, max_value=40, value=3)

# Create input dict with default values
input_dict = {feature: 0 for feature in feature_names}
input_dict['Age'] = age
input_dict['MonthlyIncome'] = monthly_income
input_dict['JobSatisfaction'] = job_satisfaction
input_dict['OverTime'] = overtime
input_dict['YearsAtCompany'] = years_at_company

# Convert to DataFrame and scale
input_df = pd.DataFrame([input_dict])
input_scaled = scaler.transform(input_df)

# Predict on button click
if st.button("🔍 Predict Attrition"):
    prediction = model.predict(input_scaled)[0]
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_scaled)[0][1]
    else:
        probability = 0.0

    st.subheader(f"🧠 Prediction using: {selected_model_name}")
    if prediction == 1:
        st.error(f"⚠️ High Attrition Risk! Probability: {probability:.2%}")
    else:
        st.success(f"✅ Low Attrition Risk. Probability: {probability:.2%}")
