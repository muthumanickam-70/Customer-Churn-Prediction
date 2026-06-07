import streamlit as st
import pickle
import pandas as pd
import numpy as np

# Model & feature names load
with open(r'C:\Users\ADMIN\churn_prediction\churn_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open(r'C:\Users\ADMIN\churn_prediction\feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

st.title("🔄 Customer Churn Prediction")
st.sidebar.header("Customer Details")

# Input sliders
tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
monthly = st.sidebar.slider("Monthly Charges ($)", 0, 120, 50)
total = st.sidebar.slider("Total Charges ($)", 0, 9000, 1000)
senior = st.sidebar.selectbox("Senior Citizen?", ["No", "Yes"])
partner = st.sidebar.selectbox("Has Partner?", ["No", "Yes"])
contract = st.sidebar.selectbox("Contract Type", 
    ["Month-to-month", "One year", "Two year"])
internet = st.sidebar.selectbox("Internet Service", 
    ["DSL", "Fiber optic", "No"])
payment = st.sidebar.selectbox("Payment Method", 
    ["Electronic check", "Mailed check", 
     "Bank transfer (automatic)", "Credit card (automatic)"])

if st.sidebar.button("Predict"):
    # Empty dataframe with all features
    input_df = pd.DataFrame(np.zeros((1, len(feature_names))), 
                            columns=feature_names)

    # Fill values
    input_df['tenure'] = tenure
    input_df['MonthlyCharges'] = monthly
    input_df['TotalCharges'] = total
    input_df['SeniorCitizen'] = 1 if senior == "Yes" else 0

    # Contract
    if contract == "One year" and 'Contract_One year' in input_df.columns:
        input_df['Contract_One year'] = 1
    elif contract == "Two year" and 'Contract_Two year' in input_df.columns:
        input_df['Contract_Two year'] = 1

    # Internet
    if internet == "Fiber optic" and 'InternetService_Fiber optic' in input_df.columns:
        input_df['InternetService_Fiber optic'] = 1
    elif internet == "No" and 'InternetService_No' in input_df.columns:
        input_df['InternetService_No'] = 1

    # Payment
    if payment == "Mailed check" and 'PaymentMethod_Mailed check' in input_df.columns:
        input_df['PaymentMethod_Mailed check'] = 1
    elif payment == "Bank transfer (automatic)" and 'PaymentMethod_Bank transfer (automatic)' in input_df.columns:
        input_df['PaymentMethod_Bank transfer (automatic)'] = 1
    elif payment == "Credit card (automatic)" and 'PaymentMethod_Credit card (automatic)' in input_df.columns:
        input_df['PaymentMethod_Credit card (automatic)'] = 1

    prob = model.predict_proba(input_df)[0][1]

    st.subheader("Prediction Result:")
    if prob >= 0.7:
        st.error(f"🔴 High Risk! Churn Probability: {prob:.0%}")
        st.write("Action: Immediate personal outreach needed!")
    elif prob >= 0.4:
        st.warning(f"🟡 Medium Risk! Churn Probability: {prob:.0%}")
        st.write("Action: Enroll in loyalty program.")
    else:
        st.success(f"🟢 Low Risk! Churn Probability: {prob:.0%}")
        st.write("Action: Monitor and upsell.")

    st.metric("Model Accuracy", "79%")
    st.metric("AUC-ROC Score", "0.84")