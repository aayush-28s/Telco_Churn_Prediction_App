import streamlit as st
import pandas as pd
import joblib

st.title("Telco Customer Churn Prediction")

# Load trained model and training columns

model = joblib.load("xgb_churn_model.pkl")
model_features = joblib.load("columns.pkl")  # list of columns used during training

st.subheader("Enter Customer Details")

# Input fields with realistic ranges

tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
monthly_charges = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=50.0)

# Automatically calculate TotalCharges

total_charges = tenure * monthly_charges
st.text(f"Total Charges ($): {total_charges:.2f}")

contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check",
"Bank transfer (automatic)", "Credit card (automatic)"])

# Create dataframe from user input

input_dict = {
"tenure": tenure,
"MonthlyCharges": monthly_charges,
"TotalCharges": total_charges,
"Contract": contract,
"InternetService": internet_service,
"PaymentMethod": payment_method
}

user_df = pd.DataFrame([input_dict])

# --- One-hot encode categorical columns ---

user_df = pd.get_dummies(user_df)

# --- Align user input with training columns ---

for col in model_features:
    if col not in user_df.columns:
        user_df[col] = 0  # Fill missing numeric or dummy columns with 0

# Keep only columns in correct order

user_df = user_df[model_features]

# Ensure all columns are numeric

user_df = user_df.astype(float)

# --- Validate inputs dynamically ---
invalid_input = False

if tenure < 0 or tenure > 72:
    st.warning("Tenure should be between 0 and 72 months.")
    invalid_input = True

if monthly_charges < 18 or monthly_charges > 120:
    st.warning("Monthly Charges should be between $18 and $120.")
    invalid_input = True

if total_charges != tenure * monthly_charges:
    st.warning("Total Charges does not match Tenure × Monthly Charges.")
    invalid_input = True

# Only predict if inputs are valid
if st.button("Predict") and not invalid_input:
    prediction = model.predict(user_df)[0]
    if prediction == 1:
        st.error("Customer is likely to churn ⚠️")
    else:
        st.success("Customer is not likely to churn 😊")

