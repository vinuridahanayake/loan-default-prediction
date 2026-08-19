import streamlit as st
import pandas as pd
import joblib

# Load the trained model and expected column structure
model = joblib.load('xgb_model.pkl')
model_columns = joblib.load('model_columns.pkl')

st.title("Loan Default Risk Predictor")
st.write("Enter loan details to predict default risk.")

# --- User inputs for key features ---
loan_amnt = st.number_input("Loan Amount ($)", min_value=1000, max_value=40000, value=10000)
term = st.selectbox("Term (months)", [36, 60])
int_rate = st.number_input("Interest Rate (%)", min_value=5.0, max_value=30.0, value=12.0)
installment = st.number_input("Monthly Installment ($)", min_value=10.0, max_value=2000.0, value=300.0)
emp_length = st.number_input("Employment Length (years, -1 = unknown)", min_value=-1, max_value=10, value=5)
annual_inc = st.number_input("Annual Income ($)", min_value=0.0, max_value=1000000.0, value=50000.0)
dti = st.number_input("DTI", min_value=0.0, max_value=50.0, value=15.0)
fico_range_low = st.number_input("FICO Score", min_value=300, max_value=850, value=680)
fico_range_high = fico_range_low + 4  # Lending Club FICO ranges are typically 4 points apart

# --- Build a single-row DataFrame matching training structure ---
input_dict = {col: 0 for col in model_columns}  # start with all columns at 0

input_dict['loan_amnt'] = loan_amnt
input_dict['term'] = term
input_dict['int_rate'] = int_rate
input_dict['installment'] = installment
input_dict['emp_length'] = emp_length
input_dict['annual_inc'] = annual_inc
input_dict['dti'] = dti
input_dict['fico_range_low'] = fico_range_low
input_dict['fico_range_high'] = fico_range_high

input_df = pd.DataFrame([input_dict])[model_columns]  # ensure correct column order

# --- Predict ---
if st.button("Predict Risk"):
    prob_default = model.predict_proba(input_df)[0][1]
    prediction = model.predict(input_df)[0]

    st.write(f"### Default Probability: {prob_default:.1%}")
    if prediction == 1:
        st.error("⚠️ High Risk of Default")
    else:
        st.success("✅ Low Risk of Default")