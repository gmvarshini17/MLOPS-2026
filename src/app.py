import streamlit as st
import pandas as pd
import joblib # Used to load a saved model
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Set page title
st.set_page_config(page_title="Loan Risk Prediction")

st.title("🏦 Loan Risk Assessment System")
st.write("Enter customer details below to predict the risk category.")

# --- STEP 1: LOAD DATA & TRAIN MODEL (Simulated for this script) ---
@st.cache_data
def load_and_train():
    # Loading the data from the Data folder
    df = pd.read_csv('Data/loan_risk_data.csv')
    
    # Preprocessing
    le_emp = LabelEncoder()
    le_res = LabelEncoder()
    le_def = LabelEncoder()
    
    df['EmploymentType'] = le_emp.fit_transform(df['EmploymentType'])
    df['ResidenceType'] = le_res.fit_transform(df['ResidenceType'])
    df['PreviousDefault'] = le_def.fit_transform(df['PreviousDefault'])
    
    X = df.drop('RiskCategory', axis=1)
    y = df['RiskCategory']
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    return model, le_emp, le_res, le_def

model, le_emp, le_res, le_def = load_and_train()

# --- STEP 2: USER INPUT UI ---
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    income = st.number_input("Annual Income ($)", min_value=0, value=50000)
    emp_type = st.selectbox("Employment Type", ["Salaried", "Self-employed", "Unemployed"])
    res_type = st.selectbox("Residence Type", ["Rented", "Owned", "Parental Home"])

with col2:
    credit_score = st.slider("Credit Score", 300, 850, 650)
    loan_amount = st.number_input("Loan Amount Requested ($)", min_value=0, value=20000)
    loan_term = st.selectbox("Loan Term (Months)", [12, 24, 36, 48, 60])
    prev_default = st.selectbox("Previous Default?", ["No", "Yes"])

# --- STEP 3: PREDICTION ---
if st.button("Predict Risk Category"):
    # Encode inputs
    input_data = pd.DataFrame([[
        age, income, 
        le_emp.transform([emp_type])[0], 
        le_res.transform([res_type])[0], 
        credit_score, loan_amount, loan_term, 
        le_def.transform([prev_default])[0]
    ]], columns=['Age', 'Income', 'EmploymentType', 'ResidenceType', 'CreditScore', 'LoanAmount', 'LoanTerm', 'PreviousDefault'])
    
    prediction = model.predict(input_data)[0]
    
    # Display result with color coding
    if prediction == "High Risk":
        st.error(f"Prediction: {prediction}")
    elif prediction == "Medium Risk":
        st.warning(f"Prediction: {prediction}")
    else:
        st.success(f"Prediction: {prediction}")