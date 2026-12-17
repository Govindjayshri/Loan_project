
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("Logistic_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Loan Prediction App",
    page_icon="🏦",
    layout="centered"
)

# Title
st.title("🏦 Loan Approval Prediction")
st.write("Enter applicant details to check loan approval status.")

st.divider()

# Applicant Information
st.subheader("Applicant Information")

col1, col2 = st.columns(2)

with col1:

    Gender = st.selectbox("Gender", ["Male", "Female"])

    Married = st.selectbox("Married", ["Yes", "No"])

    Dependents = st.selectbox(
        "Dependents", ["0", "1", "2", "3+"]
    )

    Education = st.selectbox(
        "Education", ["Graduate", "Not Graduate"]
    )

    Self_Employed = st.selectbox(
        "Self Employed", ["Yes", "No"]
    )

    ApplicantIncome = st.number_input(
        "Applicant Income", min_value=0, value=5000
    )

with col2:

    CoapplicantIncome = st.number_input(
        "Coapplicant Income", min_value=0.0, value=0.0
    )

    LoanAmount = st.number_input(
        "Loan Amount (in thousands)", min_value=0.0, value=150.0
    )

    Loan_Amount_Term = st.selectbox(
        "Loan Amount Term", [360, 180, 120, 240, 60, 300]
    )

    Credit_History = st.selectbox(
        "Credit History", [1.0, 0.0]
    )

    Property_Area = st.selectbox(
        "Property Area", ["Urban", "Semiurban", "Rural"]
    )

st.divider()

# Prediction
if st.button("Predict Loan Status", use_container_width=True):

    # Categorical Encoding
    gender = 1 if Gender == "Male" else 0

    married = 1 if Married == "Yes" else 0

    dependents = {
        "0": 0,
        "1": 1,
        "2": 2,
        "3+": 3
    }[Dependents]

    education = 0 if Education == "Graduate" else 1

    self_employed = 1 if Self_Employed == "Yes" else 0

    property_area = {
        "Rural": 0,
        "Semiurban": 1,
        "Urban": 2
    }[Property_Area]

    # Create numerical DataFrame
    input_data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": ApplicantIncome,
        "CoapplicantIncome": CoapplicantIncome,
        "LoanAmount": LoanAmount,
        "Loan_Amount_Term": Loan_Amount_Term,
        "Credit_History": Credit_History,
        "Property_Area": property_area
    }])

    try:

        # Model Prediction
        prediction = model.predict(input_data)

        st.subheader("Prediction Result")

        if prediction[0] == "Y":
            st.success("Congratulations! Loan Approved ✅")
        else:
            st.error("Sorry! Loan Not Approved ❌")

        # Prediction Probability
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_data)

            st.write("Prediction Probability:")

            for i, cls in enumerate(model.classes_):

                st.write(
                    f"Class {cls}: "
                    f"{probabilities[0][i] * 100:.2f}%"
                )

    except Exception as e:

        st.error(f"Prediction Error: {e}")

        st.info("Please check your model preprocessing and feature order.")
