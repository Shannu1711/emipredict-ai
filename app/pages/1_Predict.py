"""EMIPredict AI - Prediction page."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import streamlit as st

from utils import predict

st.set_page_config(page_title="Predict | EMIPredict AI", page_icon="🎯", layout="wide")
st.title("🎯 Predict EMI Eligibility")
st.caption("Fill in the applicant's profile, then run both models at once.")

with st.form("predict_form"):
    st.subheader("Personal Demographics")
    c1, c2, c3, c4 = st.columns(4)
    age = c1.number_input("Age", 18, 75, 35)
    gender = c2.selectbox("Gender", ["Male", "Female"])
    marital_status = c3.selectbox("Marital status", ["Single", "Married"])
    education = c4.selectbox("Education", ["High School", "Graduate", "Post Graduate", "Professional"])

    st.subheader("Employment & Income")
    c1, c2, c3, c4 = st.columns(4)
    monthly_salary = c1.number_input("Monthly salary (₹)", 5000, 1000000, 50000, step=1000)
    employment_type = c2.selectbox("Employment type", ["Government", "Private", "Self-employed"])
    years_of_employment = c3.number_input("Years employed", 0, 45, 5)
    company_type = c4.selectbox("Company type", ["Large Indian", "MNC", "Mid-size", "Small", "Startup"])

    st.subheader("Housing & Family")
    c1, c2, c3, c4 = st.columns(4)
    house_type = c1.selectbox("Housing", ["Own", "Family", "Rented"])
    monthly_rent = c2.number_input("Monthly rent (₹)", 0, 150000, 0, step=500,
                                    help="0 if Own/Family housing")
    family_size = c3.number_input("Family size", 1, 12, 3)
    dependents = c4.number_input("Dependents", 0, 10, 1)

    st.subheader("Monthly Financial Obligations")
    c1, c2, c3, c4, c5 = st.columns(5)
    school_fees = c1.number_input("School fees (₹)", 0, 100000, 0, step=500)
    college_fees = c2.number_input("College fees (₹)", 0, 200000, 0, step=500)
    travel_expenses = c3.number_input("Travel (₹)", 0, 50000, 3000, step=500)
    groceries_utilities = c4.number_input("Groceries/utilities (₹)", 0, 50000, 8000, step=500)
    other_monthly_expenses = c5.number_input("Other expenses (₹)", 0, 50000, 2000, step=500)

    st.subheader("Financial Status & Credit History")
    c1, c2, c3, c4, c5 = st.columns(5)
    existing_loans = c1.selectbox("Existing loans?", ["No", "Yes"])
    current_emi_amount = c2.number_input("Current EMI (₹)", 0, 200000, 0, step=500)
    credit_score = c3.slider("Credit score", 300, 850, 700)
    bank_balance = c4.number_input("Bank balance (₹)", 0, 5000000, 100000, step=1000)
    emergency_fund = c5.number_input("Emergency fund (₹)", 0, 2000000, 50000, step=1000)

    st.subheader("Loan Application Details")
    c1, c2, c3 = st.columns(3)
    emi_scenario = c1.selectbox("Loan type", [
        "E-commerce Shopping EMI", "Home Appliances EMI", "Vehicle EMI",
        "Personal Loan EMI", "Education EMI",
    ])
    requested_amount = c2.number_input("Requested amount (₹)", 1000, 5000000, 100000, step=1000)
    requested_tenure = c3.number_input("Requested tenure (months)", 3, 84, 12)

    submitted = st.form_submit_button("Predict", type="primary", width='stretch')

if submitted:
    raw_input = dict(
        age=age, gender=gender, marital_status=marital_status, education=education,
        monthly_salary=monthly_salary, employment_type=employment_type,
        years_of_employment=years_of_employment, company_type=company_type,
        house_type=house_type, monthly_rent=monthly_rent, family_size=family_size, dependents=dependents,
        school_fees=school_fees, college_fees=college_fees, travel_expenses=travel_expenses,
        groceries_utilities=groceries_utilities, other_monthly_expenses=other_monthly_expenses,
        existing_loans=existing_loans, current_emi_amount=current_emi_amount, credit_score=credit_score,
        bank_balance=bank_balance, emergency_fund=emergency_fund,
        emi_scenario=emi_scenario, requested_amount=requested_amount, requested_tenure=requested_tenure,
    )

    with st.spinner("Running both models..."):
        eligibility, probabilities, max_emi = predict(raw_input)

    st.divider()
    st.subheader("Result")

    left, right = st.columns([1, 1])
    with left:
        if eligibility == "Eligible":
            st.success(f"### ✅ {eligibility}")
        elif eligibility == "High_Risk":
            st.warning(f"### ⚠️ {eligibility.replace('_', ' ')}")
        else:
            st.error(f"### ❌ {eligibility.replace('_', ' ')}")

        st.write("**Class probabilities**")
        for cls, prob in sorted(probabilities.items(), key=lambda kv: -kv[1]):
            st.progress(float(prob), text=f"{cls.replace('_', ' ')} — {prob:.1%}")

    with right:
        st.metric("Maximum safe monthly EMI", f"₹{max_emi:,.0f}")
        requested_emi = requested_amount / requested_tenure
        st.metric("This application's requested EMI", f"₹{requested_emi:,.0f}",
                   delta=f"₹{requested_emi - max_emi:,.0f} vs. safe max", delta_color="inverse")
        if requested_emi > max_emi:
            st.caption("⚠️ The requested EMI exceeds what the model considers affordable for this profile.")
        else:
            st.caption("✅ The requested EMI is within the model's affordability estimate.")

    st.session_state.setdefault("applications", [])
    st.session_state["applications"].append({
        **raw_input,
        "predicted_eligibility": eligibility,
        "predicted_max_emi": round(max_emi, 2),
    })
    st.caption("Saved to Admin → Application Log.")
