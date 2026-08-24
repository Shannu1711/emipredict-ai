"""EMIPredict AI - Admin page (CRUD over logged applications)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import streamlit as st

from utils import predict

st.set_page_config(page_title="Admin | EMIPredict AI", page_icon="⚙️", layout="wide")
st.title("⚙️ Admin — Application Log")
st.caption(
    "Applications submitted on the Predict page land here automatically. "
    "Add, edit, or delete records directly in the table below."
)

st.session_state.setdefault("applications", [])

# ---- Create: quick manual log entry ----
with st.expander("➕ Log a new application manually"):
    with st.form("quick_add", clear_on_submit=True):
        c1, c2, c3, c4 = st.columns(4)
        age = c1.number_input("Age", 18, 75, 35)
        monthly_salary = c2.number_input("Monthly salary (₹)", 5000, 1000000, 50000, step=1000)
        credit_score = c3.slider("Credit score", 300, 850, 700)
        emi_scenario = c4.selectbox("Loan type", [
            "E-commerce Shopping EMI", "Home Appliances EMI", "Vehicle EMI",
            "Personal Loan EMI", "Education EMI",
        ])
        requested_amount = c1.number_input("Requested amount (₹)", 1000, 5000000, 100000, step=1000)
        requested_tenure = c2.number_input("Requested tenure (months)", 3, 84, 12)

        if st.form_submit_button("Add & predict"):
            raw_input = dict(
                age=age, gender="Male", marital_status="Single", education="Graduate",
                monthly_salary=monthly_salary, employment_type="Private", years_of_employment=5,
                company_type="Mid-size", house_type="Rented", monthly_rent=10000, family_size=3,
                dependents=1, school_fees=0, college_fees=0, travel_expenses=3000,
                groceries_utilities=8000, other_monthly_expenses=2000, existing_loans="No",
                current_emi_amount=0, credit_score=credit_score, bank_balance=100000,
                emergency_fund=50000, emi_scenario=emi_scenario, requested_amount=requested_amount,
                requested_tenure=requested_tenure,
            )
            eligibility, _, max_emi = predict(raw_input)
            st.session_state["applications"].append({
                **raw_input, "predicted_eligibility": eligibility, "predicted_max_emi": round(max_emi, 2),
            })
            st.success(f"Logged — predicted {eligibility}, max EMI ₹{max_emi:,.0f}")

st.divider()

# ---- Read / Update / Delete ----
st.subheader(f"All applications ({len(st.session_state['applications'])})")

if not st.session_state["applications"]:
    st.info("No applications logged yet this session. Use the form above, or submit one from the Predict page.")
else:
    df = pd.DataFrame(st.session_state["applications"])
    edited = st.data_editor(
        df,
        width='stretch',
        num_rows="dynamic",  # lets admins add/delete rows directly in the table
        key="applications_editor",
    )
    col1, col2 = st.columns([1, 5])
    with col1:
        if st.button("💾 Save changes", type="primary"):
            st.session_state["applications"] = edited.to_dict("records")
            st.success("Saved.")
    with col2:
        if st.button("🗑️ Clear all applications"):
            st.session_state["applications"] = []
            st.rerun()

st.caption(
    "Note: this log lives in the browser session only (Streamlit Cloud has no built-in "
    "database) — it resets when the session ends. For persistence across sessions, this "
    "would need an external store (e.g. a Google Sheet or Postgres connection)."
)
