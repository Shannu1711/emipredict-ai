"""EMIPredict AI - Home page."""
import streamlit as st

st.set_page_config(page_title="EMIPredict AI", page_icon="💳", layout="wide")

st.title("💳 EMIPredict AI")
st.subheader("Intelligent Financial Risk Assessment Platform")

st.markdown(
    """
EMIPredict AI assesses loan applications on two questions at once:

1. **Is this applicant eligible?** — Eligible / High Risk / Not Eligible
2. **What's the maximum monthly EMI they could safely afford?**

Both predictions come from the same applicant profile, trained on 404,800 historical
records across five loan types (e-commerce, home appliances, vehicle, personal, education).
"""
)

st.divider()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Classification accuracy", "94.5%", help="XGBoost, validation set")
col2.metric("High-risk recall", "95.2%", help="Share of genuinely high-risk applicants correctly flagged")
col3.metric("EMI prediction RMSE", "₹643", help="Target was under ₹2,000")
col4.metric("EMI prediction R²", "0.993", help="Share of variance explained")

st.divider()

left, right = st.columns(2)
with left:
    st.markdown("### 🎯 Predict")
    st.write("Enter an applicant's profile and get both predictions instantly.")
with right:
    st.markdown("### 📊 Data Explorer")
    st.write("Browse the training data — distributions, risk patterns, and what drives eligibility.")

left2, right2 = st.columns(2)
with left2:
    st.markdown("### ⚙️ Admin")
    st.write("Log applications, review past predictions, and manage records.")
with right2:
    st.markdown("### Models")
    st.write("Both predictions use XGBoost — it outperformed Logistic/Linear Regression and Random Forest on every metric during evaluation.")

st.sidebar.success("Pick a page above to get started.")
