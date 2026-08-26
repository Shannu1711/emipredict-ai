"""EMIPredict AI - Data Explorer page."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Explore | EMIPredict AI", page_icon="📊", layout="wide")
st.title("📊 Data Explorer")
st.caption("A 5,000-row stratified sample of the 404,800-row training set (same class balance).")


@st.cache_data
def load_sample():
    return pd.read_csv(Path(__file__).parent.parent / "data" / "app_sample_data.csv")


df = load_sample()

col1, col2, col3 = st.columns(3)
col1.metric("Sample rows", f"{len(df):,}")
col2.metric("Not_Eligible share", f"{(df['emi_eligibility'] == 'Not_Eligible').mean():.1%}")
col3.metric("High_Risk share", f"{(df['emi_eligibility'] == 'High_Risk').mean():.1%}")

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Eligibility distribution")
    counts = df["emi_eligibility"].value_counts().reset_index()
    counts.columns = ["emi_eligibility", "count"]
    fig = px.bar(counts, x="emi_eligibility", y="count", color="emi_eligibility",
                 color_discrete_map={"Eligible": "#2E7D32", "High_Risk": "#F57C00", "Not_Eligible": "#C62828"})
    fig.update_layout(showlegend=False, height=350)
    st.plotly_chart(fig, width='stretch')
    st.caption("Heavily imbalanced — this is why models are judged on macro-F1, not just accuracy.")

with right:
    st.subheader("Maximum monthly EMI distribution")
    fig = px.histogram(df, x="max_monthly_emi", nbins=50)
    fig.update_layout(height=350)
    st.plotly_chart(fig, width='stretch')
    st.caption(f"{(df['max_monthly_emi'] == 500).mean():.0%} of rows sit at the ₹500 floor.")

left2, right2 = st.columns(2)

with left2:
    st.subheader("Credit score by eligibility")
    fig = px.box(df, x="emi_eligibility", y="credit_score", color="emi_eligibility",
                 color_discrete_map={"Eligible": "#2E7D32", "High_Risk": "#F57C00", "Not_Eligible": "#C62828"})
    fig.update_layout(showlegend=False, height=350)
    st.plotly_chart(fig, width='stretch')

with right2:
    st.subheader("Monthly salary by eligibility")
    fig = px.box(df, x="emi_eligibility", y="monthly_salary", color="emi_eligibility",
                 color_discrete_map={"Eligible": "#2E7D32", "High_Risk": "#F57C00", "Not_Eligible": "#C62828"})
    fig.update_layout(showlegend=False, height=350)
    st.plotly_chart(fig, width='stretch')

st.divider()
st.subheader("Loan type breakdown")
scenario_counts = df["emi_scenario"].value_counts().reset_index()
scenario_counts.columns = ["emi_scenario", "count"]
fig = px.pie(scenario_counts, names="emi_scenario", values="count", hole=0.4)
fig.update_layout(height=400)
st.plotly_chart(fig, width='stretch')

st.divider()
st.subheader("Browse the sample")
st.dataframe(df, width='stretch', height=300)
