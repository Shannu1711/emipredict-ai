"""
Shared utilities for the EMIPredict AI app: model loading and the
prediction pipeline. Imports engineer_features() directly from Day 2's
feature_engineering.py rather than reimplementing it, so there's no risk
of the app's preprocessing drifting out of sync with what the models
were actually trained on.

Both models are XGBoost (it won on every metric in Day 3 and Day 4), so
no scaling step is needed here - only Logistic/Linear Regression needed
scaled input, and neither is the deployed model.
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from feature_engineering import ONEHOT_COLS, engineer_features

MODELS_DIR = Path(__file__).parent / "models"

RAW_INPUT_COLUMNS = [
    "age", "gender", "marital_status", "education",
    "monthly_salary", "employment_type", "years_of_employment", "company_type",
    "house_type", "monthly_rent", "family_size", "dependents",
    "school_fees", "college_fees", "travel_expenses", "groceries_utilities", "other_monthly_expenses",
    "existing_loans", "current_emi_amount", "credit_score", "bank_balance", "emergency_fund",
    "emi_scenario", "requested_amount", "requested_tenure",
]


@st.cache_resource(show_spinner="Loading models...")
def load_artifacts():
    return {
        "clf_model": joblib.load(MODELS_DIR / "best_classification_model.pkl"),
        "reg_model": joblib.load(MODELS_DIR / "best_regression_model.pkl"),
        "ohe": joblib.load(MODELS_DIR / "onehot_encoder.pkl"),
        "label_encoder": joblib.load(MODELS_DIR / "label_encoder.pkl"),
        "feature_cols": joblib.load(MODELS_DIR / "classification_feature_cols.pkl"),
    }


def preprocess(raw_input: dict) -> pd.DataFrame:
    """One raw application record in -> one model-ready row out, using
    the exact same transform pipeline as training (Day 2)."""
    artifacts = load_artifacts()
    ohe, feature_cols = artifacts["ohe"], artifacts["feature_cols"]

    df = pd.DataFrame([raw_input])
    df = engineer_features(df)

    ohe_arr = ohe.transform(df[ONEHOT_COLS])
    ohe_df = pd.DataFrame(ohe_arr, columns=ohe.get_feature_names_out(ONEHOT_COLS), index=df.index)
    df = pd.concat([df.drop(columns=ONEHOT_COLS), ohe_df], axis=1)

    return df[feature_cols]


def predict(raw_input: dict):
    """Returns (eligibility_label, {class: probability}, max_monthly_emi)."""
    artifacts = load_artifacts()
    clf_model, reg_model, label_encoder = artifacts["clf_model"], artifacts["reg_model"], artifacts["label_encoder"]

    X = preprocess(raw_input)

    eligibility_encoded = clf_model.predict(X)[0]
    eligibility_label = label_encoder.inverse_transform([eligibility_encoded])[0]
    probabilities = clf_model.predict_proba(X)[0]
    prob_dict = dict(zip(label_encoder.classes_, probabilities))

    # 500 is the real floor observed throughout the training data (Day 1) -
    # clip rather than let an unusual input produce a nonsensical negative value
    max_emi = max(500.0, float(reg_model.predict(X)[0]))

    return eligibility_label, prob_dict, max_emi
