"""
EMIPredict AI - Feature Engineering (Day 2)

Reads the cleaned train/val/test splits from Day 1 and builds the
engineered features the brief calls for:
  - Derived financial ratios (debt-to-income, expense-to-income, affordability)
  - Risk-scoring features (credit tier, employment stability, savings cushion)
  - Categorical encoding + numerical scaling
  - Interaction features

The encoder/scaler/label-encoder are FIT ON TRAIN ONLY and just applied
(never re-fit) to val/test to avoid leakage, then saved to disk so the
same transforms can be reused by the Streamlit app at inference time.

Usage:
    python feature_engineering.py   (run from the folder with train/val/test.csv)
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder

ONEHOT_COLS = ["gender", "marital_status", "employment_type", "company_type", "house_type", "emi_scenario"]
EDUCATION_ORDER = ["High School", "Graduate", "Post Graduate", "Professional"]
EMPLOYMENT_STABILITY = {"Government": 1.0, "MNC": 0.9, "Large Indian": 0.8, "Private": 0.7, "Self-employed": 0.5, "Startup": 0.5}
DEFAULT_STABILITY = 0.6


def credit_tier(score):
    if score < 580: return 0   # Poor
    if score < 670: return 1   # Fair
    if score < 740: return 2   # Good
    if score < 800: return 3   # Very Good
    return 4                    # Excellent


def engineer_features(df):
    df = df.copy()

    # --- Derived financial ratios ---
    df["total_monthly_expenses"] = (
        df["school_fees"] + df["college_fees"] + df["travel_expenses"]
        + df["groceries_utilities"] + df["other_monthly_expenses"] + df["monthly_rent"]
    )
    df["total_monthly_obligations"] = df["total_monthly_expenses"] + df["current_emi_amount"]
    df["debt_to_income"] = df["current_emi_amount"] / df["monthly_salary"]
    df["expense_to_income"] = df["total_monthly_expenses"] / df["monthly_salary"]
    df["disposable_income"] = df["monthly_salary"] - df["total_monthly_obligations"]
    df["affordability_ratio"] = df["disposable_income"] / df["monthly_salary"]

    # --- Risk-scoring features ---
    df["credit_score_tier"] = df["credit_score"].apply(credit_tier)
    stability = df["employment_type"].map(EMPLOYMENT_STABILITY).fillna(DEFAULT_STABILITY)
    df["employment_stability_score"] = df["years_of_employment"] * stability
    df["savings_cushion_ratio"] = (df["bank_balance"] + df["emergency_fund"]) / df["monthly_salary"]
    df["dependents_ratio"] = df["dependents"] / df["family_size"].replace(0, 1)

    # --- Loan-request-specific features ---
    df["requested_emi_estimate"] = df["requested_amount"] / df["requested_tenure"]
    df["requested_emi_to_income"] = df["requested_emi_estimate"] / df["monthly_salary"]

    # --- Interaction features ---
    df["credit_x_stability"] = df["credit_score"] * df["employment_stability_score"]
    df["income_per_dependent"] = df["monthly_salary"] / (df["dependents"] + 1)

    # --- Simple encodings that don't need fitting ---
    df["existing_loans_flag"] = (df["existing_loans"] == "Yes").astype(int)
    df["education_ordinal"] = df["education"].apply(lambda e: EDUCATION_ORDER.index(e) if e in EDUCATION_ORDER else -1)

    return df


SCALE_COLS = [
    "age", "monthly_salary", "years_of_employment", "monthly_rent", "family_size",
    "dependents", "current_emi_amount", "total_monthly_expenses", "total_monthly_obligations",
    "debt_to_income", "expense_to_income", "disposable_income", "affordability_ratio",
    "credit_score", "bank_balance", "emergency_fund", "savings_cushion_ratio",
    "dependents_ratio", "requested_amount", "requested_tenure", "requested_emi_estimate",
    "requested_emi_to_income", "credit_x_stability", "income_per_dependent",
    "employment_stability_score",
]


def fit_transform_train(df):
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ohe_arr = ohe.fit_transform(df[ONEHOT_COLS])
    ohe_df = pd.DataFrame(ohe_arr, columns=ohe.get_feature_names_out(ONEHOT_COLS), index=df.index)

    # Fit the scaler here (so it learns train's mean/std) but DON'T bake
    # _scaled duplicate columns into the CSV - that doubled every numeric
    # column and ballooned train_fe.csv to 256MB. Models that need scaled
    # input (Logistic Regression, SVM/SVR) apply scaler.pkl at training
    # time instead; tree-based models (RF, XGBoost) don't need it at all.
    scaler = StandardScaler()
    scaler.fit(df[SCALE_COLS])

    out = pd.concat([df.drop(columns=ONEHOT_COLS), ohe_df], axis=1)
    return out, ohe, scaler


def transform_split(df, ohe, scaler):
    ohe_arr = ohe.transform(df[ONEHOT_COLS])
    ohe_df = pd.DataFrame(ohe_arr, columns=ohe.get_feature_names_out(ONEHOT_COLS), index=df.index)

    out = pd.concat([df.drop(columns=ONEHOT_COLS), ohe_df], axis=1)
    return out


def main():
    train = pd.read_csv("train.csv")
    val = pd.read_csv("val.csv")
    test = pd.read_csv("test.csv")

    train_fe = engineer_features(train)
    val_fe = engineer_features(val)
    test_fe = engineer_features(test)

    train_out, ohe, scaler = fit_transform_train(train_fe)
    val_out = transform_split(val_fe, ohe, scaler)
    test_out = transform_split(test_fe, ohe, scaler)

    # Label-encode the classification target (models need numeric labels)
    le = LabelEncoder()
    train_out["emi_eligibility_encoded"] = le.fit_transform(train_out["emi_eligibility"])
    val_out["emi_eligibility_encoded"] = le.transform(val_out["emi_eligibility"])
    test_out["emi_eligibility_encoded"] = le.transform(test_out["emi_eligibility"])

    # Gzip-compressed: GitHub hard-blocks any file over 100MB, and train_fe
    # alone was 116MB uncompressed. pandas reads .csv.gz transparently
    # (pd.read_csv("train_fe.csv.gz")) so nothing downstream has to change.
    train_out.to_csv("train_fe.csv.gz", index=False, compression="gzip")
    val_out.to_csv("val_fe.csv.gz", index=False, compression="gzip")
    test_out.to_csv("test_fe.csv.gz", index=False, compression="gzip")

    joblib.dump(ohe, "onehot_encoder.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(le, "label_encoder.pkl")
    joblib.dump({"onehot_cols": ONEHOT_COLS, "scale_cols": SCALE_COLS}, "feature_config.pkl")

    new_cols = [c for c in train_fe.columns if c not in train.columns]
    print(f"train_fe: {train_out.shape} | val_fe: {val_out.shape} | test_fe: {test_out.shape}")
    print(f"\n{len(new_cols)} engineered columns added:")
    print(new_cols)
    print(f"\nLabel mapping (emi_eligibility): {dict(zip(le.classes_, le.transform(le.classes_)))}")


if __name__ == "__main__":
    main()
