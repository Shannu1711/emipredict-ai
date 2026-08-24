"""
EMIPredict AI - Data Cleaning & Train/Val/Test Split (Day 1)

Fixes the data-quality issues found in emi_prediction_dataset.csv:
  1. A duplicated-decimal export bug ("58.0.0", "18000.0.0", "nan.0")
     corrupting age, monthly_salary, and bank_balance into text columns.
  2. gender has 8 inconsistent spellings (F/FEMALE/Female/female/M/MALE/
     Male/male) that would otherwise fragment one-hot encoding into 8
     columns instead of 2.
  3. credit_score contains ~4,776 sentinel/invalid values (clustered at
     exactly 0 and ~1200) outside the valid 300-850 range.
  4. Modest nulls (~0.6% of rows) in education, monthly_rent, credit_score,
     bank_balance, emergency_fund.
Then produces a stratified 70/15/15 train/val/test split on emi_eligibility,
since that target is heavily imbalanced (77.3% / 18.4% / 4.3%).

Usage:
    python clean_data.py path/to/emi_prediction_dataset.csv
"""
import sys
import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def fix_double_decimal(series):
    """'58.0.0' -> 58.0, '18000.0.0' -> 18000.0, 'nan.0' -> NaN."""
    def fix(v):
        if pd.isna(v):
            return np.nan
        s = str(v).strip()
        if s.lower().startswith("nan"):
            return np.nan
        s = re.sub(r"(\.\d+)(?:\.0)+$", r"\1", s)  # collapse any number of repeated trailing .0
        try:
            return float(s)
        except ValueError:
            return np.nan
    return series.apply(fix)


def clean(df):
    df = df.copy()

    # 1. Fix the duplicated-decimal export bug
    for col in ["age", "monthly_salary", "bank_balance"]:
        df[col] = fix_double_decimal(df[col])

    # 2. gender has 8 inconsistent spellings in the raw data
    #    (F/FEMALE/Female/female/M/MALE/Male/male) - normalize to 2
    df["gender"] = df["gender"].str.strip().str.lower().map({
        "f": "Female", "female": "Female", "m": "Male", "male": "Male",
    })

    # 3. credit_score: valid range is 300-850; anything outside that
    #    (data shows sentinel clusters at 0 and ~1200) is invalid, not real
    df["credit_score"] = pd.to_numeric(df["credit_score"], errors="coerce")
    df.loc[(df["credit_score"] < 300) | (df["credit_score"] > 850), "credit_score"] = np.nan

    # 4. Impute missing values
    # monthly_rent is legitimately 0 for Own/Family housing (not missing) -
    # only true gaps get the Rented-only median
    rented_median_rent = df.loc[df["house_type"] == "Rented", "monthly_rent"].median()
    df.loc[df["house_type"].isin(["Own", "Family"]) & df["monthly_rent"].isna(), "monthly_rent"] = 0
    df["monthly_rent"] = df["monthly_rent"].fillna(rented_median_rent)

    for col in ["credit_score", "bank_balance", "emergency_fund"]:
        df[col] = df[col].fillna(df[col].median())

    df["education"] = df["education"].fillna(df["education"].mode()[0])

    # 5. Drop any row where age/salary still couldn't be recovered
    before = len(df)
    df = df.dropna(subset=["age", "monthly_salary"])
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped} rows with unrecoverable age/salary values")

    # 6. Defensive duplicate check (source had 0)
    dup = df.duplicated().sum()
    if dup:
        df = df.drop_duplicates()
        print(f"Dropped {dup} exact duplicate rows")

    return df.reset_index(drop=True)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "emi_prediction_dataset.csv"
    df = pd.read_csv(path, low_memory=False)
    print(f"Loaded {len(df):,} rows, {df.shape[1]} columns")

    df = clean(df)
    print(f"After cleaning: {len(df):,} rows, dtypes fixed for age/monthly_salary/bank_balance")

    # Stratified 70/15/15 split - preserves the 77.3/18.4/4.3 class mix
    # across all three splits so no split accidentally loses the rare class
    train, temp = train_test_split(
        df, test_size=0.30, stratify=df["emi_eligibility"], random_state=42
    )
    val, test = train_test_split(
        temp, test_size=0.50, stratify=temp["emi_eligibility"], random_state=42
    )

    train.to_csv("train.csv", index=False)
    val.to_csv("val.csv", index=False)
    test.to_csv("test.csv", index=False)

    print(f"\ntrain: {len(train):,} | val: {len(val):,} | test: {len(test):,}")
    print("\nClass balance preserved across splits:")
    for name, split in [("train", train), ("val", val), ("test", test)]:
        dist = split["emi_eligibility"].value_counts(normalize=True).round(3).to_dict()
        print(f"  {name}: {dist}")


if __name__ == "__main__":
    main()
