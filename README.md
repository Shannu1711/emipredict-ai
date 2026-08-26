# EMIPredict AI — Intelligent Financial Risk Assessment Platform

An ML platform that answers two questions about a loan applicant from a single profile:
1. **Eligibility** — Eligible / High Risk / Not Eligible (classification)
2. **Affordability** — the maximum monthly EMI they could safely carry (regression)

Trained on 404,800 records across five loan types (e-commerce, home appliances, vehicle, personal, education). Both tasks are served live by a Streamlit app (`/app`).

### 🚀 Live Application

[Launch EMIPredict AI](https://emipredict-ai-shannu1711.streamlit.app)

---

## Repository structure

```
data/
  raw/        emi_prediction_dataset.csv   (original, untouched)
  processed/  train.csv, val.csv, test.csv (cleaned, human-readable)
  features/   train_fe/val_fe/test_fe.csv.gz (model-ready, engineered)
src/
  clean_data.py              Day 1 - cleaning + split
  feature_engineering.py     Day 2 - derived features + encoding
  train_classification.py    Day 3 - 3 models + MLflow
  train_regression.py        Day 4 - 3 models + MLflow
models/                      fitted encoders + both winning models
reports/                     model comparison CSVs
app/                         Day 5 - the deployed Streamlit app (self-contained)
```

Each stage reads the previous stage's output, so the pipeline is fully reproducible top to bottom — see **Setup & Reproduction** below.

---

## Dataset & data quality

404,800 rows, 27 columns (25 input features + 2 targets), split roughly evenly across 5 loan scenarios (~80,950 rows each). A real audit — not just `.isnull().sum()` — surfaced four issues, all fixed in `src/clean_data.py`:

| Issue | Detail | Fix |
|---|---|---|
| Export bug | `age`, `monthly_salary`, `bank_balance` contained values like `"58.0.0"` and rarer `"23400.0.0.0"`, silently turning numeric columns into text | Regex collapses any number of duplicated trailing `.0` groups |
| Inconsistent categories | `gender` had 8 spellings (`F`/`FEMALE`/`Female`/`female`/`M`/`MALE`/`Male`/`male`) — would have fragmented one-hot encoding into 8 columns instead of 2 | Normalized to 2 values before encoding |
| Invalid sentinels | `credit_score` had ~4,776 values (1.2%) outside the real 300–850 range, clustered at exactly 0 and ~1200 | Treated as missing, median-imputed |
| Missing values | ~0.6% nulls each in `education`, `monthly_rent`, `credit_score`, `bank_balance`, `emergency_fund` | Median/mode imputed; `monthly_rent` conditionally on `house_type` (0 is legitimate for Own/Family) |

**Key EDA findings** (drive modeling decisions below):
- **`emi_eligibility` is heavily imbalanced**: Not_Eligible 77.3% / Eligible 18.4% / High_Risk 4.3%. A model that always predicts the majority class already scores 77% accuracy — so models are judged on macro-F1 and per-class recall, not accuracy alone.
- **`max_monthly_emi` floors at exactly 500 for 26% of all rows — exclusively within Not_Eligible** (34% of that class, 0% of the other two). This is real signal, not noise: ineligible applicants get floored rather than assigned a meaningful EMI capacity.
- Real ranges exceed the brief's documented ranges in places (`monthly_salary` up to ₹499,970 vs. documented 200K; `max_monthly_emi` up to ₹89,166 vs. documented 50K) — outliers, not errors, left in rather than artificially clipped.

---

## Feature engineering

16 features added on top of the 25 raw inputs (`src/feature_engineering.py`), in four groups:

- **Ratios**: `debt_to_income`, `expense_to_income`, `disposable_income`, `affordability_ratio`, `total_monthly_obligations`
- **Risk scoring**: `credit_score_tier`, `employment_stability_score` (years employed × an employer-type stability weight), `savings_cushion_ratio`, `dependents_ratio`
- **Loan-request-specific**: `requested_emi_estimate`, `requested_emi_to_income`
- **Interactions**: `credit_x_stability`, `income_per_dependent`

Categoricals are one-hot encoded; `education` and `credit_score` also get ordinal versions. The fitted `OneHotEncoder` and `StandardScaler` are saved (`models/`) and fit on **train only**, then applied unchanged to val/test — no leakage.

Note: scaled feature copies are *not* baked into the CSVs (an early version did this and produced a 256MB file); the scaler is applied on the fly only for the one model that needs it (see below).

---

## Model development & selection

Both tasks compare the same three-model shortlist and both land on the same winner:

### Classification — `emi_eligibility` (validation set)

| Model | Accuracy | Macro-F1 | ROC-AUC | High_Risk Recall |
|---|---|---|---|---|
| Logistic Regression | 81.2% | 0.645 | 0.932 | 62.5% |
| Random Forest | 92.7% | 0.795 | 0.983 | 79.5% |
| **XGBoost** | **94.5%** | **0.845** | **0.994** | **95.2%** |

### Regression — `max_monthly_emi` (validation set)

| Model | RMSE (₹) | MAE (₹) | R² | MAPE |
|---|---|---|---|---|
| Linear Regression | 4,074.8 | 2,914.0 | 0.726 | 190.1%* |
| Random Forest | 1,490.6 | 786.2 | 0.963 | 24.0% |
| **XGBoost** | **642.6** | **218.9** | **0.993** | **7.3%** |

_*MAPE divides by the true value; with 26% of rows at the ₹500 floor, a modest ₹1,000 miss reads as a 200% error. RMSE/MAE are the more reliable metrics here._

### Why XGBoost, both times

It doesn't just win on one metric — it dominates every metric on both tasks, and clears the brief's targets with real margin (>90% accuracy target → 94.5%; <2000 RMSE target → 642.6). The underlying reason is consistent across both tasks: the data has non-linear relationships — most notably the ₹500-floor censoring effect on `max_monthly_emi` — that linear models are structurally unable to represent, while tree-based/boosted models capture them naturally. Both linear baselines (Logistic and Linear Regression) needed the scaler applied and Logistic Regression still didn't fully numerically converge, likely because several Day 2 ratio features are near-linear combinations of other included columns (e.g. `disposable_income = monthly_salary − total_monthly_obligations`) — a known difficulty for linear solvers that doesn't affect tree-based models at all.

**One nuance for the live evaluation**: XGBoost's High_Risk *precision* is lower (~45%) than its recall (95.2%) — it over-flags some borderline cases to catch nearly all truly high-risk applicants. For a lender, that's the right tradeoff (a missed high-risk approval is costlier than an extra manual review), but it's worth naming explicitly rather than only citing the headline accuracy number.

---

## MLflow tracking

Every run (3 classification + 3 regression) logs full params and metrics via `mlflow.start_run()`. XGBoost models use `mlflow.xgboost.log_model()` specifically — `mlflow.sklearn.log_model()` doesn't trust XGBoost's internal types and will crash on save. View the comparison dashboard with:

```bash
mlflow ui
```

---

## Streamlit application

Three pages (`app/pages/`): **Predict** (full applicant form → both predictions), **Data Explorer** (visualizations over a 5,000-row stratified sample), **Admin** (CRUD log of applications). Full details, including how testing was done, in `app/README.md`.

Design note: `app/utils.py` imports `engineer_features()` directly from `feature_engineering.py` rather than reimplementing it, so the app's preprocessing is guaranteed identical to what the models were trained on. Since XGBoost won both tasks, the deployed app needs no scaling step at all.

---

## Business impact

- **Consistency at scale**: replaces variable manual underwriting judgment with a consistent, auditable decision process that can process far higher application volumes.
- **Risk exposure**: 95.2% recall on High_Risk means the model catches the large majority of genuinely risky applicants before approval — directly reducing default exposure. The precision tradeoff (some over-flagging) shifts cost from "bad loans issued" to "extra manual reviews," which is the cheaper failure mode for a lender.
- **Responsible lending**: the affordability model caps recommended EMI independently of what's *requested*, surfacing over-borrowing risk (an applicant requesting more than the model's safe-affordability estimate) at the point of application rather than after default.
- **Auditability**: MLflow's logged params/metrics per run and the saved model-comparison CSVs give a defensible paper trail for why a given model was selected — relevant for regulated lending contexts.

---

## Limitations & future work

- Admin page's application log is session-only (`st.session_state`) — resets when the session ends. Streamlit Cloud has no built-in database; a persistent version would need an external store (Postgres, a Google Sheet via `st.connection`, etc.).
- Trained on synthetic data with some values outside the brief's documented ranges — worth a real-world calibration pass before any production use.
- Only the required minimum of 3 models per task were compared; SVC/SVR, Decision Tree, and Gradient Boosting are documented as optional extras in the brief and would be reasonable next additions given more time.
- High_Risk precision (~45%) leaves room for improvement — worth exploring threshold tuning or cost-sensitive learning specifically for that class if manual-review capacity is limited.

---

## Setup & reproduction

```bash
pip install -r requirements.txt

python src/clean_data.py data/raw/emi_prediction_dataset.csv   # -> data/processed/
python src/feature_engineering.py                               # -> data/features/, models/
python src/train_classification.py                              # -> models/, reports/, mlruns/
python src/train_regression.py                                  # -> models/, reports/, mlruns/
mlflow ui                                                        # view tracking dashboard

cd app && pip install -r requirements.txt && streamlit run app.py   # run the app locally
```

## Deployment (Streamlit Cloud)

1. Push this repo to GitHub (instructions below).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → connect this repo.
3. Set **main file path** to `app/app.py` (the app lives in a subfolder, not repo root).
4. Deploy. First build takes a few minutes installing xgboost/scikit-learn.
5. Copy the public URL into this README's top section and into your submission.
