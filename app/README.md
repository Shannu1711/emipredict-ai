# EMIPredict AI — Streamlit App

Multi-page app serving both EMIPredict AI models:
- **Predict** — full applicant form, runs both models, shows eligibility + max safe EMI
- **Data Explorer** — visualizations over a 5,000-row stratified sample of the training data
- **Admin** — CRUD log of applications (session-only; see note below)

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Opens at `http://localhost:8501`.

## Deploy to Streamlit Cloud (Day 6)

1. Push this whole folder to a GitHub repo (keep the folder structure — `pages/`,
   `models/`, `data/`, and `.streamlit/` all need to stay exactly where they are;
   Streamlit's page routing depends on the `pages/` folder name).
2. Go to [share.streamlit.io](https://share.streamlit.io), connect the repo, set
   the main file path to `app.py`.
3. Deploy. First build takes a few minutes (installing xgboost/scikit-learn).

## How it works

- `utils.py` loads the two trained models (`models/best_classification_model.pkl`,
  `models/best_regression_model.pkl`) plus the one-hot encoder and label encoder,
  and imports `engineer_features()` straight from `feature_engineering.py` (Day 2) —
  so the app's preprocessing is *exactly* the training-time pipeline, not a
  reimplementation that could drift out of sync.
- Both deployed models are XGBoost, so no feature scaling is needed at inference
  time (only the Logistic/Linear Regression baselines needed that, and neither
  won).

## Known limitation

The Admin page's application log lives in `st.session_state` — it resets when
the session ends, since Streamlit Cloud has no built-in database. For a version
that persists across sessions, swap the session-state list for an external
store (e.g. `st.connection` to a Google Sheet or Postgres).
