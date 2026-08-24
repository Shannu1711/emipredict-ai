"""
EMIPredict AI - Regression Models + MLflow (Day 4)

Trains 3 models for max_monthly_emi (continuous target; 500-50,000 INR
per the brief, though real data extends to ~91,040 - see Day 1 findings.
26% of rows sit exactly at the 500 floor, almost entirely within
Not_Eligible):
  - Linear Regression      (uses scaled features - same reasoning as
                             Day 3's Logistic Regression: several Day 2
                             engineered ratios are near-linear combinations
                             of other included columns, e.g.
                             disposable_income = monthly_salary -
                             total_monthly_obligations, which affects
                             linear models but not tree-based ones)
  - Random Forest Regressor
  - XGBoost Regressor       (mlflow.xgboost.log_model, not mlflow.sklearn -
                             see the Day 3 crash notes)

Logs RMSE, MAE, R-squared, and MAPE to MLflow for every run. Best model
is picked on RMSE, matching the brief's stated target (<2000 INR).

emi_eligibility / emi_eligibility_encoded are excluded from the feature
set even though Day 1 found they're strongly related to this target -
that's the OTHER prediction target (Day 3), not a legitimate input, so
including it would be leakage.

Usage:
    python train_regression.py
View results:
    mlflow ui   (then open http://localhost:5000)
"""
import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error

EXCLUDE_COLS = ["max_monthly_emi", "emi_eligibility", "emi_eligibility_encoded", "education", "existing_loans"]


def load_data():
    train = pd.read_csv("train_fe.csv.gz")
    val = pd.read_csv("val_fe.csv.gz")
    feature_cols = [c for c in train.columns if c not in EXCLUDE_COLS]
    return train[feature_cols], train["max_monthly_emi"], val[feature_cols], val["max_monthly_emi"], feature_cols


def scale_for_linear_model(X_train, X_val, scaler, scale_cols):
    X_train_s, X_val_s = X_train.copy(), X_val.copy()
    X_train_s[scale_cols] = scaler.transform(X_train[scale_cols])
    X_val_s[scale_cols] = scaler.transform(X_val[scale_cols])
    return X_train_s, X_val_s


def evaluate(model, X_val, y_val):
    preds = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    mae = mean_absolute_error(y_val, preds)
    r2 = r2_score(y_val, preds)
    mape = mean_absolute_percentage_error(y_val, preds) * 100
    return {"rmse": rmse, "mae": mae, "r2": r2, "mape_pct": mape}


def main():
    mlflow.set_experiment("EMIPredict_Regression")

    X_train, y_train, X_val, y_val, feature_cols = load_data()
    scaler = joblib.load("scaler.pkl")
    scale_cols = joblib.load("feature_config.pkl")["scale_cols"]
    X_train_scaled, X_val_scaled = scale_for_linear_model(X_train, X_val, scaler, scale_cols)

    print(f"Training on {len(X_train):,} rows, {len(feature_cols)} features")
    print(f"Target range: {y_train.min():.0f} - {y_train.max():.0f} INR\n")

    results = {}

    # --- Linear Regression (scaled features) ---
    with mlflow.start_run(run_name="linear_regression"):
        model = LinearRegression()
        mlflow.log_params(model.get_params())
        model.fit(X_train_scaled, y_train)
        metrics = evaluate(model, X_val_scaled, y_val)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model")
        results["Linear Regression"] = (model, metrics)
        print(f"Linear Regression : RMSE={metrics['rmse']:.1f}  MAE={metrics['mae']:.1f}  R2={metrics['r2']:.3f}  MAPE={metrics['mape_pct']:.1f}%")

    # --- Random Forest Regressor (raw features) ---
    # NOTE: this environment has 1 CPU core, so n_jobs=-1 doesn't parallelize,
    # and regression trees are pricier per split than classification trees
    # (continuous-target variance calc vs. classification's cheaper Gini/
    # entropy). RandomForestRegressor also doesn't default max_features to
    # 'sqrt' the way RandomForestClassifier does - at the Day 3 settings
    # (200 trees, depth 15, max_features=1.0 default) this didn't finish
    # in 90s+. Scaled back here; still a solid model at this size.
    with mlflow.start_run(run_name="random_forest_regressor"):
        model = RandomForestRegressor(n_estimators=100, max_depth=10, max_features="sqrt", random_state=42, n_jobs=-1)
        mlflow.log_params(model.get_params())
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_val, y_val)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model")
        results["Random Forest"] = (model, metrics)
        print(f"Random Forest     : RMSE={metrics['rmse']:.1f}  MAE={metrics['mae']:.1f}  R2={metrics['r2']:.3f}  MAPE={metrics['mape_pct']:.1f}%")

    # --- XGBoost Regressor (raw features) ---
    with mlflow.start_run(run_name="xgboost_regressor"):
        model = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1)
        mlflow.log_params(model.get_params())
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_val, y_val)
        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(model, name="model")
        results["XGBoost"] = (model, metrics)
        print(f"XGBoost           : RMSE={metrics['rmse']:.1f}  MAE={metrics['mae']:.1f}  R2={metrics['r2']:.3f}  MAPE={metrics['mape_pct']:.1f}%")

    # --- Pick best on RMSE (matches the brief's stated target: <2000 INR) ---
    best_name = min(results, key=lambda k: results[k][1]["rmse"])
    best_model, best_metrics = results[best_name]
    print(f"\nBest model: {best_name}  (RMSE={best_metrics['rmse']:.1f}, R2={best_metrics['r2']:.3f})")

    joblib.dump(best_model, "best_regression_model.pkl")
    joblib.dump(feature_cols, "regression_feature_cols.pkl")

    summary = pd.DataFrame({name: m for name, (_, m) in results.items()}).T
    summary.to_csv("regression_model_comparison.csv")
    print("\n" + summary.round(2).to_string())


if __name__ == "__main__":
    main()
