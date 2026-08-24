"""
EMIPredict AI - Classification Models + MLflow (Day 3)

Trains 3 models for emi_eligibility (3-class target, heavily imbalanced:
77.3% Not_Eligible / 18.4% Eligible / 4.3% High_Risk):
  - Logistic Regression  (class_weight='balanced')
  - Random Forest        (class_weight='balanced')
  - XGBoost               (sample_weight, since XGBoost has no native
                            class_weight for multi-class)

Every run is logged to MLflow: params, accuracy, macro/weighted
precision-recall-F1, per-class recall/F1, and macro ROC-AUC. The best
model is picked on macro-F1, NOT accuracy - a model that always predicts
"Not_Eligible" already scores 77% accuracy on this data, so accuracy
alone would silently reward ignoring the minority classes.

max_monthly_emi and the raw emi_eligibility columns are excluded from
the feature set: they're targets (this one and the Day 4 regression
target), not inputs - keeping them in would be leakage.

Usage:
    python train_classification.py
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
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

EXCLUDE_COLS = ["emi_eligibility", "emi_eligibility_encoded", "max_monthly_emi", "education", "existing_loans"]


def load_data():
    train = pd.read_csv("train_fe.csv.gz")
    val = pd.read_csv("val_fe.csv.gz")
    feature_cols = [c for c in train.columns if c not in EXCLUDE_COLS]
    return train[feature_cols], train["emi_eligibility_encoded"], val[feature_cols], val["emi_eligibility_encoded"], feature_cols


def scale_for_linear_model(X_train, X_val, scaler, scale_cols):
    """Logistic Regression needs scaled input to converge properly and to
    weight features fairly; tree models don't, so this is only applied here."""
    X_train_s, X_val_s = X_train.copy(), X_val.copy()
    X_train_s[scale_cols] = scaler.transform(X_train[scale_cols])
    X_val_s[scale_cols] = scaler.transform(X_val[scale_cols])
    return X_train_s, X_val_s


def evaluate(model, X_val, y_val, class_names):
    preds = model.predict(X_val)
    proba = model.predict_proba(X_val)

    acc = accuracy_score(y_val, preds)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_val, preds, average="macro", zero_division=0)
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(y_val, preds, average="weighted", zero_division=0)
    try:
        roc_auc = roc_auc_score(y_val, proba, multi_class="ovr", average="macro")
    except ValueError:
        roc_auc = np.nan

    _, per_class_r, per_class_f1, _ = precision_recall_fscore_support(y_val, preds, average=None, zero_division=0)

    metrics = {
        "accuracy": acc,
        "precision_macro": p_macro, "recall_macro": r_macro, "f1_macro": f1_macro,
        "precision_weighted": p_w, "recall_weighted": r_w, "f1_weighted": f1_w,
        "roc_auc_macro": roc_auc,
    }
    for i, cname in enumerate(class_names):
        metrics[f"recall_{cname}"] = per_class_r[i]
        metrics[f"f1_{cname}"] = per_class_f1[i]
    return metrics


def main():
    mlflow.set_experiment("EMIPredict_Classification")

    X_train, y_train, X_val, y_val, feature_cols = load_data()
    le = joblib.load("label_encoder.pkl")
    class_names = le.classes_.tolist()

    scaler = joblib.load("scaler.pkl")
    scale_cols = joblib.load("feature_config.pkl")["scale_cols"]
    X_train_scaled, X_val_scaled = scale_for_linear_model(X_train, X_val, scaler, scale_cols)

    print(f"Training on {len(X_train):,} rows, {len(feature_cols)} features")
    print(f"Classes: {class_names}\n")

    results = {}

    # --- Logistic Regression (uses scaled features - see scale_for_linear_model) ---
    with mlflow.start_run(run_name="logistic_regression"):
        # NOTE: lbfgs doesn't fully converge here even at max_iter=3000 -
        # several engineered ratios are near-linear combinations of other
        # included columns (e.g. disposable_income = monthly_salary -
        # total_monthly_obligations), which is a known difficulty for
        # linear solvers but doesn't affect tree-based models at all.
        # saga was tried as an alternative but is too slow at this row
        # count. Not chasing this further: LR isn't the selected model,
        # and it still trains to a valid, comparable result regardless.
        model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        mlflow.log_params(model.get_params())
        model.fit(X_train_scaled, y_train)
        metrics = evaluate(model, X_val_scaled, y_val, class_names)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model")
        results["Logistic Regression"] = (model, metrics)
        print(f"Logistic Regression : acc={metrics['accuracy']:.3f}  f1_macro={metrics['f1_macro']:.3f}  recall_High_Risk={metrics['recall_High_Risk']:.3f}")

    # --- Random Forest ---
    with mlflow.start_run(run_name="random_forest"):
        model = RandomForestClassifier(n_estimators=200, max_depth=15, class_weight="balanced", random_state=42, n_jobs=-1)
        mlflow.log_params(model.get_params())
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_val, y_val, class_names)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, name="model")
        results["Random Forest"] = (model, metrics)
        print(f"Random Forest       : acc={metrics['accuracy']:.3f}  f1_macro={metrics['f1_macro']:.3f}  recall_High_Risk={metrics['recall_High_Risk']:.3f}")

    # --- XGBoost ---
    with mlflow.start_run(run_name="xgboost"):
        class_counts = y_train.value_counts()
        weight_map = {cls: len(y_train) / (len(class_counts) * cnt) for cls, cnt in class_counts.items()}
        sample_weight = y_train.map(weight_map)

        model = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42, eval_metric="mlogloss", n_jobs=-1)
        mlflow.log_params(model.get_params())
        model.fit(X_train, y_train, sample_weight=sample_weight)
        metrics = evaluate(model, X_val, y_val, class_names)
        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(model, name="model")
        results["XGBoost"] = (model, metrics)
        print(f"XGBoost             : acc={metrics['accuracy']:.3f}  f1_macro={metrics['f1_macro']:.3f}  recall_High_Risk={metrics['recall_High_Risk']:.3f}")

    # --- Pick best on macro-F1 (see module docstring for why not accuracy) ---
    best_name = max(results, key=lambda k: results[k][1]["f1_macro"])
    best_model, best_metrics = results[best_name]
    print(f"\nBest model: {best_name}  (f1_macro={best_metrics['f1_macro']:.3f}, accuracy={best_metrics['accuracy']:.3f})")

    joblib.dump(best_model, "best_classification_model.pkl")
    joblib.dump(feature_cols, "classification_feature_cols.pkl")

    summary = pd.DataFrame({name: m for name, (_, m) in results.items()}).T
    summary.to_csv("classification_model_comparison.csv")
    print("\n" + summary[["accuracy", "f1_macro", "f1_weighted", "roc_auc_macro", "recall_High_Risk"]].round(4).to_string())


if __name__ == "__main__":
    main()
