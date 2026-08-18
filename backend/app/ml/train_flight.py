"""
Model Training Script for Flight Price Prediction & Buy/Wait Classification.
Trains and serializes Scikit-Learn Pipelines with evaluation metrics.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# Add backend directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, roc_auc_score, f1_score, classification_report
from sklearn.pipeline import Pipeline

from app.ml.data_generator import generate_flight_dataset
from app.ml.feature_engineering import build_flight_preprocessor

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent.parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def train_flight_models(n_samples: int = 25000):
    print(f"[FLIGHT] Generating {n_samples} flight records for training...")
    df = generate_flight_dataset(n_samples=n_samples)

    feature_cols = [
        "origin", "destination", "airline", "cabin_class", "stops",
        "duration_hours", "distance_km", "days_left", "dep_hour",
        "time_of_day", "month", "day_of_week", "is_weekend",
        "is_holiday", "demand_index"
    ]

    X = df[feature_cols]
    y_reg = df["current_price"]
    y_clf = df["decision_label"]

    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )

    print("\n--- 1. Training Flight Price Regressor (HistGradientBoosting) ---")
    reg_pipeline = Pipeline([
        ("preprocessor", build_flight_preprocessor()),
        ("model", HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.08,
            max_depth=10,
            l2_regularization=0.1,
            random_state=42
        ))
    ])

    reg_pipeline.fit(X_train, y_reg_train)
    y_reg_pred = reg_pipeline.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_reg_test, y_reg_pred))
    mae = mean_absolute_error(y_reg_test, y_reg_pred)
    r2 = r2_score(y_reg_test, y_reg_pred)
    mape = np.mean(np.abs((y_reg_test - y_reg_pred) / y_reg_test)) * 100

    print(f"Regression Metrics:")
    print(f"   RMSE: ${rmse:.2f}")
    print(f"   MAE:  ${mae:.2f}")
    print(f"   R2:   {r2:.4f}")
    print(f"   MAPE: {mape:.2f}%")

    print("\n--- 2. Training Flight Buy/Wait Decision Classifier ---")
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf_pipeline = Pipeline([
        ("preprocessor", build_flight_preprocessor()),
        ("model", HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.08,
            max_depth=6,
            class_weight="balanced",
            random_state=42
        ))
    ])

    clf_pipeline.fit(X_train, y_clf_train)
    y_clf_pred = clf_pipeline.predict(X_test)
    y_clf_prob = clf_pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_clf_test, y_clf_pred)
    roc_auc = roc_auc_score(y_clf_test, y_clf_prob)
    f1 = f1_score(y_clf_test, y_clf_pred)

    print(f"Classification Metrics (Buy Now vs Wait):")
    print(f"   Accuracy: {acc * 100:.2f}%")
    print(f"   ROC-AUC:  {roc_auc:.4f}")
    print(f"   F1-Score: {f1:.4f}")


    # Save models
    reg_path = ARTIFACTS_DIR / "flight_price_pipeline.joblib"
    clf_path = ARTIFACTS_DIR / "flight_decision_pipeline.joblib"
    metrics_path = ARTIFACTS_DIR / "flight_metrics.json"

    print(f"\nSaving flight model pipelines to {ARTIFACTS_DIR}...")
    joblib.dump(reg_pipeline, reg_path, compress=3)
    joblib.dump(clf_pipeline, clf_path, compress=3)


    metrics = {
        "regression": {
            "rmse": round(float(rmse), 2),
            "mae": round(float(mae), 2),
            "r2": round(float(r2), 4),
            "mape": round(float(mape), 2)
        },
        "classification": {
            "accuracy": round(float(acc), 4),
            "roc_auc": round(float(roc_auc), 4),
            "f1": round(float(f1), 4)
        },
        "training_samples": len(df)
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("✅ Flight training & serialization complete!")
    return metrics


if __name__ == "__main__":
    train_flight_models()
