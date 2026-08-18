"""
Model Evaluation and Inference Verification Module.
Loads saved pipelines and runs benchmark evaluations and sample predictions.
"""

import sys
import json
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# Add backend directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ARTIFACTS_DIR = BASE_DIR / "artifacts"


def evaluate_flight_pipeline():
    print("=== EVALUATING FLIGHT PIPELINE ===")
    reg_path = ARTIFACTS_DIR / "flight_price_pipeline.joblib"
    clf_path = ARTIFACTS_DIR / "flight_decision_pipeline.joblib"
    metrics_path = ARTIFACTS_DIR / "flight_metrics.json"

    if not reg_path.exists() or not clf_path.exists():
        print("Flight models not found in artifacts!")
        return

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    print(f"Stored Flight Metrics: {json.dumps(metrics, indent=2)}")

    flight_reg = joblib.load(reg_path)
    flight_clf = joblib.load(clf_path)

    # Sample query: IST -> LHR, Turkish Airlines, Economy, 14 days left
    sample_df = pd.DataFrame([{
        "origin": "IST",
        "destination": "LHR",
        "airline": "Turkish Airlines",
        "cabin_class": "Economy",
        "stops": 0,
        "duration_hours": 4.2,
        "distance_km": 2500,
        "days_left": 14,
        "dep_hour": 9,
        "time_of_day": "Morning",
        "month": 7,
        "day_of_week": 4,
        "is_weekend": 1,
        "is_holiday": 1,
        "demand_index": 1.15
    }])

    pred_price = flight_reg.predict(sample_df)[0]
    decision_prob = flight_clf.predict_proba(sample_df)[0]
    decision = "WAIT (Bekle)" if decision_prob[1] > 0.5 else "BUY NOW (Hemen Al)"

    print("\n--- Sample Prediction Result ---")
    print(f"Route: IST -> LHR | Airline: Turkish Airlines | Class: Economy | Days Left: 14")
    print(f"Predicted Price: ${pred_price:.2f}")
    print(f"Recommendation: {decision} (Wait Prob: {decision_prob[1]*100:.1f}%, Buy Prob: {decision_prob[0]*100:.1f}%)")


def evaluate_hotel_pipeline():
    print("\n=== EVALUATING HOTEL PIPELINE ===")
    reg_path = ARTIFACTS_DIR / "hotel_price_pipeline.joblib"
    clf_path = ARTIFACTS_DIR / "hotel_decision_pipeline.joblib"
    metrics_path = ARTIFACTS_DIR / "hotel_metrics.json"

    if not reg_path.exists() or not clf_path.exists():
        print("Hotel models not found in artifacts!")
        return

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    print(f"Stored Hotel Metrics: {json.dumps(metrics, indent=2)}")

    hotel_reg = joblib.load(reg_path)
    hotel_clf = joblib.load(clf_path)

    # Sample query: Antalya, 5-star, Deluxe Sea View, 7 days left, 5 nights
    sample_df = pd.DataFrame([{
        "city": "Antalya",
        "stars": 5,
        "room_type": "Deluxe Sea/City View",
        "board_type": "All Inclusive",
        "days_until_checkin": 7,
        "stay_nights": 5,
        "guest_rating": 9.2,
        "occupancy_rate": 0.88,
        "month": 7,
        "is_weekend_stay": 1
    }])

    pred_night_price = hotel_reg.predict(sample_df)[0]
    total_price = pred_night_price * 5
    decision_prob = hotel_clf.predict_proba(sample_df)[0]
    decision = "WAIT (Bekle)" if decision_prob[1] > 0.5 else "BUY NOW (Hemen Al)"

    print("\n--- Sample Prediction Result ---")
    print(f"City: Antalya | 5 Stars | All Inclusive | 5 Nights | Check-in in 7 days")
    print(f"Predicted Night Price: ${pred_night_price:.2f} (Total: ${total_price:.2f})")
    print(f"Recommendation: {decision} (Wait Prob: {decision_prob[1]*100:.1f}%, Buy Prob: {decision_prob[0]*100:.1f}%)")


if __name__ == "__main__":
    evaluate_flight_pipeline()
    evaluate_hotel_pipeline()
