"""
Unit and Integration Tests for Flight and Hotel Prediction API.
Tests endpoints, schemas, ML model outputs, edge cases, and error handling.
"""

import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

# Add backend directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data


def test_metadata_endpoint():
    response = client.get("/api/v1/metadata")
    assert response.status_code == 200
    data = response.json()
    assert "airports" in data
    assert len(data["airports"]) >= 5
    assert "airlines" in data
    assert "hotel_cities" in data
    assert "Istanbul" in data["hotel_cities"]


def test_metrics_endpoint():
    response = client.get("/api/v1/metrics")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "flight_model" in data["metrics"]
    assert "hotel_model" in data["metrics"]
    assert data["metrics"]["flight_model"]["regression"]["r2"] > 0.85
    assert data["metrics"]["hotel_model"]["regression"]["r2"] > 0.90


def test_deals_endpoint():
    response = client.get("/api/v1/deals")
    assert response.status_code == 200
    deals = response.json()
    assert isinstance(deals, list)
    assert len(deals) > 0
    first_deal = deals[0]
    assert "deal_price" in first_deal
    assert "discount_pct" in first_deal
    assert first_deal["discount_pct"] > 0


def test_flight_prediction_standard():
    payload = {
        "origin": "IST",
        "destination": "LHR",
        "days_left": 14,
        "airline": "Turkish Airlines",
        "cabin_class": "Economy",
        "stops": 0,
        "passenger_count": 1
    }
    response = client.post("/api/v1/predict/flight", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    assert data["origin"] == "IST"
    assert data["destination"] == "LHR"
    assert data["current_predicted_price"] > 0
    assert data["recommendation"] in ["BUY_NOW", "WAIT"]
    assert len(data["recommendation_text_tr"]) > 10
    assert 0 <= data["confidence_score"] <= 100
    assert len(data["price_trend_30d"]) == 31
    assert len(data["factor_breakdowns"]) >= 2
    assert "golden_booking_window" in data


def test_flight_prediction_cabin_comparison():
    econ_payload = {
        "origin": "IST",
        "destination": "JFK",
        "days_left": 30,
        "airline": "Turkish Airlines",
        "cabin_class": "Economy"
    }
    biz_payload = {
        "origin": "IST",
        "destination": "JFK",
        "days_left": 30,
        "airline": "Turkish Airlines",
        "cabin_class": "Business"
    }
    res_econ = client.post("/api/v1/predict/flight", json=econ_payload).json()
    res_biz = client.post("/api/v1/predict/flight", json=biz_payload).json()

    assert res_biz["current_predicted_price"] > res_econ["current_predicted_price"] * 2.0


def test_hotel_prediction_standard():
    payload = {
        "city": "Antalya",
        "days_until_checkin": 12,
        "stay_nights": 4,
        "stars": 5,
        "room_type": "Deluxe Sea/City View",
        "board_type": "All Inclusive",
        "guest_rating": 9.0
    }
    response = client.post("/api/v1/predict/hotel", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["city"] == "Antalya"
    assert data["predicted_price_per_night"] > 0
    assert data["total_predicted_price"] == round(data["predicted_price_per_night"] * 4, 2)
    assert data["recommendation"] in ["BUY_NOW", "WAIT"]
    assert len(data["price_trend_30d"]) == 31
    assert len(data["factor_breakdowns"]) >= 1


def test_flight_invalid_request():
    # Missing required origin/destination
    payload = {
        "days_left": 10
    }
    response = client.post("/api/v1/predict/flight", json=payload)
    assert response.status_code == 422
