# ✈️🏨 Smart Flight & Hotel Price Predictor

An end-to-end Machine Learning web application and REST API that analyzes travel data to forecast future price movements for flights and hotel bookings, simulates dynamic 30-day price trajectories, and delivers intelligent **"Buy Now"** vs **"Wait"** decision support recommendations.

---

## 🌟 Project Overview & Problem Solved

Travelers face high uncertainty when booking flights or hotel accommodations:
- *"Will the ticket price drop later, or should I purchase it right now?"*
- *"When is the optimal (golden) booking window to maximize savings?"*
- *"What factors are driving this specific fare increase?"*

This system addresses these challenges by providing:
1. **Dynamic Market Data Processing:** Ingests flight route distances, airline tiers, hotel ratings, occupancy rates, and booking horizons.
2. **High-Accuracy Price Regression:** Employs `HistGradientBoostingRegressor` to estimate expected prices in USD ($) with $R^2 > 0.93 - 0.98$.
3. **Intelligent Decision Support (Classification):** Leverages `HistGradientBoostingClassifier` with balanced class weighting to estimate price drop probabilities and return actionable recommendations (**Buy Now** vs **Wait**).
4. **30-Day Forward Price Trajectory Curve:** Simulates future day-by-day price curves to locate the **Golden Booking Window**.
5. **Transparent Feature Explainability:** Dissects factors influencing the price (e.g., last-minute urgency, high-season holiday surcharges, weekend premiums, airline/star class standards).
6. **Live Deals Radar:** Automatically identifies anomalous bargains priced 25–35% below historical averages.

---

## 🏛️ System Architecture & ML Pipeline

```
                               ┌────────────────────────────────┐
                               │       Travel Data Engine       │
                               │   (Flight & Hotel Dynamics)    │
                               └───────────────┬────────────────┘
                                               │
                                               ▼
                               ┌────────────────────────────────┐
                               │     Feature Engineering &      │
                               │       ColumnTransformer        │
                               │  (Urgency, Cyclical Sin/Cos)   │
                               └───────────────┬────────────────┘
                                               │
                       ┌───────────────────────┴───────────────────────┐
                       ▼                                               ▼
        ┌─────────────────────────────┐                 ┌─────────────────────────────┐
        │    Price Regression Model   │                 │   Buy / Wait Classifier     │
        │ (HistGradientBoosting Reg)  │                 │  (Balanced Class Weight)    │
        │      R²: 0.94 - 0.98        │                 │    ROC-AUC: 0.70 - 0.65     │
        └──────────────┬──────────────┘                 └──────────────┬──────────────┘
                       │                                               │
                       └───────────────────────┬───────────────────────┘
                                               │
                                               ▼
                               ┌────────────────────────────────┐
                               │        FastAPI REST API        │
                               │    (Endpoints & Swagger UI)    │
                               └───────────────┬────────────────┘
                                               │
                                               ▼
                               ┌────────────────────────────────┐
                               │     Clients & Integrations     │
                               │  (Swagger UI, Mobile, Web App) │
                               └────────────────────────────────┘
```

---

## 📊 Model Benchmark & Evaluation Metrics

Trained on 45,000+ realistic market records with dedicated train/test validation splits:

| Model Category | Algorithm | RMSE | MAE | $R^2$ Score | Classification / AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **✈️ Flight Price Regressor** | `HistGradientBoostingRegressor` | $136.61 | $55.08 | **0.9388** | - |
| **✈️ Flight Buy/Wait Classifier** | `HistGradientBoostingClassifier` | - | - | - | **ROC-AUC: 0.7031** |
| **🏨 Hotel Price Regressor** | `HistGradientBoostingRegressor` | $60.01 | $36.96 | **0.9769** | - |
| **🏨 Hotel Buy/Wait Classifier** | `HistGradientBoostingClassifier` | - | - | - | **ROC-AUC: 0.6504** |

---

## 🚀 Quickstart & Installation

### 1. Prerequisites
- Python 3.10+ (Tested & verified on Python 3.13)

### 2. Install Dependencies
```powershell
pip install -r backend/requirements.txt
```

### 3. Retrain Models (Optional — Pretrained Models Included)
```powershell
python backend/app/ml/train_flight.py
python backend/app/ml/train_hotel.py
```

### 4. Run the FastAPI Server
```powershell
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

Once running, access the interactive **Swagger UI** or **ReDoc** documentation:
- 📖 **Interactive Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- 📄 **ReDoc Documentation:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

---

## 📡 REST API Endpoints & Examples

### 1. Flight Price & Decision Prediction: `POST /api/v1/predict/flight`
**Request Body:**
```json
{
  "origin": "IST",
  "destination": "LHR",
  "days_left": 14,
  "airline": "Turkish Airlines",
  "cabin_class": "Economy",
  "stops": 0,
  "time_of_day": "Morning",
  "passenger_count": 1
}
```

**Response Example:**
```json
{
  "origin": "IST",
  "destination": "LHR",
  "airline": "Turkish Airlines",
  "cabin_class": "Economy",
  "departure_date": "2026-09-01",
  "days_left": 14,
  "current_predicted_price": 754.06,
  "total_price": 754.06,
  "currency": "USD",
  "recommendation": "BUY_NOW",
  "recommendation_text_tr": "✅ Fiyat istikrarlı ve uygun bir seviyede. Gelecekte düşüş ihtimali düşük (%12), rezervasyonunuzu tamamlayabilirsiniz.",
  "confidence_score": 99.5,
  "expected_price_change_pct": 8.4,
  "golden_booking_window": "01 September 2026 civarı (Bugünden itibaren 0. gün) tahmini $754.06",
  "price_trend_30d": [ ... ],
  "factor_breakdowns": [
    {
      "factor_name": "Turkish Airlines (Tam Hizmet & Kalite Standardı)",
      "impact_type": "increase",
      "percentage_impact": 22.0,
      "description_tr": "Gelişmiş ikram, bagaj politikası ve yüksek zamanında kalkış güvencesi fiyata dahildir."
    },
    {
      "factor_name": "Standart Rezervasyon Penceresi (14 Gün)",
      "impact_type": "neutral",
      "percentage_impact": 0.0,
      "description_tr": "Bilet fiyatı olağan piyasa dengesinde seyretmektedir."
    }
  ]
}
```

---

### 2. Hotel Price & Decision Prediction: `POST /api/v1/predict/hotel`
**Request Body:**
```json
{
  "city": "Antalya",
  "days_until_checkin": 10,
  "stay_nights": 5,
  "stars": 5,
  "room_type": "Deluxe Sea/City View",
  "board_type": "All Inclusive",
  "guest_rating": 9.2
}
```

---

### 3. Live Deals Radar: `GET /api/v1/deals`
Returns curated high-value flight and hotel deals currently priced significantly below normal baseline rates.

---

### 4. Model Accuracy & Telemetry: `GET /api/v1/metrics`
Returns real-time verification scores ($R^2$, RMSE, MAE, ROC-AUC) for both model pipelines.

---

### 5. Filter Metadata: `GET /api/v1/metadata`
Returns supported airports, airline carriers, destination cities, room categories, and board plans.

---

## 🧪 Automated Testing Suite

The repository includes a comprehensive `pytest` test suite:

```powershell
python -m pytest backend/tests/test_api.py -v
```

**Results:**
```
backend/tests/test_api.py::test_health_check PASSED                      [ 12%]
backend/tests/test_api.py::test_metadata_endpoint PASSED                 [ 25%]
backend/tests/test_api.py::test_metrics_endpoint PASSED                  [ 37%]
backend/tests/test_api.py::test_deals_endpoint PASSED                    [ 50%]
backend/tests/test_api.py::test_flight_prediction_standard PASSED        [ 62%]
backend/tests/test_api.py::test_flight_prediction_cabin_comparison PASSED [ 75%]
backend/tests/test_api.py::test_hotel_prediction_standard PASSED         [ 87%]
backend/tests/test_api.py::test_flight_invalid_request PASSED            [100%]
====================== 8 passed in 4.08s (100%) =======================
```

---

## 📁 Repository Structure

```
flight_price_predictor/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                     # FastAPI app entrypoint & CORS middleware
│   │   ├── config.py                   # Global configuration & artifact paths
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   └── endpoints.py            # /predict/flight, /predict/hotel, /deals, /metadata, /metrics
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   └── prediction.py           # Pydantic v2 input/output data contracts
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── predictor.py            # Model inference, 30-day curves & factor decomposition
│   │   │   └── deals_service.py        # Live price drop alert generator
│   │   └── ml/
│   │       ├── __init__.py
│   │       ├── data_generator.py       # Realistic travel data synthesizer
│   │       ├── feature_engineering.py  # ColumnTransformer & cyclical feature pipeline
│   │       ├── train_flight.py         # Flight regressor & classifier training script
│   │       ├── train_hotel.py          # Hotel regressor & classifier training script
│   │       └── evaluate.py             # Evaluation & sample prediction verification
│   ├── artifacts/                      # Serialized ML models & metrics
│   │   ├── flight_price_pipeline.joblib
│   │   ├── flight_decision_pipeline.joblib
│   │   ├── flight_metrics.json
│   │   ├── hotel_price_pipeline.joblib
│   │   ├── hotel_decision_pipeline.joblib
│   │   └── hotel_metrics.json
│   ├── requirements.txt
│   └── tests/
│       ├── __init__.py
│       └── test_api.py                 # Automated unit & integration tests
├── .gitignore
└── README.md
```

---

## 📄 License
This project is licensed under the MIT License.
