"""
Feature Engineering and Preprocessing Pipelines for Flight and Hotel Pricing Models.
Provides custom transformers, cyclical time transformations, and pipeline builders.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from typing import Dict, Any


class FlightFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Computes domain-specific travel features for flights:
    - Urgency / Proximity index (1 / days_left)
    - Cyclical month & day-of-week transformations (sin/cos)
    - Speed index (distance / duration)
    - Peak travel indicator
    """
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        
        # Ensure numerical types
        days_left = np.maximum(df["days_left"].values, 0.5)
        month = df["month"].values
        day_of_week = df["day_of_week"].values
        distance = df["distance_km"].values
        duration = np.maximum(df["duration_hours"].values, 0.5)

        # Proximity & Speed features
        df["urgency_factor"] = 1.0 / (days_left + 0.5)
        df["speed_kmh"] = distance / duration

        # Cyclical Time Encoding
        df["month_sin"] = np.sin(2 * np.pi * month / 12.0)
        df["month_cos"] = np.cos(2 * np.pi * month / 12.0)
        df["dow_sin"] = np.sin(2 * np.pi * day_of_week / 7.0)
        df["dow_cos"] = np.cos(2 * np.pi * day_of_week / 7.0)

        # Interaction: High Season + Short Notice
        is_holiday = df["is_holiday"].values
        df["holiday_urgency"] = is_holiday * df["urgency_factor"].values

        return df


class HotelFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Computes domain-specific travel features for hotel bookings:
    - Booking horizon urgency
    - Occupancy pressure index
    - Cyclical month encoding
    - Value-to-quality index
    """
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        
        days_checkin = np.maximum(df["days_until_checkin"].values, 0.5)
        month = df["month"].values
        occupancy = df["occupancy_rate"].values
        stars = df["stars"].values
        rating = df["guest_rating"].values

        df["urgency_factor"] = 1.0 / (days_checkin + 0.5)
        df["demand_pressure"] = occupancy * (stars / 3.0)
        df["quality_score"] = rating * (stars / 5.0)

        # Cyclical Month
        df["month_sin"] = np.sin(2 * np.pi * month / 12.0)
        df["month_cos"] = np.cos(2 * np.pi * month / 12.0)

        return df


def build_flight_preprocessor() -> Pipeline:
    """
    Creates complete Scikit-Learn pipeline for flight pricing models.
    """
    cat_features = ["origin", "destination", "airline", "cabin_class", "time_of_day"]
    num_features = [
        "stops", "duration_hours", "distance_km", "days_left", "dep_hour",
        "month", "day_of_week", "is_weekend", "is_holiday", "demand_index",
        "urgency_factor", "speed_kmh", "month_sin", "month_cos",
        "dow_sin", "dow_cos", "holiday_urgency"
    ]

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features)
        ],
        remainder="drop"
    )

    return Pipeline([
        ("feature_engineer", FlightFeatureEngineer()),
        ("preprocessor", col_transformer)
    ])


def build_hotel_preprocessor() -> Pipeline:
    """
    Creates complete Scikit-Learn pipeline for hotel pricing models.
    """
    cat_features = ["city", "room_type", "board_type"]
    num_features = [
        "stars", "days_until_checkin", "stay_nights", "guest_rating",
        "occupancy_rate", "month", "is_weekend_stay",
        "urgency_factor", "demand_pressure", "quality_score",
        "month_sin", "month_cos"
    ]

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features)
        ],
        remainder="drop"
    )

    return Pipeline([
        ("feature_engineer", HotelFeatureEngineer()),
        ("preprocessor", col_transformer)
    ])
