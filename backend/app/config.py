"""
Configuration and Application Settings.
"""

from pathlib import Path
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


class Settings(BaseModel):
    PROJECT_NAME: str = "Smart Flight & Hotel Price Predictor API"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    
    # Model Artifact Paths
    FLIGHT_REG_MODEL_PATH: Path = ARTIFACTS_DIR / "flight_price_pipeline.joblib"
    FLIGHT_CLF_MODEL_PATH: Path = ARTIFACTS_DIR / "flight_decision_pipeline.joblib"
    FLIGHT_METRICS_PATH: Path = ARTIFACTS_DIR / "flight_metrics.json"

    HOTEL_REG_MODEL_PATH: Path = ARTIFACTS_DIR / "hotel_price_pipeline.joblib"
    HOTEL_CLF_MODEL_PATH: Path = ARTIFACTS_DIR / "hotel_decision_pipeline.joblib"
    HOTEL_METRICS_PATH: Path = ARTIFACTS_DIR / "hotel_metrics.json"

    CORS_ORIGINS: list[str] = ["*"]


settings = Settings()
