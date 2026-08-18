"""
FastAPI REST API Endpoints for Flight and Hotel Price Predictions, Deals, and Metadata.
"""

import json
from typing import List
from fastapi import APIRouter, HTTPException, status
from pathlib import Path

from app.config import settings
from app.schemas.prediction import (
    FlightPredictionRequest,
    FlightPredictionResponse,
    HotelPredictionRequest,
    HotelPredictionResponse,
    DealItem,
    MetadataResponse
)
from app.services.predictor import predictor_service
from app.services.deals_service import get_live_deals
from app.ml.data_generator import AIRPORTS, AIRLINES, HOTEL_CITIES, ROOM_TYPES, BOARD_TYPES

router = APIRouter()


@router.post(
    "/predict/flight",
    response_model=FlightPredictionResponse,
    summary="Predict Flight Price & Recommendation",
    description="Calculates estimated flight ticket price, 30-day dynamic price trajectory curve, and Buy/Wait recommendation with confidence score."
)
async def predict_flight_endpoint(request: FlightPredictionRequest):
    try:
        response = predictor_service.predict_flight(request)
        return response
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Flight prediction error: {str(e)}"
        )


@router.post(
    "/predict/hotel",
    response_model=HotelPredictionResponse,
    summary="Predict Hotel Price & Recommendation",
    description="Calculates estimated hotel night & total stay price, 30-day dynamic price curve, and Buy/Wait recommendation."
)
async def predict_hotel_endpoint(request: HotelPredictionRequest):
    try:
        response = predictor_service.predict_hotel(request)
        return response
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Hotel prediction error: {str(e)}"
        )


@router.get(
    "/deals",
    response_model=List[DealItem],
    summary="Live Travel Deals Radar",
    description="Returns curated flight and hotel deals currently priced below historical averages."
)
async def get_deals_endpoint():
    return get_live_deals()


@router.get(
    "/metadata",
    response_model=MetadataResponse,
    summary="Metadata for Search Filters",
    description="Provides lists of supported airports, airlines, cities, room types, and board types."
)
async def get_metadata_endpoint():
    return MetadataResponse(
        airports=AIRPORTS,
        airlines=AIRLINES,
        hotel_cities=HOTEL_CITIES,
        room_types=ROOM_TYPES,
        board_types=BOARD_TYPES
    )


@router.get(
    "/metrics",
    summary="ML Model Performance Metrics",
    description="Returns training evaluation scores (RMSE, MAE, R², Accuracy, ROC-AUC) for flight and hotel models."
)
async def get_metrics_endpoint():
    metrics = {}
    
    if settings.FLIGHT_METRICS_PATH.exists():
        with open(settings.FLIGHT_METRICS_PATH, "r", encoding="utf-8") as f:
            metrics["flight_model"] = json.load(f)
            
    if settings.HOTEL_METRICS_PATH.exists():
        with open(settings.HOTEL_METRICS_PATH, "r", encoding="utf-8") as f:
            metrics["hotel_model"] = json.load(f)
            
    return {
        "status": "success",
        "models_loaded": True,
        "metrics": metrics
    }


@router.get(
    "/health",
    summary="API Health Check",
    description="Returns server status and version information."
)
async def health_check():
    return {
        "status": "healthy",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION
    }
