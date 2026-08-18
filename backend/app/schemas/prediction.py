"""
Pydantic Schemas for Prediction Requests, Responses, Factors, and Deals.
"""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from datetime import date


# ==========================================
# Common / Auxiliary Schemas
# ==========================================

class DayPricePoint(BaseModel):
    day_offset: int = Field(..., description="Days relative to today (+0 to +30)")
    date_str: str = Field(..., description="Date string YYYY-MM-DD")
    predicted_price: float = Field(..., description="Simulated predicted price for this day")
    change_pct: float = Field(..., description="Change percentage compared to today's price")
    is_golden_window: bool = Field(False, description="True if this day is within the optimal booking window")


class FactorImpact(BaseModel):
    factor_name: str = Field(..., description="Human readable name of the factor")
    impact_type: Literal["increase", "decrease", "neutral"]
    percentage_impact: float = Field(..., description="Estimated percentage influence on price")
    description_tr: str = Field(..., description="Turkish explanation of the impact")


# ==========================================
# Flight Schemas
# ==========================================

class FlightPredictionRequest(BaseModel):
    origin: str = Field(..., description="Origin airport IATA code (e.g. IST, SAW, LHR)", examples=["IST"])
    destination: str = Field(..., description="Destination airport IATA code (e.g. LHR, JFK, AYT)", examples=["LHR"])
    departure_date: Optional[str] = Field(None, description="Departure date in YYYY-MM-DD format", examples=["2026-09-15"])
    days_left: Optional[int] = Field(None, ge=1, le=180, description="Alternative: days left until flight (1-180)", examples=[14])
    airline: Optional[str] = Field("Turkish Airlines", description="Preferred Airline name", examples=["Turkish Airlines"])
    cabin_class: Optional[Literal["Economy", "Premium Economy", "Business"]] = Field("Economy", description="Cabin class")
    stops: Optional[int] = Field(0, ge=0, le=2, description="Number of stops (0=Direct, 1=One stop, 2=Two+ stops)")
    time_of_day: Optional[Literal["Morning", "Afternoon", "Evening", "Night"]] = Field("Morning", description="Preferred departure time slot")
    passenger_count: Optional[int] = Field(1, ge=1, le=9, description="Number of passengers")


class FlightPredictionResponse(BaseModel):
    origin: str
    destination: str
    airline: str
    cabin_class: str
    departure_date: str
    days_left: int
    current_predicted_price: float = Field(..., description="Predicted price per ticket in USD ($)")
    total_price: float = Field(..., description="Total price for all passengers in USD ($)")
    currency: str = "USD"
    recommendation: Literal["BUY_NOW", "WAIT"]
    recommendation_text_tr: str
    confidence_score: float = Field(..., description="Confidence score percentage (0-100%)")
    expected_price_change_pct: float = Field(..., description="Estimated price change over next 5-10 days")
    golden_booking_window: str = Field(..., description="Optimal window recommendation text")
    price_trend_30d: List[DayPricePoint]
    factor_breakdowns: List[FactorImpact]


# ==========================================
# Hotel Schemas
# ==========================================

class HotelPredictionRequest(BaseModel):
    city: str = Field(..., description="Destination city (e.g. Istanbul, Antalya, London, Paris)", examples=["Antalya"])
    checkin_date: Optional[str] = Field(None, description="Check-in date in YYYY-MM-DD format", examples=["2026-09-20"])
    days_until_checkin: Optional[int] = Field(None, ge=1, le=180, description="Alternative: days until check-in", examples=[10])
    stay_nights: Optional[int] = Field(3, ge=1, le=30, description="Duration of stay in nights", examples=[5])
    stars: Optional[int] = Field(5, ge=3, le=5, description="Hotel star rating (3, 4, 5)", examples=[5])
    room_type: Optional[str] = Field("Deluxe Sea/City View", description="Room type category", examples=["Deluxe Sea/City View"])
    board_type: Optional[str] = Field("All Inclusive", description="Board basis", examples=["All Inclusive"])
    guest_rating: Optional[float] = Field(8.8, ge=6.0, le=10.0, description="Expected hotel review rating", examples=[8.8])


class HotelPredictionResponse(BaseModel):
    city: str
    checkin_date: str
    days_until_checkin: int
    stay_nights: int
    stars: int
    room_type: str
    board_type: str
    predicted_price_per_night: float = Field(..., description="Predicted price per night in USD ($)")
    total_predicted_price: float = Field(..., description="Total stay price in USD ($)")
    currency: str = "USD"
    recommendation: Literal["BUY_NOW", "WAIT"]
    recommendation_text_tr: str
    confidence_score: float
    expected_price_change_pct: float
    golden_booking_window: str
    price_trend_30d: List[DayPricePoint]
    factor_breakdowns: List[FactorImpact]


# ==========================================
# Deals & Metadata Schemas
# ==========================================

class DealItem(BaseModel):
    id: str
    type: Literal["flight", "hotel"]
    title: str
    route_or_city: str
    carrier_or_stars: str
    departure_or_checkin: str
    days_left: int
    original_price: float
    deal_price: float
    discount_pct: float
    urgency_tag: str
    recommendation: str


class MetadataResponse(BaseModel):
    airports: List[dict]
    airlines: List[dict]
    hotel_cities: List[str]
    room_types: List[dict]
    board_types: List[str]
