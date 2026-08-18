"""
Realistic Travel Data Generator for Flights and Hotels
Generates comprehensive synthetic datasets mimicking actual market pricing dynamics,
seasonal variations, booking horizons, and price momentum.
"""

import numpy as np
import pandas as pd
from typing import Tuple

# Random seed for reproducibility
np.random.seed(42)

AIRPORTS = [
    {"code": "IST", "city": "Istanbul", "name": "Istanbul Airport (IST)", "country": "Turkey", "type": "Hub"},
    {"code": "SAW", "city": "Istanbul", "name": "Sabiha Gokcen Airport (SAW)", "country": "Turkey", "type": "Low-Cost"},
    {"code": "AYT", "city": "Antalya", "name": "Antalya Airport (AYT)", "country": "Turkey", "type": "Resort"},
    {"code": "ADB", "city": "Izmir", "name": "Izmir Adnan Menderes (ADB)", "country": "Turkey", "type": "Regional"},
    {"code": "ESB", "city": "Ankara", "name": "Ankara Esenboga (ESB)", "country": "Turkey", "type": "Capital"},
    {"code": "BJV", "city": "Bodrum", "name": "Bodrum Milas (BJV)", "country": "Turkey", "type": "Resort"},
    {"code": "LHR", "city": "London", "name": "London Heathrow (LHR)", "country": "UK", "type": "International Hub"},
    {"code": "JFK", "city": "New York", "name": "John F. Kennedy (JFK)", "country": "USA", "type": "Transatlantic Hub"},
    {"code": "CDG", "city": "Paris", "name": "Paris Charles de Gaulle (CDG)", "country": "France", "type": "International Hub"},
    {"code": "DXB", "city": "Dubai", "name": "Dubai International (DXB)", "country": "UAE", "type": "Middle East Hub"},
    {"code": "FRA", "city": "Frankfurt", "name": "Frankfurt Airport (FRA)", "country": "Germany", "type": "European Hub"},
    {"code": "AMS", "city": "Amsterdam", "name": "Amsterdam Schiphol (AMS)", "country": "Netherlands", "type": "European Hub"},
]

AIRLINES = [
    {"name": "Turkish Airlines", "code": "TK", "tier": "Premium", "multiplier": 1.35, "baggage_included": True},
    {"name": "Pegasus Airlines", "code": "PC", "tier": "Low-Cost", "multiplier": 0.85, "baggage_included": False},
    {"name": "SunExpress", "code": "XQ", "tier": "Low-Cost", "multiplier": 0.90, "baggage_included": False},
    {"name": "AJet", "code": "VF", "tier": "Low-Cost", "multiplier": 0.80, "baggage_included": False},
    {"name": "Emirates", "code": "EK", "tier": "Luxury", "multiplier": 1.70, "baggage_included": True},
    {"name": "Lufthansa", "code": "LH", "tier": "Standard", "multiplier": 1.25, "baggage_included": True},
    {"name": "British Airways", "code": "BA", "tier": "Standard", "multiplier": 1.30, "baggage_included": True},
    {"name": "Qatar Airways", "code": "QR", "tier": "Luxury", "multiplier": 1.65, "baggage_included": True},
]

HOTEL_CITIES = ["Istanbul", "Antalya", "Bodrum", "Cappadocia", "London", "Paris", "Dubai", "New York", "Rome"]
HOTEL_CATEGORIES = [
    {"stars": 3, "base_price": 55, "type": "Budget/City"},
    {"stars": 4, "base_price": 110, "type": "Comfort/Business"},
    {"stars": 5, "base_price": 240, "type": "Luxury/Resort"},
]
ROOM_TYPES = [
    {"name": "Standard Room", "multiplier": 1.0},
    {"name": "Deluxe Sea/City View", "multiplier": 1.35},
    {"name": "Executive Suite", "multiplier": 1.85},
    {"name": "Family Villa / Penthouse", "multiplier": 2.60},
]
BOARD_TYPES = ["Room Only", "Bed & Breakfast", "Half Board", "All Inclusive"]

DISTANCE_MATRIX = {
    ("IST", "AYT"): 500, ("IST", "ADB"): 350, ("IST", "ESB"): 380, ("IST", "BJV"): 480,
    ("IST", "LHR"): 2500, ("IST", "JFK"): 8000, ("IST", "CDG"): 2250, ("IST", "DXB"): 3000,
    ("IST", "FRA"): 1850, ("IST", "AMS"): 2200,
    ("SAW", "AYT"): 490, ("SAW", "ADB"): 340, ("SAW", "ESB"): 370, ("SAW", "BJV"): 470,
    ("SAW", "LHR"): 2510, ("SAW", "DXB"): 2990, ("SAW", "FRA"): 1860,
    ("AYT", "LHR"): 3000, ("AYT", "FRA"): 2350, ("AYT", "AMS"): 2700,
    ("ADB", "FRA"): 2200, ("ADB", "LHR"): 2800,
}

def get_distance(origin: str, dest: str) -> float:
    if origin == dest:
        return 0
    pair = (origin, dest)
    reverse_pair = (dest, origin)
    if pair in DISTANCE_MATRIX:
        return DISTANCE_MATRIX[pair]
    if reverse_pair in DISTANCE_MATRIX:
        return DISTANCE_MATRIX[reverse_pair]
    # Default estimated distance for cross-continental
    return 3200.0


def generate_flight_dataset(n_samples: int = 12000) -> pd.DataFrame:
    """
    Generates a rich flight pricing dataset with market dynamics, dynamic pricing curves,
    and ground truth for price drops (for Buy vs Wait classifier).
    """
    data = []
    codes = [a["code"] for a in AIRPORTS]
    airline_names = [al["name"] for al in AIRLINES]
    airline_map = {al["name"]: al for al in AIRLINES}

    for _ in range(n_samples):
        origin = np.random.choice(codes)
        destination = np.random.choice([c for c in codes if c != origin])
        airline_name = np.random.choice(airline_names)
        airline_info = airline_map[airline_name]

        cabin_class = np.random.choice(["Economy", "Premium Economy", "Business"], p=[0.78, 0.14, 0.08])
        class_multiplier = 1.0 if cabin_class == "Economy" else (1.9 if cabin_class == "Premium Economy" else 3.8)

        # Booking horizon: days left until departure (1 to 90 days)
        days_left = int(np.random.choice(np.arange(1, 91), p=np.linspace(1.5, 0.5, 90) / np.sum(np.linspace(1.5, 0.5, 90))))
        
        # Flight departure hour and category
        dep_hour = np.random.randint(0, 24)
        if 6 <= dep_hour < 12:
            time_of_day = "Morning"
            tod_mult = 1.10  # Prime morning slots are pricier
        elif 12 <= dep_hour < 18:
            time_of_day = "Afternoon"
            tod_mult = 1.05
        elif 18 <= dep_hour < 23:
            time_of_day = "Evening"
            tod_mult = 1.02
        else:
            time_of_day = "Night"
            tod_mult = 0.88  # Red-eye / late flights cheaper

        # Stops
        dist = get_distance(origin, destination)
        if dist < 1000:
            stops = 0
            duration_hours = round(1.0 + (dist / 650.0), 1)
        elif dist < 3500:
            stops = np.random.choice([0, 1], p=[0.65, 0.35])
            duration_hours = round((dist / 750.0) + (stops * 2.5), 1)
        else:
            stops = np.random.choice([0, 1, 2], p=[0.30, 0.55, 0.15])
            duration_hours = round((dist / 800.0) + (stops * 3.0), 1)

        # Seasonality & Calendar
        month = np.random.randint(1, 13)
        day_of_week = np.random.randint(0, 7)  # 0=Mon, 6=Sun
        is_weekend = 1 if day_of_week in [4, 5, 6] else 0  # Fri, Sat, Sun
        
        # High season: Summer (June, July, August) & New Year / Dec
        is_summer = 1 if month in [6, 7, 8] else 0
        is_holiday = 1 if month in [6, 7, 8, 12] else (1 if np.random.rand() < 0.10 else 0)
        season_mult = 1.32 if is_holiday else (1.12 if is_summer else 0.95)

        # Weekend flight surcharge
        weekend_mult = 1.14 if is_weekend else 0.94

        # Route base rate (approx $0.07 - $0.12 per km base)
        base_rate = 35.0 + (dist * 0.068)

        # Dynamic Pricing Curve based on days_left:
        # - Days 90 to 45: Stable / Early bird (0.85 - 0.95)
        # - Days 44 to 21: Optimal window (0.90 - 1.05)
        # - Days 20 to 8: Rising demand (1.10 - 1.45)
        # - Days 7 to 1: Last minute exponential surge (1.50 - 2.80)
        if days_left > 45:
            horizon_factor = 0.88 + np.sin(days_left / 10.0) * 0.05
            volatility = 0.06
        elif days_left > 20:
            horizon_factor = 0.98 + (45 - days_left) * 0.008
            volatility = 0.08
        elif days_left > 7:
            horizon_factor = 1.20 + (20 - days_left) * 0.03
            volatility = 0.12
        else:
            horizon_factor = 1.65 + ((8 - days_left) ** 1.35) * 0.18
            volatility = 0.18

        # Stops discount (connecting flights are cheaper)
        stops_factor = 1.0 if stops == 0 else (0.82 if stops == 1 else 0.68)

        # Noise & Demand Index
        demand_index = np.clip(np.random.normal(1.0, 0.15), 0.70, 1.45)
        noise = np.random.normal(1.0, volatility)

        raw_price = (
            base_rate
            * airline_info["multiplier"]
            * class_multiplier
            * season_mult
            * weekend_mult
            * tod_mult
            * horizon_factor
            * stops_factor
            * demand_index
            * noise
        )
        current_price = round(max(39.0, raw_price), 2)

        # Historical 7-day moving average (simulated)
        historical_7d_avg = round(current_price * np.random.uniform(0.92, 1.08), 2)

        # Future Price 5 days ahead simulation:
        # If days_left > 25 and price is currently high, price might drop (Wait).
        # If days_left <= 14 or price is already very low, price will rise (Buy Now).
        if days_left <= 10:
            future_price_mult = np.random.uniform(1.08, 1.40)  # Almost always increases
        elif days_left <= 21:
            future_price_mult = np.random.uniform(0.96, 1.25)
        elif days_left > 40:
            # Fluctuation window, possible promotions or drops
            if current_price > historical_7d_avg * 1.06:
                future_price_mult = np.random.uniform(0.82, 0.97)  # Likely drop
            else:
                future_price_mult = np.random.uniform(0.95, 1.15)
        else:
            future_price_mult = np.random.uniform(0.90, 1.18)

        future_price = round(current_price * future_price_mult, 2)
        price_diff_pct = round(((future_price - current_price) / current_price) * 100, 1)

        # Decision Label:
        # 1 = WAIT (Bekle) if expected to drop by >= 4.0%
        # 0 = BUY NOW (Hemen Al) if expected to rise or stay roughly the same
        decision_label = 1 if price_diff_pct <= -4.0 else 0
        expected_savings_pct = abs(price_diff_pct) if decision_label == 1 else 0.0

        data.append({
            "origin": origin,
            "destination": destination,
            "airline": airline_name,
            "cabin_class": cabin_class,
            "stops": stops,
            "duration_hours": duration_hours,
            "distance_km": dist,
            "days_left": days_left,
            "dep_hour": dep_hour,
            "time_of_day": time_of_day,
            "month": month,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "is_holiday": is_holiday,
            "demand_index": round(demand_index, 2),
            "historical_7d_avg": historical_7d_avg,
            "current_price": current_price,
            "future_price": future_price,
            "price_diff_pct": price_diff_pct,
            "decision_label": decision_label,  # 0=Buy Now, 1=Wait
            "expected_savings_pct": expected_savings_pct
        })

    return pd.DataFrame(data)


def generate_hotel_dataset(n_samples: int = 10000) -> pd.DataFrame:
    """
    Generates a realistic hotel reservation pricing dataset with room categories,
    board types, local occupancy rates, and future price trajectory.
    """
    data = []

    city_multipliers = {
        "Istanbul": 1.10, "Antalya": 1.25, "Bodrum": 1.45, "Cappadocia": 1.15,
        "London": 1.90, "Paris": 1.85, "Dubai": 1.75, "New York": 2.20, "Rome": 1.55
    }

    for _ in range(n_samples):
        city = np.random.choice(HOTEL_CITIES)
        cat = np.random.choice(HOTEL_CATEGORIES)
        stars = cat["stars"]
        base_rate = cat["base_price"]

        room = np.random.choice(ROOM_TYPES)
        room_type = room["name"]
        room_mult = room["multiplier"]

        board_type = np.random.choice(BOARD_TYPES, p=[0.30, 0.40, 0.15, 0.15])
        board_mult = 1.0 if board_type == "Room Only" else (1.15 if board_type == "Bed & Breakfast" else (1.40 if board_type == "Half Board" else 1.85))

        days_until_checkin = int(np.random.choice(np.arange(1, 61)))
        stay_nights = int(np.random.choice([1, 2, 3, 4, 5, 7, 10, 14], p=[0.20, 0.25, 0.20, 0.12, 0.08, 0.10, 0.03, 0.02]))
        
        guest_rating = round(np.random.uniform(7.2, 9.8), 1)
        rating_mult = 0.90 + ((guest_rating - 7.0) * 0.08)

        # Occupancy rate (higher in resort in summer, higher in city in weekdays/events)
        month = np.random.randint(1, 13)
        is_summer = 1 if month in [6, 7, 8] else 0
        is_weekend_stay = 1 if np.random.rand() > 0.45 else 0

        occupancy_rate = np.clip(
            0.50 + (0.25 if is_summer and city in ["Antalya", "Bodrum"] else 0.10) + np.random.normal(0, 0.12),
            0.35, 0.98
        )

        # Booking horizon dynamic pricing:
        # Last minute hotel price can either drop (hotel dumping unsold rooms) or surge (if occupancy > 85%)
        if days_until_checkin <= 3:
            if occupancy_rate > 0.85:
                horizon_mult = 1.45  # High demand surge
            else:
                horizon_mult = 0.78  # Flash clearance discount!
        elif days_until_checkin <= 10:
            horizon_mult = 1.15
        elif days_until_checkin <= 30:
            horizon_mult = 1.00
        else:
            horizon_mult = 0.88  # Early bird hotel rate

        city_mult = city_multipliers.get(city, 1.0)
        noise = np.random.normal(1.0, 0.08)

        price_per_night = round(
            base_rate
            * city_mult
            * room_mult
            * board_mult
            * rating_mult
            * (1.0 + (occupancy_rate - 0.5) * 0.6)
            * horizon_mult
            * (1.12 if is_weekend_stay else 0.95)
            * noise,
            2
        )
        price_per_night = max(29.0, price_per_night)
        total_price = round(price_per_night * stay_nights, 2)

        # Future price prediction ground truth
        if days_until_checkin > 20:
            future_mult = np.random.uniform(0.88, 1.12)
        elif days_until_checkin > 7:
            future_mult = np.random.uniform(0.92, 1.20)
        else:
            future_mult = np.random.uniform(0.95, 1.35)

        future_price_per_night = round(price_per_night * future_mult, 2)
        price_diff_pct = round(((future_price_per_night - price_per_night) / price_per_night) * 100, 1)
        
        decision_label = 1 if price_diff_pct <= -5.0 else 0
        expected_savings_pct = abs(price_diff_pct) if decision_label == 1 else 0.0

        data.append({
            "city": city,
            "stars": stars,
            "room_type": room_type,
            "board_type": board_type,
            "days_until_checkin": days_until_checkin,
            "stay_nights": stay_nights,
            "guest_rating": guest_rating,
            "occupancy_rate": round(occupancy_rate, 2),
            "month": month,
            "is_weekend_stay": is_weekend_stay,
            "price_per_night": price_per_night,
            "total_price": total_price,
            "future_price_per_night": future_price_per_night,
            "price_diff_pct": price_diff_pct,
            "decision_label": decision_label,
            "expected_savings_pct": expected_savings_pct
        })

    return pd.DataFrame(data)


if __name__ == "__main__":
    print("Generating sample flight dataset...")
    df_f = generate_flight_dataset(1000)
    print(f"Flights generated: {df_f.shape}")
    print(df_f.head(3))
    
    print("\nGenerating sample hotel dataset...")
    df_h = generate_hotel_dataset(1000)
    print(f"Hotels generated: {df_h.shape}")
    print(df_h.head(3))
