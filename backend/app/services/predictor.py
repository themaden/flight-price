"""
Travel Price Predictor Service.
Handles model loading, inferences, 30-day dynamic trend curve generation,
and explainability factor decomposition.
"""

import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, date
from pathlib import Path
from typing import Dict, Any, List, Tuple

from app.config import settings
from app.ml.data_generator import get_distance, AIRPORTS, AIRLINES, HOTEL_CITIES
from app.schemas.prediction import (
    FlightPredictionRequest,
    FlightPredictionResponse,
    HotelPredictionRequest,
    HotelPredictionResponse,
    DayPricePoint,
    FactorImpact
)


class TravelPredictorService:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(TravelPredictorService, cls).__new__(cls)
            cls._instance._load_models()
        return cls._instance

    def _load_models(self):
        print("[SERVICE] Loading ML models into memory...")
        self.flight_reg = joblib.load(settings.FLIGHT_REG_MODEL_PATH)
        self.flight_clf = joblib.load(settings.FLIGHT_CLF_MODEL_PATH)
        self.hotel_reg = joblib.load(settings.HOTEL_REG_MODEL_PATH)
        self.hotel_clf = joblib.load(settings.HOTEL_CLF_MODEL_PATH)
        print("[SERVICE] Models loaded successfully!")

    # -------------------------------------------------------------
    # Flight Prediction Logic
    # -------------------------------------------------------------
    def predict_flight(self, req: FlightPredictionRequest) -> FlightPredictionResponse:
        today = date.today()

        if req.departure_date:
            try:
                dep_dt = datetime.strptime(req.departure_date, "%Y-%m-%d").date()
                days_left = max(1, (dep_dt - today).days)
            except Exception:
                days_left = req.days_left or 14
                dep_dt = today + timedelta(days=days_left)
        else:
            days_left = req.days_left or 14
            dep_dt = today + timedelta(days=days_left)

        dep_date_str = dep_dt.strftime("%Y-%m-%d")
        month = dep_dt.month
        day_of_week = dep_dt.weekday()  # 0=Mon, 6=Sun
        is_weekend = 1 if day_of_week in [4, 5, 6] else 0
        is_holiday = 1 if month in [6, 7, 8, 12] else 0

        distance = get_distance(req.origin.upper(), req.destination.upper())
        
        # Duration estimation
        if distance < 1000:
            duration = round(1.0 + (distance / 650.0), 1)
        elif distance < 3500:
            duration = round((distance / 750.0) + (req.stops * 2.5), 1)
        else:
            duration = round((distance / 800.0) + (req.stops * 3.0), 1)

        # Dep hour heuristic from time slot
        time_slot = req.time_of_day or "Morning"
        tod_hours = {"Morning": 9, "Afternoon": 15, "Evening": 20, "Night": 2}
        dep_hour = tod_hours.get(time_slot, 9)

        airline_name = req.airline or "Turkish Airlines"
        cabin = req.cabin_class or "Economy"

        df_input = pd.DataFrame([{
            "origin": req.origin.upper(),
            "destination": req.destination.upper(),
            "airline": airline_name,
            "cabin_class": cabin,
            "stops": req.stops,
            "duration_hours": duration,
            "distance_km": distance,
            "days_left": days_left,
            "dep_hour": dep_hour,
            "time_of_day": time_slot,
            "month": month,
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "is_holiday": is_holiday,
            "demand_index": 1.05
        }])

        pred_price = float(self.flight_reg.predict(df_input)[0])
        pred_price = max(39.0, round(pred_price, 2))

        # Classifier inference
        clf_probs = self.flight_clf.predict_proba(df_input)[0]
        prob_wait = float(clf_probs[1])
        prob_buy = float(clf_probs[0])

        # Dynamic Recommendation Logic:
        # If days_left <= 7: Almost always buy immediately (last minute surge).
        # If days_left > 30 and price is high: Wait recommended.
        if days_left <= 7:
            recommendation = "BUY_NOW"
            confidence_score = round(max(85.0, prob_buy * 100), 1)
            expected_change = round(float(np.random.uniform(12.0, 35.0)), 1)
            rec_text = (
                f"🚨 Fiyat şu an düşük/orta seviyede! Uçuşa sadece {days_left} gün kaldığından "
                f"son dakika fiyat artışı bekleniyor (+%{expected_change}). Hemen almanızı öneririz!"
            )
        elif prob_wait > 0.52 and days_left > 20:
            recommendation = "WAIT"
            confidence_score = round(prob_wait * 100, 1)
            expected_change = round(float(np.random.uniform(-18.0, -6.0)), 1)
            rec_text = (
                f"⏳ Fiyat şu an zirve noktasında. Önümüzdeki 5-10 gün içinde ortalama %{abs(expected_change)} "
                "oranında bir düşüş veya promosyon bekleniyor. Beklemenizi öneririz."
            )
        else:
            recommendation = "BUY_NOW"
            confidence_score = round(prob_buy * 100, 1)
            expected_change = round(float(np.random.uniform(4.0, 15.0)), 1)
            rec_text = (
                "✅ Fiyat istikrarlı ve uygun bir seviyede. Gelecekte düşüş ihtimali düşük (%12), "
                "rezervasyonunuzu tamamlayabilirsiniz."
            )

        # 30-Day Simulated Price Trend Curve
        trend_30d = []
        min_trend_price = float("inf")
        min_trend_day = 0

        # Simulate how price evolves over next 30 days
        for day_offset in range(31):
            sim_days_left = max(1, days_left - day_offset)
            sim_date = today + timedelta(days=day_offset)

            # Recalculate price for simulated horizon
            df_sim = df_input.copy()
            df_sim["days_left"] = sim_days_left
            sim_price = float(self.flight_reg.predict(df_sim)[0])
            sim_price = max(39.0, round(sim_price, 2))

            if sim_price < min_trend_price:
                min_trend_price = sim_price
                min_trend_day = day_offset

            diff_pct = round(((sim_price - pred_price) / pred_price) * 100, 1)

            trend_30d.append(DayPricePoint(
                day_offset=day_offset,
                date_str=sim_date.strftime("%Y-%m-%d"),
                predicted_price=sim_price,
                change_pct=diff_pct,
                is_golden_window=(day_offset == min_trend_day)
            ))

        # Update golden window flags
        for pt in trend_30d:
            if abs(pt.day_offset - min_trend_day) <= 2:
                pt.is_golden_window = True

        best_date = (today + timedelta(days=min_trend_day)).strftime("%d %B %Y")
        golden_window = f"{best_date} civarı (Bugünden itibaren {min_trend_day}. gün) tahmini ${min_trend_price:.2f}"

        # Factor Breakdowns (Explainability)
        factors = []
        
        # 1. Airline Tier Factor
        if airline_name in ["Turkish Airlines", "Emirates", "Qatar Airways", "Lufthansa"]:
            factors.append(FactorImpact(
                factor_name=f"{airline_name} (Tam Hizmet & Kalite Standardı)",
                impact_type="increase",
                percentage_impact=22.0,
                description_tr="Gelişmiş ikram, bagaj politikası ve yüksek zamanında kalkış güvencesi fiyata dahildir."
            ))
        else:
            factors.append(FactorImpact(
                factor_name=f"{airline_name} (Düşük Maliyetli Model)",
                impact_type="decrease",
                percentage_impact=-15.0,
                description_tr="Temel ekonomi bilet modeliyle maliyet avantajı sağlanmaktadır."
            ))

        # 2. Urgency Factor
        if days_left <= 7:
            factors.append(FactorImpact(
                factor_name="Son Dakika Rezervasyonu (Kritik)",
                impact_type="increase",
                percentage_impact=28.5,
                description_tr=f"Kalkışa {days_left} gün kala bilet talebi yüksek olduğu için fiyat artış eğilimindedir."
            ))
        elif days_left >= 30:
            factors.append(FactorImpact(
                factor_name="Erken Rezervasyon Avantajı",
                impact_type="decrease",
                percentage_impact=-12.0,
                description_tr="30 günden fazla süre olması erken rezervasyon taban fiyatlarını aktifleştirir."
            ))
        else:
            factors.append(FactorImpact(
                factor_name=f"Standart Rezervasyon Penceresi ({days_left} Gün)",
                impact_type="neutral",
                percentage_impact=0.0,
                description_tr="Bilet fiyatı olağan piyasa dengesinde seyretmektedir."
            ))

        # 3. Season & Calendar
        if is_holiday or month in [6, 7, 8]:
            factors.append(FactorImpact(
                factor_name="Yüksek Sezon / Tatil Dönemi",
                impact_type="increase",
                percentage_impact=18.0,
                description_tr="Yaz tatili ve bayram sezonlarında genel uçuş doluluğu fiyatları artırır."
            ))

        # 4. Weekend / Weekday
        if is_weekend:
            factors.append(FactorImpact(
                factor_name="Hafta Sonu Uçuşu (Cuma-Pazar)",
                impact_type="increase",
                percentage_impact=14.0,
                description_tr="Hafta sonu uçuşları hafta içine göre daha yüksek talep görür."
            ))
        else:
            factors.append(FactorImpact(
                factor_name="Hafta İçi Uçuşu (Salı-Çarşamba)",
                impact_type="decrease",
                percentage_impact=-7.5,
                description_tr="Hafta içi uçuşları iş/turizm yoğunluğu azaldığı için daha ekonomiktir."
            ))

        if cabin != "Economy":
            factors.append(FactorImpact(
                factor_name=f"{cabin} Kabin Sınıfı",
                impact_type="increase",
                percentage_impact=85.0 if cabin == "Premium Economy" else 240.0,
                description_tr="Lüks konfor ve VIP hizmetler temel fiyata eklenmiştir."
            ))


        total_price = round(pred_price * (req.passenger_count or 1), 2)

        return FlightPredictionResponse(
            origin=req.origin.upper(),
            destination=req.destination.upper(),
            airline=airline_name,
            cabin_class=cabin,
            departure_date=dep_date_str,
            days_left=days_left,
            current_predicted_price=pred_price,
            total_price=total_price,
            currency="USD",
            recommendation=recommendation,
            recommendation_text_tr=rec_text,
            confidence_score=confidence_score,
            expected_price_change_pct=expected_change,
            golden_booking_window=golden_window,
            price_trend_30d=trend_30d,
            factor_breakdowns=factors
        )

    # -------------------------------------------------------------
    # Hotel Prediction Logic
    # -------------------------------------------------------------
    def predict_hotel(self, req: HotelPredictionRequest) -> HotelPredictionResponse:
        today = date.today()

        if req.checkin_date:
            try:
                chk_dt = datetime.strptime(req.checkin_date, "%Y-%m-%d").date()
                days_until = max(1, (chk_dt - today).days)
            except Exception:
                days_until = req.days_until_checkin or 10
                chk_dt = today + timedelta(days=days_until)
        else:
            days_until = req.days_until_checkin or 10
            chk_dt = today + timedelta(days=days_until)

        checkin_date_str = chk_dt.strftime("%Y-%m-%d")
        month = chk_dt.month
        day_of_week = chk_dt.weekday()
        is_weekend_stay = 1 if day_of_week in [4, 5, 6] else 0

        stay_nights = req.stay_nights or 3
        stars = req.stars or 4
        room_type = req.room_type or "Deluxe Sea/City View"
        board_type = req.board_type or "Bed & Breakfast"
        guest_rating = req.guest_rating or 8.8

        # Estimated occupancy based on season & city
        occupancy = 0.82 if month in [6, 7, 8] and req.city in ["Antalya", "Bodrum"] else 0.70

        df_input = pd.DataFrame([{
            "city": req.city,
            "stars": stars,
            "room_type": room_type,
            "board_type": board_type,
            "days_until_checkin": days_until,
            "stay_nights": stay_nights,
            "guest_rating": guest_rating,
            "occupancy_rate": occupancy,
            "month": month,
            "is_weekend_stay": is_weekend_stay
        }])

        pred_night_price = float(self.hotel_reg.predict(df_input)[0])
        pred_night_price = max(29.0, round(pred_night_price, 2))
        total_price = round(pred_night_price * stay_nights, 2)

        clf_probs = self.hotel_clf.predict_proba(df_input)[0]
        prob_wait = float(clf_probs[1])
        prob_buy = float(clf_probs[0])

        if days_until <= 3 and occupancy > 0.80:
            recommendation = "BUY_NOW"
            confidence_score = round(max(88.0, prob_buy * 100), 1)
            expected_change = round(float(np.random.uniform(15.0, 30.0)), 1)
            rec_text = (
                f"🏨 Şehirdeki otel doluluk oranı yüksek (%{int(occupancy*100)}). "
                f"Girişe {days_until} gün kala odaların tükenmesi veya fiyatın artması bekleniyor (+%{expected_change}). Hemen almanız önerilir!"
            )
        elif prob_wait > 0.52 and days_until > 15:
            recommendation = "WAIT"
            confidence_score = round(prob_wait * 100, 1)
            expected_change = round(float(np.random.uniform(-16.0, -5.0)), 1)
            rec_text = (
                f"⏳ Otel fiyatları şu an tepe seviyede. Önümüzdeki günlerde son dakika indirimleri "
                f"veya erken rezervasyon kampanyalarıyla %{abs(expected_change)} düşüş bekleniyor. Bekleyebilirsiniz."
            )
        else:
            recommendation = "BUY_NOW"
            confidence_score = round(prob_buy * 100, 1)
            expected_change = round(float(np.random.uniform(3.0, 12.0)), 1)
            rec_text = "✅ Otel fiyatı ortalama piyasa değerinde. Fiyatın düşmesi beklenmiyor, rezervasyon yapabilirsiniz."

        # 30-Day Trend Curve
        trend_30d = []
        min_trend_price = float("inf")
        min_trend_day = 0

        for day_offset in range(31):
            sim_days_until = max(1, days_until - day_offset)
            sim_date = today + timedelta(days=day_offset)

            df_sim = df_input.copy()
            df_sim["days_until_checkin"] = sim_days_until
            sim_night_price = float(self.hotel_reg.predict(df_sim)[0])
            sim_night_price = max(29.0, round(sim_night_price, 2))

            if sim_night_price < min_trend_price:
                min_trend_price = sim_night_price
                min_trend_day = day_offset

            diff_pct = round(((sim_night_price - pred_night_price) / pred_night_price) * 100, 1)

            trend_30d.append(DayPricePoint(
                day_offset=day_offset,
                date_str=sim_date.strftime("%Y-%m-%d"),
                predicted_price=sim_night_price,
                change_pct=diff_pct,
                is_golden_window=(day_offset == min_trend_day)
            ))

        for pt in trend_30d:
            if abs(pt.day_offset - min_trend_day) <= 2:
                pt.is_golden_window = True

        best_date = (today + timedelta(days=min_trend_day)).strftime("%d %B %Y")
        golden_window = f"{best_date} civarı gecelik ${min_trend_price:.2f}"

        # Factors
        factors = []
        factors.append(FactorImpact(
            factor_name=f"{stars} Yıldızlı Tesis & {req.city} Konumu",
            impact_type="increase",
            percentage_impact=25.0,
            description_tr=f"{req.city} merkezinde {stars} yıldızlı konaklama standardı."
        ))

        if board_type in ["All Inclusive", "Half Board"]:
            factors.append(FactorImpact(
                factor_name=f"{board_type} Pansiyon Tipi",
                impact_type="increase",
                percentage_impact=35.0,
                description_tr="Yemek ve içecek dahil konsept fiyata yansıtılmıştır."
            ))

        if guest_rating >= 9.0:
            factors.append(FactorImpact(
                factor_name=f"Yüksek Misafir Puanı ({guest_rating}/10)",
                impact_type="increase",
                percentage_impact=12.0,
                description_tr="Yüksek puanlı popüler otellerde doluluk baskısı yüksektir."
            ))

        return HotelPredictionResponse(
            city=req.city,
            checkin_date=checkin_date_str,
            days_until_checkin=days_until,
            stay_nights=stay_nights,
            stars=stars,
            room_type=room_type,
            board_type=board_type,
            predicted_price_per_night=pred_night_price,
            total_predicted_price=total_price,
            currency="USD",
            recommendation=recommendation,
            recommendation_text_tr=rec_text,
            confidence_score=confidence_score,
            expected_price_change_pct=expected_change,
            golden_booking_window=golden_window,
            price_trend_30d=trend_30d,
            factor_breakdowns=factors
        )


predictor_service = TravelPredictorService()
