"""
Deals Radar and Price Drop Alert Service.
Generates high-value travel opportunities, flash deals, and anomalous price drops.
"""

from typing import List
from datetime import date, timedelta
from app.schemas.prediction import DealItem


def get_live_deals() -> List[DealItem]:
    today = date.today()

    deals = [
        DealItem(
            id="deal-fl-001",
            type="flight",
            title="İstanbul - Londra Flaş İndirim",
            route_or_city="IST → LHR (London Heathrow)",
            carrier_or_stars="Turkish Airlines • Direkt",
            departure_or_checkin=(today + timedelta(days=24)).strftime("%d %b %Y"),
            days_left=24,
            original_price=540.0,
            deal_price=369.0,
            discount_pct=31.7,
            urgency_tag="Son 4 Koltuk",
            recommendation="HEMEN AL - %32 Fiyat Avantajı"
        ),
        DealItem(
            id="deal-fl-002",
            type="flight",
            title="Sabiha Gökçen - Antalya Erken Rezervasyon",
            route_or_city="SAW → AYT (Antalya)",
            carrier_or_stars="Pegasus Airlines • Direkt",
            departure_or_checkin=(today + timedelta(days=35)).strftime("%d %b %Y"),
            days_left=35,
            original_price=135.0,
            deal_price=89.0,
            discount_pct=34.1,
            urgency_tag="Fiyat Dip Noktasında",
            recommendation="HEMEN AL - Altın Pencere"
        ),
        DealItem(
            id="deal-fl-003",
            type="flight",
            title="İstanbul - Dubai Lüks Uçuş Fırsatı",
            route_or_city="IST → DXB (Dubai)",
            carrier_or_stars="Emirates • Ekonomi",
            departure_or_checkin=(today + timedelta(days=42)).strftime("%d %b %Y"),
            days_left=42,
            original_price=780.0,
            deal_price=590.0,
            discount_pct=24.4,
            urgency_tag="Sınırlı Süre",
            recommendation="HEMEN AL - Sezon Öncesi İndirim"
        ),
        DealItem(
            id="deal-ht-001",
            type="hotel",
            title="Antalya Lara 5 Yıldızlı Ultra Her Şey Dahil",
            route_or_city="Antalya, Türkiye",
            carrier_or_stars="5 Yıldız • Resort & Spa",
            departure_or_checkin=(today + timedelta(days=18)).strftime("%d %b %Y"),
            days_left=18,
            original_price=340.0,
            deal_price=220.0,
            discount_pct=35.3,
            urgency_tag="Gecelik $220",
            recommendation="HEMEN AL - İptal Edilen Oda İndirimi"
        ),
        DealItem(
            id="deal-ht-002",
            type="hotel",
            title="Bodrum Yalıkavak Boutique Suite",
            route_or_city="Bodrum, Türkiye",
            carrier_or_stars="5 Yıldız • Deniz Manzaralı",
            departure_or_checkin=(today + timedelta(days=28)).strftime("%d %b %Y"),
            days_left=28,
            original_price=410.0,
            deal_price=285.0,
            discount_pct=30.5,
            urgency_tag="Son 2 Süit",
            recommendation="HEMEN AL - %30 Erken İndirim"
        ),
        DealItem(
            id="deal-ht-003",
            type="hotel",
            title="Paris Eyfel Manzaralı Deluxe Oda",
            route_or_city="Paris, Fransa",
            carrier_or_stars="4 Yıldız • Şehir Merkezi",
            departure_or_checkin=(today + timedelta(days=15)).strftime("%d %b %Y"),
            days_left=15,
            original_price=290.0,
            deal_price=210.0,
            discount_pct=27.6,
            urgency_tag="Özel Fırsat",
            recommendation="HEMEN AL - %28 Tasarruf"
        ),
    ]

    return deals
