# ✈️🏨 Akıllı Uçuş ve Otel Fiyat Tahminleyicisi (Smart Flight & Hotel Price Predictor)

Seyahat verilerini ve makine öğrenmesi algoritmalarını kullanarak bilet ve otel fiyatlarının gelecekte düşüp artacağını tahmin eden, dinamik 30 günlük fiyat eğrisi oluşturan ve kullanıcılara **"Hemen Al (Buy Now)"** veya **"Bekle (Wait)"** karar desteği sunan uçtan uca makine öğrenmesi uygulamasıdır.

---

## 🌟 Projenin Amacı ve Çözdüğü Problem

Kullanıcılar uçak bileti veya otel rezervasyonu yaparken genellikle:
- *"Fiyat daha sonra düşer mi yoksa hemen almalı mıyım?"*
- *"Rezervasyon için en ideal (altın) tarih hangisidir?"*
- *"Fiyatı bu kadar yükselten faktörler nelerdir?"*

gibi belirsizliklerle karşılaşır. Bu sistem:
1. **Geçmiş ve dinamik seyahat verilerini** işler.
2. **HistGradientBoosting Regresyon Modeli** ile beklenen kesin fiyatı ($) hesaplar.
3. **GradientBoosting Sınıflandırma Modeli** ile 5-10 gün içinde fiyatın düşme olasılığını belirleyip karar desteği (Hemen Al / Bekle) üretir.
4. **Gelecek 30 günlük dinamik fiyat eğrisini** ve **Altın Rezervasyon Penceresini (Golden Window)** simüle eder.
5. **Şeffaf Faktör Ayrıştırması (Feature Explainability)** ile fiyatı nelerin etkilediğini açıklar (son dakika aciliyeti, yüksek sezon, hafta sonu, havayolu standardı vb.).
6. **Canlı Fırsat Radarı (Deals Radar)** ile piyasa ortalamasının %25-35 altında olan fırsatları listeler.

---

## 🏛️ Mimari ve Makine Öğrenmesi Boru Hattı

```
                               ┌────────────────────────────────┐
                               │     Seyahat Veri Motoru        │
                               │  (Flight & Hotel Dynamics)     │
                               └───────────────┬────────────────┘
                                               │
                                               ▼
                               ┌────────────────────────────────┐
                               │    Feature Engineering &       │
                               │     ColumnTransformer          │
                               │  (Urgency, Cyclical Sin/Cos)   │
                               └───────────────┬────────────────┘
                                               │
                       ┌───────────────────────┴───────────────────────┐
                       ▼                                               ▼
        ┌─────────────────────────────┐                 ┌─────────────────────────────┐
        │    Fiyat Regresyon Modeli   │                 │   Al/Bekle Sınıflandırma    │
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
                               │   İstemciler / Entegrasyonlar  │
                               │  (Swagger UI, Mobile, Web App) │
                               └────────────────────────────────┘
```

---

## 📊 Model Başarım Metrikleri

Modeller 45.000+ sentetik ve dinamik piyasa kaydı üzerinden eğitilmiş ve test seti ile doğrulanmıştır:

| Model Türü | Algoritma | RMSE | MAE | $R^2$ Skoru | Sınıflandırma / AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Uçuş Fiyat Regresyonu** | `HistGradientBoostingRegressor` | $136.61 | $55.08 | **0.9388** | - |
| **Uçuş Al / Bekle Sınıflandırma** | `HistGradientBoostingClassifier` | - | - | - | **ROC-AUC: 0.7031** |
| **Otel Fiyat Regresyonu** | `HistGradientBoostingRegressor` | $60.01 | $36.96 | **0.9769** | - |
| **Otel Al / Bekle Sınıflandırma** | `HistGradientBoostingClassifier` | - | - | - | **ROC-AUC: 0.6504** |

---

## 🚀 Kurulum ve Çalıştırma

### 1. Gereksinimler
- Python 3.10+ (Python 3.13 uyumludur)

### 2. Bağımlılıkları Yükleme
```powershell
pip install -r backend/requirements.txt
```

### 3. Modelleri Eğitme (İsteğe Bağlı - Hazır Modeller Mevcuttur)
```powershell
python backend/app/ml/train_flight.py
python backend/app/ml/train_hotel.py
```

### 4. FastAPI Sunucusunu Başlatma
```powershell
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

Sunucu başladıktan sonra tarayıcınızdan **Swagger UI** dokümantasyonuna erişebilirsiniz:
👉 **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)** veya **[http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)**

---

## 📡 API Endpoint'leri ve Örnek İstekler

### 1. Uçuş Fiyatı & Karar Tahmini: `POST /api/v1/predict/flight`
**Örnek İstek Gövdesi (Request Body):**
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

**Örnek Yanıt (Response):**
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

### 2. Otel Fiyatı & Karar Tahmini: `POST /api/v1/predict/hotel`
**Örnek İstek Gövdesi:**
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

### 3. Fırsat Radarı (Canlı Düşüşler): `GET /api/v1/deals`
Piyasa ortalamasının altında olan anlık uçuş ve otel fırsatlarını döner.

---

### 4. Model Metrikleri: `GET /api/v1/metrics`
Her iki modelin $R^2$, RMSE, MAE ve ROC-AUC doğruluk skorlarını döner.

---

## 🧪 Testlerin Çalıştırılması

Projede 8 adet kapsamlı entegrasyon ve birim testi bulunmaktadır:

```powershell
python -m pytest backend/tests/test_api.py -v
```

Çıktı:
```
backend/tests/test_api.py::test_health_check PASSED                      [ 12%]
backend/tests/test_api.py::test_metadata_endpoint PASSED                 [ 25%]
backend/tests/test_api.py::test_metrics_endpoint PASSED                  [ 37%]
backend/tests/test_api.py::test_deals_endpoint PASSED                    [ 50%]
backend/tests/test_api.py::test_flight_prediction_standard PASSED        [ 62%]
backend/tests/test_api.py::test_flight_prediction_cabin_comparison PASSED [ 75%]
backend/tests/test_api.py::test_hotel_prediction_standard PASSED         [ 87%]
backend/tests/test_api.py::test_flight_invalid_request PASSED            [100%]
====================== 8 passed in 4.08s =======================
```

---

## 📁 Proje Dosya Yapısı

```
flight_price_predictor/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                     # FastAPI uygulaması & CORS
│   │   ├── config.py                   # Ayarlar ve dosya yolları
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   └── endpoints.py            # /predict/flight, /predict/hotel, /deals, /metadata, /metrics
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   └── prediction.py           # Pydantic v2 modelleri ve doğrulayıcılar
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── predictor.py            # Model yükleme, çıkarım ve 30 günlük eğri simülasyonu
│   │   │   └── deals_service.py        # Canlı fırsat radarı servisi
│   │   └── ml/
│   │       ├── __init__.py
│   │       ├── data_generator.py       # Gerçekçi uçuş & otel veri seti üretim motoru
│   │       ├── feature_engineering.py  # Öznitelik mühendisliği ve Pipeline (Urgency, Cyclical time)
│   │       ├── train_flight.py         # Uçuş modelleri eğitim betiği
│   │       ├── train_hotel.py          # Otel modelleri eğitim betiği
│   │       └── evaluate.py             # Model değerlendirme ve test çıktısı
│   ├── artifacts/                      # Eğitilmiş modeller ve metrikler
│   │   ├── flight_price_pipeline.joblib
│   │   ├── flight_decision_pipeline.joblib
│   │   ├── flight_metrics.json
│   │   ├── hotel_price_pipeline.joblib
│   │   ├── hotel_decision_pipeline.joblib
│   │   └── hotel_metrics.json
│   ├── requirements.txt
│   └── tests/
│       ├── __init__.py
│       └── test_api.py                 # Pytest entegrasyon testleri
├── .gitignore
└── README.md
```

---

## 📄 Lisans
Bu proje açık kaynaklıdır ve MIT lisansı ile lisanslanmıştır.
