"""
Main FastAPI Application Entrypoint.
Smart Flight & Hotel Price Predictor (Akıllı Uçuş ve Otel Fiyat Tahminleyicisi).
"""

import sys
from pathlib import Path

# Add backend directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.config import settings
from app.api.endpoints import router as api_router

app = FastAPI(
    title="Smart Flight & Hotel Price Predictor API",
    description="""
# ✈️🏨 Akıllı Uçuş ve Otel Fiyat Tahminleyicisi API

Bu API, seyahat verilerini ve makine öğrenmesi modellerini kullanarak kullanıcılara:
- **Uçuş & Otel Fiyat Tahmini:** Seyahat tarihi, rota, havayolu ve otel sınıfına göre beklenen fiyat.
- **30 Günlük Dinamik Fiyat Eğrisi:** Fiyatın gelecek günlerde nasıl değişeceğinin simülasyonu ve Altın Rezervasyon Penceresi.
- **Akıllı Karar Desteği:** "HEMEN AL (Buy Now)" veya "BEKLE (Wait)" tavsiyesi, güven skoru ve beklenen değişim yüzdesi.
- **Faktör Ayrıştırması:** Fiyatı artıran/azaltan etkenler (sezon, son dakika, hafta sonu vb.).
- **Fırsat Radarı:** Piyasa ortalamasının altında olan anlık uçuş ve otel fırsatları.
    """,
    version=settings.VERSION,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Router
app.include_router(api_router, prefix=settings.API_V1_STR, tags=["Travel Price Prediction & Deals"])


@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
