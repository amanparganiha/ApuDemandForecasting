"""
APU Demand Forecasting API.

Endpoints
  GET /health                      -> liveness + model metadata
  GET /forecast?date=YYYY-MM-DD    -> 144-block day-ahead forecast (per feeder + total)
  GET /weather?date=YYYY-MM-DD     -> temperature, humidity, cloud cover, wind for the day
  GET /holidays?date=YYYY-MM-DD    -> localized Dhanbad holiday info + year calendar
  GET /metrics                     -> cross-validated model accuracy

`date` is optional; it defaults to the day after the last day of available data.
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import predict as P

FRONTEND = os.path.join(os.path.dirname(__file__), "..", "frontend")
app = FastAPI(title="APU Demand Forecasting API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    _, meta, _ = P._load_state()
    return {"status": "ok", "trained_range": meta["trained_range"],
            "location": meta["location"], "blocks_per_day": meta["blocks_per_day"],
            "cloud_source": P._CACHE.get("cloud_source", meta.get("cloud_source"))}


@app.get("/forecast")
def forecast(date: str | None = Query(None, description="YYYY-MM-DD; default = next day")):
    return P.generate_forecast(date)


@app.get("/weather")
def weather(date: str | None = Query(None)):
    return P.weather_series(date)


@app.get("/holidays")
def holidays(date: str | None = Query(None)):
    return P.holidays_for(date)


@app.get("/metrics")
def metrics():
    _, meta, _ = P._load_state()
    return {"metrics": meta["metrics"], "validation": "rolling-origin CV (5 x 14-day folds)"}


@app.get("/api")
def api_root():
    return {"service": "APU Demand Forecasting API",
            "endpoints": ["/health", "/forecast", "/weather", "/holidays", "/metrics", "/docs"]}


# Serve the dashboard (index.html) and any static assets at the root.
# Mounted LAST so the explicit API routes above take precedence.
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="dashboard")
