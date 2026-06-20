"""
Forecast generation shared by the API.

Produces a 144-block (24h, 10-min) day-ahead forecast for each feeder by:
  1. loading the cleaned history + the 3 trained models,
  2. appending the target day's rows (weather filled from the dataset if the date
     is in range, else persisted from the last known day / live forecast API),
  3. building leak-free day-ahead features (lags read from history),
  4. predicting each feeder and summing to total load.

If the requested date lies inside the historical range we also return the actual
load, so the dashboard can show forecast-vs-actual (useful for the demo).
"""
from __future__ import annotations
import os, json, joblib
import numpy as np
import pandas as pd

from data_cleaning import clean, FEEDERS
from weather import enrich_cloud_cover, fetch_forecast
from features import build_features
from holidays_dhanbad import build_calendar

BASE = os.path.join(os.path.dirname(__file__), "..")
MODELS = os.path.join(BASE, "models")
RAW = os.environ.get("RAW_CSV", os.path.join(BASE, "data", "Utility_consumption.csv"))
DAY = 144
_CACHE = {}


def _load_state():
    if "df" not in _CACHE:
        df, _ = clean(RAW, verbose=False)
        df = df.set_index("Datetime")
        df = enrich_cloud_cover(df)
        meta = json.load(open(os.path.join(MODELS, "model_meta.json")))
        models = {f.split("_")[0]: joblib.load(os.path.join(MODELS, f"model_{f.split('_')[0]}.pkl"))
                  for f in FEEDERS}
        _CACHE.update(df=df, meta=meta, models=models,
                      cloud_source=df.attrs.get("cloud_source", "unknown"))
    return _CACHE["df"], _CACHE["meta"], _CACHE["models"]


def _target_day_weather(df: pd.DataFrame, day_idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Weather for the forecast day: from dataset if in-range, else live API, else persist."""
    cols = ["Temperature", "Humidity", "WindSpeed", "CloudCover"]
    if day_idx[0] in df.index:                       # in-range -> use known weather
        return df.loc[day_idx, cols]
    try:                                             # live forecast (production path)
        fc = fetch_forecast(days=2)
        fc10 = fc.reindex(pd.date_range(fc.index.min(), fc.index.max(), freq="10min")).interpolate("time")
        sub = fc10.reindex(day_idx)
        out = pd.DataFrame(index=day_idx)
        out["Temperature"] = sub["Temperature_api"].values
        out["Humidity"] = sub["Humidity_api"].values
        out["WindSpeed"] = sub["WindSpeed_api"].values
        out["CloudCover"] = sub["CloudCover"].values
        if out.notna().all().all():
            return out
    except Exception:
        pass
    last = df.iloc[-DAY:][cols].copy()               # persist last known day
    last.index = day_idx
    return last


def generate_forecast(target_date: str | None = None) -> dict:
    df, meta, models = _load_state()
    last = df.index.max()
    target = (pd.Timestamp(target_date).normalize() if target_date
              else (last.normalize() + pd.Timedelta(days=1)))
    day_idx = pd.date_range(target, periods=DAY, freq="10min")

    # assemble history + (only genuinely future) target-day rows
    wx = _target_day_weather(df, day_idx)
    wcols = ["Temperature", "Humidity", "WindSpeed", "CloudCover"]
    full = df[wcols + FEEDERS].copy()
    new_idx = day_idx[day_idx > df.index.max()]
    if len(new_idx):
        future = pd.DataFrame(index=new_idx)
        for c in wcols:
            future[c] = wx.loc[new_idx, c].values
        for f in FEEDERS:
            future[f] = np.nan
        full = pd.concat([full, future])

    out = pd.DataFrame(index=day_idx)
    for f in FEEDERS:
        X = build_features(full, f).drop(columns="__target__")
        Xday = X.reindex(day_idx)[meta["feature_cols"]]
        out[f.split("_")[0]] = models[f.split("_")[0]].predict(Xday)
    out["Total"] = out[["F1", "F2", "F3"]].sum(axis=1)

    in_range = day_idx[0] in df.index
    records = []
    for i, ts in enumerate(day_idx):
        rec = {"timestamp": ts.isoformat(), "block": i,
               "F1": round(float(out["F1"].iloc[i]), 1),
               "F2": round(float(out["F2"].iloc[i]), 1),
               "F3": round(float(out["F3"].iloc[i]), 1),
               "total": round(float(out["Total"].iloc[i]), 1)}
        if in_range:
            rec["actual_total"] = round(float(df.loc[ts, FEEDERS].sum()), 1)
        records.append(rec)

    return {"date": target.date().isoformat(), "blocks": DAY,
            "weather_in_range": bool(in_range), "forecast": records}


def weather_series(target_date: str | None = None) -> dict:
    df, _, _ = _load_state()
    last = df.index.max()
    target = (pd.Timestamp(target_date).normalize() if target_date
              else (last.normalize() + pd.Timedelta(days=1)))
    day_idx = pd.date_range(target, periods=DAY, freq="10min")
    wx = _target_day_weather(df, day_idx)
    return {"date": target.date().isoformat(),
            "series": [{"timestamp": ts.isoformat(),
                        "temperature": round(float(wx["Temperature"].iloc[i]), 2),
                        "humidity": round(float(wx["Humidity"].iloc[i]), 1),
                        "cloud_cover": round(float(wx["CloudCover"].iloc[i]), 1),
                        "wind_speed": round(float(wx["WindSpeed"].iloc[i]), 3)}
                       for i, ts in enumerate(day_idx)]}


def holidays_for(target_date: str | None = None) -> dict:
    df, _, _ = _load_state()
    last = df.index.max()
    target = (pd.Timestamp(target_date).normalize() if target_date
              else (last.normalize() + pd.Timedelta(days=1)))
    cal = build_calendar([target.year])
    is_hol = (cal["date"].dt.normalize() == target).any()
    today = cal[cal["date"].dt.normalize() == target]
    return {
        "date": target.date().isoformat(),
        "is_holiday": bool(is_hol),
        "holiday_name": (today["name"].iloc[0] if len(today) else None),
        "year_calendar": [{"date": d.date().isoformat(), "name": n, "category": c}
                          for d, n, c in zip(cal["date"], cal["name"], cal["category"])],
    }
