"""
Feature engineering for day-ahead (24h / 144-block) feeder load forecasting.

Design rule: every feature must be KNOWN at forecast-issue time. We issue a
forecast for the next 24h, so we may only use lags >= 144 blocks (>= 1 day old)
plus calendar/weather/holiday signals. Using lag_1 (10 min ago) would leak, so
the smallest lag is lag_144 (same block yesterday). This makes a clean "direct"
multi-step model that needs no recursion at inference.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from holidays_dhanbad import holiday_features

FEEDERS = ["F1_132KV_PowerConsumption", "F2_132KV_PowerConsumption", "F3_132KV_PowerConsumption"]
DAY = 144          # blocks per day
WEEK = 144 * 7


def _cyc(values, period):
    rad = 2 * np.pi * values / period
    return np.sin(rad), np.cos(rad)


def build_features(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """df is indexed by Datetime (10-min grid) and has weather + feeder cols."""
    idx = df.index
    X = pd.DataFrame(index=idx)

    # --- calendar ---
    block = idx.hour * 6 + idx.minute // 10
    X["block_of_day"] = block
    X["hour"] = idx.hour
    X["dayofweek"] = idx.dayofweek
    X["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    X["month"] = idx.month
    X["dayofyear"] = idx.dayofyear

    # --- cyclical encodings (so 23:50 is "next to" 00:00) ---
    X["block_sin"], X["block_cos"] = _cyc(block, DAY)
    X["dow_sin"], X["dow_cos"] = _cyc(idx.dayofweek.values, 7)
    X["month_sin"], X["month_cos"] = _cyc(idx.month.values, 12)
    X["doy_sin"], X["doy_cos"] = _cyc(idx.dayofyear.values, 365)

    # --- weather (contemporaneous; at inference comes from the forecast API) ---
    for w in ["Temperature", "Humidity", "WindSpeed", "CloudCover"]:
        if w in df.columns:
            X[w] = df[w].values
    if "Temperature" in df:
        X["temp_roll3h"] = df["Temperature"].rolling(18, min_periods=1).mean().values

    # --- holidays ---
    X = X.join(holiday_features(idx))

    # --- lags (>= 1 day, leak-free for day-ahead) ---
    s = df[target]
    X["lag_1d"] = s.shift(DAY).values
    X["lag_2d"] = s.shift(2 * DAY).values
    X["lag_1w"] = s.shift(WEEK).values
    # yesterday's same-block neighbourhood & daily level (all shifted >= 1 day)
    X["lag_1d_roll3h"] = s.shift(DAY).rolling(18, min_periods=1).mean().values
    X["prev_day_mean"] = s.shift(DAY).rolling(DAY, min_periods=1).mean().values
    # trailing multi-day level anchors (shifted >= 1 day) so the model TRACKS
    # slow trends/regime shifts instead of over/under-predicting the level.
    X["prev_3d_mean"] = s.shift(DAY).rolling(3 * DAY, min_periods=1).mean().values
    X["prev_7d_mean"] = s.shift(DAY).rolling(WEEK, min_periods=1).mean().values
    # same block, averaged over the previous 3 days (robust daily-shape anchor)
    X["same_block_3d"] = (s.shift(DAY) + s.shift(2 * DAY) + s.shift(3 * DAY)).values / 3.0

    X["__target__"] = s.values
    return X


def make_xy(df: pd.DataFrame, target: str):
    X = build_features(df, target).dropna()
    y = X.pop("__target__")
    return X, y


FEATURE_COLS = None  # set after first build, for the API to reproduce ordering
