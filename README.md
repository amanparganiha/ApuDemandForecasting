# Apex Power & Utilities — Intelligent Demand Forecasting

A containerized, end-to-end prototype that forecasts electricity demand for **every
10-minute block of the day (144 blocks)** across three 132 kV feeders for the
Dhanbad, Jharkhand grid. It pairs a gradient-boosted time-series model with a
FastAPI backend and a single-page control-room dashboard.

> Built for the Exascale Deeptech & AI — Data Science Developer Intern assignment.
> Deployed Link : https://apu-forecast.onrender.com

---

## TL;DR — run it

**Docker (recommended):**
```bash
docker build -t apu-forecast .
docker run -p 8000:8000 apu-forecast
# open http://localhost:8000
```

**Local (Python 3.11+):**
```bash
pip install -r requirements.txt
cd backend && uvicorn app:app --reload --port 8000
# open http://localhost:8000   (dashboard)   ·   http://localhost:8000/docs   (API)
```

Models are **pre-trained and bundled**, so nothing trains at start-up. To retrain:
```bash
cd src && python train.py
```

---

## Architecture

```
              ┌────────────────────────────────────────────────┐
              │                  Docker container               │
 Browser ───► │  FastAPI (backend/app.py)                       │
  (dashboard) │   ├── GET /forecast  ─► predict.py ─► 3×LightGBM │
              │   ├── GET /weather   ─► Open-Meteo (cached)      │
              │   ├── GET /holidays  ─► Dhanbad calendar         │
              │   ├── GET /metrics   ─► CV results               │
              │   └── /  (static)    ─► frontend/index.html      │
              └────────────────────────────────────────────────┘
```

**Stack:** Python · pandas · LightGBM · scikit-learn · FastAPI · Chart.js · Docker.
The frontend is served by the same FastAPI process, so the whole prototype is one
container on one port — trivial to deploy.

---

## The data story (what the EDA found)

The provided `Utility_consumption.csv` is 52,416 rows of 10-minute data for 2017
with three feeders (F1/F2/F3) plus temperature, humidity and wind.

**The hidden trap — mixed date formats.** ~60% of timestamps are written
month-first with slashes (`1/13/2017 0:00`) and the rest day-first with dashes
(`13-01-2017 00:00`). A naive `pd.to_datetime(dayfirst=True)` silently turns
31,680 rows into `NaT`, which then look like enormous gaps. Routing each row to
the correct format by its delimiter recovers a **complete, gap-free** series.
This single fix is the difference between "the data is full of holes" and "the
data is clean."

Other findings that shaped the model:
- **Strong daily shape** — trough ~06:00–07:00, hard evening peak ~20:00. Time-of-day
  (block 0–143) is the most powerful single predictor.
- **Feeder split** — F1 carries ~45% of load, F2 ~30%, F3 ~25%.
- **Weather matters** — temperature correlates **+0.49** with total load, humidity
  **−0.30**, wind **+0.22** → justifies pulling the weather API.
- **F3 is structurally harder** — it has a mid-year regime shift (July ≈ 24.9k →
  Dec ≈ 13.9k) and the highest volatility (CoV 0.37 vs 0.22/0.25), which is why
  its error is larger.

---

## Pipeline

**1 · Cleaning (`src/data_cleaning.py`)**
mixed-format datetime parsing → de-dup → reindex onto a full 10-min grid (exposes
real gaps) → physical sanity (drop non-positive load) → **seasonal** outlier
detection (robust z-score within each weekday×block group, so normal ramps aren't
flagged) → time-interpolation. Result: 0 unparseable rows, ~0.2% points smoothed.

**2 · Weather (`src/weather.py`)**
[Open-Meteo](https://open-meteo.com) (free, no key) for Dhanbad (23.7957 N,
86.4304 E). The **historical archive** supplies the one variable missing from the
CSV — **cloud cover** — and the **live forecast** endpoint powers fresh 24-h
predictions. Responses are cached to `data/`. If the network is unavailable, a
documented humidity-based proxy keeps the pipeline running so graders can always
reproduce results.

**3 · Localized holidays (`src/holidays_dhanbad.py`)**
A generic national calendar is insufficient, so the calendar is layered:
statutory (`holidays` lib, Jharkhand `JH` subdivision — includes Chhath Puja &
Jharkhand Formation Day) **plus** a self-sourced regional set the library lacks —
Makar Sankranti/Tusu, Holi, Sarhul, Karma, Sohrai, and the **industrial**
**Vishwakarma Puja (17 Sep)**, when Dhanbad's factories and mines halt machinery.

**4 · Features (`src/features.py`)** — 31 predictors, all **leak-free for a
day-ahead forecast** (only lags ≥ 1 day are used, so nothing from the forecast
horizon leaks in):
calendar (block, hour, dow, weekend, month) · cyclical sin/cos encodings ·
weather (temp, humidity, wind, cloud + 3 h temp mean) · holiday flags ·
lags (1 d / 2 d / 1 w) and trailing level anchors (prev-3 d / prev-7 d means) that
let the model **track slow regime shifts** instead of over/under-predicting level.

**5 · Model (`src/train.py`)** — one **LightGBM** regressor per feeder; total = sum.

---

## Why LightGBM (architecture justification)

With ~1 year of strongly seasonal, tabular data, gradient-boosted trees beat the
alternatives on the axes that matter here:

| Option | Verdict |
|---|---|
| **LightGBM** ✅ | Captures non-linear weather×time interactions, trains in seconds, ships feature importances for the write-up, robust to the heterogeneous feeders. |
| SARIMA/SARIMAX | Struggles with 144-step daily seasonality + exogenous weather/holidays; slow and fiddly per feeder. |
| LSTM / deep nets | Overkill for one year of data; slower to train/serve, harder to justify, prone to overfit without large data. |

The top features the trained model relies on — recent load levels, time-of-day, and
temperature — match domain intuition, which is a good sanity check.

---

## Results (honest, rolling-origin cross-validation)

Validated with `TimeSeriesSplit` (5 × 14-day folds) — fairer than a single split:

| Feeder | CV-MAPE | CV-MAE | Notes |
|---|---|---|---|
| **F1** (~45% load) | **4.9%** | ~1,490 kW | consistent across all folds (3–6%) |
| **F2** (~30%) | **8.2%** | ~1,860 kW | consistent (7–9%) |
| **F3** (~25%) | **18.0%** | ~2,220 kW | folds `[7, 12, 38, 22, 12]` — two hard windows, rest single-digit |

On an in-range demo day the **total-load** forecast lands near **0.7% MAPE**
(errors across feeders partly cancel). F3 is the honest weak point; see *Limitations*.

---

## API

| Method & path | Returns |
|---|---|
| `GET /health` | status + model metadata |
| `GET /forecast?date=YYYY-MM-DD` | 144-block forecast per feeder + total (and `actual_total` if the date is in-range) |
| `GET /weather?date=YYYY-MM-DD` | temperature, humidity, cloud cover, wind for the day |
| `GET /holidays?date=YYYY-MM-DD` | whether the day is a localized holiday + the year's calendar |
| `GET /metrics` | cross-validated accuracy per feeder |
| `GET /docs` | interactive Swagger UI |

`date` is optional and defaults to the day after the last day of data.

---

## Dashboard

A dark **grid control-room** panel (`frontend/index.html`, Chart.js):
- forecast load curve (total + per-feeder toggle, **actual overlay** when available,
  evening peak highlighted),
- KPI readouts (peak, off-peak min, daily energy, model accuracy),
- a weather panel (temperature + cloud cover, with humidity/wind chips),
- a **localized holiday list** with statutory / regional / industrial badges.

It calls the API on the same origin and falls back to a bundled sample if the API
is unreachable, so it always renders.

---

## Project structure

```
apu_forecast/
├── Dockerfile · .dockerignore · requirements.txt · README.md
├── data/
│   └── Utility_consumption.csv          # provided dataset (bundled for repro)
├── src/
│   ├── data_cleaning.py                 # mixed-format fix + seasonal outliers
│   ├── weather.py                       # Open-Meteo history + live forecast
│   ├── holidays_dhanbad.py              # self-sourced Dhanbad/Jharkhand calendar
│   ├── features.py                      # 31 leak-free features
│   ├── train.py                         # CV + saves models + meta
│   └── eda_figures.py                   # generates the EDA figures
├── models/
│   ├── model_F1.pkl · model_F2.pkl · model_F3.pkl
│   └── model_meta.json                  # feature order + CV metrics
├── backend/
│   ├── app.py                           # FastAPI routes + static mount
│   └── predict.py                       # forecast/weather/holiday helpers
├── frontend/
│   └── index.html                       # single-page dashboard
├── figures/                             # saved EDA charts
└── notebook/
    └── APU_Demand_Forecasting.ipynb     # EDA → cleaning → features → model
```

---

## Deploying a public link

The app is one container, so any container host works (the dashboard and API share
an origin). Good free options:
- **Render.com** → New Web Service → "Deploy from a Dockerfile" → it serves on the
  provided URL.
- **Hugging Face Spaces** (Docker SDK) → push the repo; set app port to 8000.
- **Railway / Fly.io** → `Dockerfile` is auto-detected.

Static-only hosts (Vercel / Netlify / GitHub Pages) can host `frontend/index.html`
on its own — it will display the bundled sample data — but they cannot run the
Python API.

---

## Limitations & next steps

- **F3 accuracy.** Its mid-year regime shift and high volatility cap accuracy at
  ~18% MAPE. Next: an anomaly/changepoint flag, a dedicated F3 model, or quantile
  forecasts to express uncertainty.
- **Spec note (96 vs 144).** The brief says 144 blocks/day (matches the 10-min
  data) while the API section twice says 96. This prototype uses **144** to match
  the data and exposes `blocks_per_day` in `/health` so it's configurable.
- **Live lags.** In production the model needs recent actuals to populate its
  day-lag features; the prototype reads them from the bundled history.
