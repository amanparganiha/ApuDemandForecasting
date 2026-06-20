"""
Train day-ahead LightGBM models for each feeder.

Validation: rolling-origin cross-validation (TimeSeriesSplit, 5 x 14-day folds)
-> honest, multi-window metrics rather than a single optimistic/pessimistic split.
Production: final models are retrained on ALL available data and saved to /models,
together with model_meta.json (feature order + metrics) for the API to consume.
"""
import json, os, joblib, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

from data_cleaning import clean, FEEDERS
from weather import enrich_cloud_cover
from features import build_features
warnings.filterwarnings("ignore")

RAW = os.environ.get("RAW_CSV", os.path.join(os.path.dirname(__file__), "..", "data", "Utility_consumption.csv"))
MODELS = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS, exist_ok=True)
PARAMS = dict(objective="regression_l1", n_estimators=600, learning_rate=0.05,
              num_leaves=64, subsample=0.8, colsample_bytree=0.8,
              min_child_samples=40, random_state=42, n_jobs=-1, verbose=-1)


def mape(y, p):
    return float(np.mean(np.abs((y - p) / y)) * 100)


def main():
    df, clean_report = clean(RAW, verbose=False)
    df = df.set_index("Datetime")
    df = enrich_cloud_cover(df)
    cloud_src = df.attrs.get("cloud_source")
    print("cloud_source:", cloud_src)

    tscv = TimeSeriesSplit(n_splits=5, test_size=144 * 14)
    metrics, feature_cols = {}, None
    for feeder in FEEDERS:
        X = build_features(df, feeder).dropna()
        y = X.pop("__target__")
        feature_cols = list(X.columns)

        ms, es, rs = [], [], []
        for tr, te in tscv.split(X):
            m = lgb.LGBMRegressor(**PARAMS).fit(X.iloc[tr], y.iloc[tr])
            p = m.predict(X.iloc[te])
            ms.append(mape(y.iloc[te].values, p))
            es.append(mean_absolute_error(y.iloc[te], p))
            rs.append(np.sqrt(mean_squared_error(y.iloc[te], p)))

        final = lgb.LGBMRegressor(**PARAMS).fit(X, y)
        joblib.dump(final, os.path.join(MODELS, f"model_{feeder.split('_')[0]}.pkl"))

        metrics[feeder.split("_")[0]] = {
            "CV_MAPE_%": round(float(np.mean(ms)), 2),
            "CV_MAE": round(float(np.mean(es)), 0),
            "CV_RMSE": round(float(np.mean(rs)), 0),
            "fold_MAPE_%": [round(x, 1) for x in ms],
        }

    meta = {
        "feeders": FEEDERS,
        "feature_cols": feature_cols,
        "blocks_per_day": 144,
        "location": {"name": "Dhanbad, Jharkhand", "lat": 23.7957, "lon": 86.4304},
        "trained_range": f"{df.index.min().date()} to {df.index.max().date()}",
        "cloud_source": cloud_src,
        "clean_report": clean_report,
        "metrics": metrics,
    }
    json.dump(meta, open(os.path.join(MODELS, "model_meta.json"), "w"), indent=2, default=str)
    print(json.dumps(metrics, indent=2))
    print("\nSaved 3 models + model_meta.json to /models")


if __name__ == "__main__":
    main()
