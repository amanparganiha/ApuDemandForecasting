"""
Data cleaning for APU feeder load data (Utility_consumption.csv).

The single biggest trap in this dataset: timestamps are stored in TWO different
formats that are silently mixed together.
    - day-first  : "13-01-2017 00:00"  (uses '-')
    - month-first: "1/13/2017 0:00"     (uses '/', US M/D/Y)
A naive pd.to_datetime(dayfirst=True) mangles ~60% of rows into NaT, which then
look like enormous gaps. Parsing each format on its own delimiter recovers a
complete, gap-free 10-minute series.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

FEEDERS = ["F1_132KV_PowerConsumption",
           "F2_132KV_PowerConsumption",
           "F3_132KV_PowerConsumption"]
FREQ = "10min"


def parse_mixed_datetime(s: pd.Series) -> pd.Series:
    """Parse the two intermixed datetime formats by routing on the delimiter."""
    s = s.astype(str).str.strip()
    dash = s.str.contains("-")                      # day-first  dd-mm-yyyy HH:MM
    slash = ~dash                                   # month-first m/d/yyyy H:MM
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[dash] = pd.to_datetime(s[dash], format="%d-%m-%Y %H:%M", errors="coerce")
    out[slash] = pd.to_datetime(s[slash], format="%m/%d/%Y %H:%M", errors="coerce")
    return out


def seasonal_outliers(series: pd.Series, idx: pd.DatetimeIndex, n_sigma: float = 6.0):
    """
    Robust outlier detection that respects load seasonality. Electricity load has
    a strong (weekday x time-of-day) shape, so a point is only anomalous relative
    to *the same block on the same weekday*. We compute a robust z-score using the
    median + MAD within each (dayofweek, block-of-day) group and flag points that
    sit > n_sigma robust-sigmas away. n_sigma=6 keeps this conservative: it catches
    planted spikes/dropouts without touching normal morning/evening ramps.
    """
    block = idx.hour * 6 + idx.minute // 10        # 0..143
    grp = pd.DataFrame({"v": series.values, "dow": idx.dayofweek, "blk": block})
    med = grp.groupby(["dow", "blk"])["v"].transform("median")
    mad = (grp["v"] - med).abs().groupby([grp["dow"], grp["blk"]]).transform("median")
    rz = (grp["v"] - med).abs() / (1.4826 * mad.replace(0, np.nan))
    mask = pd.Series((rz > n_sigma).fillna(False).values, index=series.index)
    cleaned = series.copy()
    cleaned[mask] = med.values[mask.values]        # replace with seasonal median
    return cleaned, mask


def clean(csv_path: str, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(csv_path)
    report = {"rows_in": len(raw)}

    # 1. Parse the mixed datetime formats
    raw["Datetime"] = parse_mixed_datetime(raw["Datetime"])
    report["unparseable_timestamps"] = int(raw["Datetime"].isna().sum())
    raw = raw.dropna(subset=["Datetime"]).sort_values("Datetime")

    # 2. Drop duplicate timestamps (keep first)
    dup = raw["Datetime"].duplicated().sum()
    report["duplicate_timestamps"] = int(dup)
    raw = raw.drop_duplicates(subset="Datetime", keep="first")

    # 3. Reindex onto a complete 10-minute grid -> exposes any true gaps
    full_idx = pd.date_range(raw["Datetime"].min(), raw["Datetime"].max(), freq=FREQ)
    df = raw.set_index("Datetime").reindex(full_idx)
    df.index.name = "Datetime"
    report["grid_blocks"] = len(full_idx)
    report["missing_blocks"] = int(df[FEEDERS[0]].isna().sum())

    # 4. Physical sanity: load can't be negative or zero -> mark as missing
    for c in FEEDERS:
        bad = (df[c] <= 0)
        df.loc[bad, c] = np.nan
        report[f"{c}_nonpositive"] = int(bad.sum())

    # 5. Outlier removal per feeder (seasonal robust-z), then count
    report["outliers"] = {}
    for c in FEEDERS:
        df[c], mask = seasonal_outliers(df[c], df.index)
        report["outliers"][c] = int(mask.sum())

    # 6. Fill gaps: time-interpolate short runs, then ffill/bfill any edges
    df[FEEDERS] = df[FEEDERS].interpolate(method="time", limit=36)  # up to 6h
    df[FEEDERS] = df[FEEDERS].ffill().bfill()
    # weather columns already present in source — interpolate too
    for c in ["Temperature", "Humidity", "WindSpeed"]:
        if c in df.columns:
            df[c] = df[c].interpolate(method="time").ffill().bfill()

    df["TotalLoad"] = df[FEEDERS].sum(axis=1)
    report["rows_out"] = len(df)
    if verbose:
        import json
        print(json.dumps(report, indent=2, default=str))
    return df.reset_index(), report


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads/Utility_consumption.csv"
    df, rep = clean(path)
    out = "/home/claude/apu_forecast/data/cleaned_load.parquet"
    df.to_parquet(out)
    print("Saved:", out, df.shape)
