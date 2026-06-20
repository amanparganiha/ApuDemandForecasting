"""
Localized holiday calendar for Dhanbad, Jharkhand.

The brief stresses that a generic NATIONAL calendar is insufficient and that
local festive + industrial holidays must be self-sourced. We therefore build the
calendar in two layers:

  1. Statutory layer  -> holidays.India(subdiv="JH"): national + Jharkhand
     gazetted holidays (already includes Chhath Puja, Jharkhand Formation Day).
  2. Regional layer   -> a hand-curated set of festivals that drive demand in the
     Dhanbad coal-belt but are NOT in the statutory list:
       - Makar Sankranti / Tusu Parab (harvest, mid-Jan)
       - Holi  (major north-India festival; surprisingly absent from the lib)
       - Sarhul (Jharkhand tribal new-year, spring)
       - Karma Puja (tribal festival, monsoon)
       - Sohrai (cattle/harvest festival, around Diwali)
       - Vishwakarma Puja (17 Sep) -> INDUSTRIAL holiday: factories, workshops and
         mines in Dhanbad halt machinery for puja. Highly relevant to an industrial
         feeder load profile.

Movable tribal-festival dates are approximate regional observances (lunisolar);
they are flagged as such and are still far more informative than no local data.
"""
from __future__ import annotations
import pandas as pd
import holidays as _holidays

# Regional / industrial festivals NOT reliably covered by the statutory calendar.
# date -> (name, category)
REGIONAL = {
    # ---- 2017 (training year) ----
    "2017-01-14": ("Makar Sankranti / Tusu Parab", "regional"),
    "2017-03-13": ("Holi", "regional"),
    "2017-03-30": ("Sarhul (approx)", "regional"),
    "2017-04-04": ("Ram Navami", "regional"),
    "2017-09-01": ("Karma Puja (approx)", "regional"),
    "2017-09-17": ("Vishwakarma Puja", "industrial"),
    "2017-10-18": ("Sohrai (approx)", "regional"),
    # ---- 2026 (forecast year) ----
    "2026-01-14": ("Makar Sankranti / Tusu Parab", "regional"),
    "2026-03-04": ("Holi", "regional"),
    "2026-03-21": ("Sarhul (approx)", "regional"),
    "2026-03-26": ("Ram Navami (approx)", "regional"),
    "2026-09-17": ("Vishwakarma Puja", "industrial"),
    "2026-09-22": ("Karma Puja (approx)", "regional"),
    "2026-11-08": ("Sohrai (approx)", "regional"),
}


def build_calendar(years) -> pd.DataFrame:
    """Return a tidy DataFrame: date | name | category for the given year(s)."""
    if isinstance(years, int):
        years = [years]
    rows = []
    jh = _holidays.India(subdiv="JH", years=years)
    for d, name in jh.items():
        rows.append({"date": pd.Timestamp(d), "name": name, "category": "statutory"})
    for ds, (name, cat) in REGIONAL.items():
        d = pd.Timestamp(ds)
        if d.year in years:
            rows.append({"date": d, "name": name, "category": cat})
    cal = (pd.DataFrame(rows)
           .drop_duplicates("date")
           .sort_values("date")
           .reset_index(drop=True))
    return cal


def holiday_features(index: pd.DatetimeIndex, years=None) -> pd.DataFrame:
    """
    Build holiday features aligned to a datetime index:
      is_holiday, is_holiday_eve, is_holiday_next, is_industrial_holiday
    """
    if years is None:
        years = sorted(index.year.unique().tolist())
    cal = build_calendar(years)
    hol_dates = set(cal["date"].dt.normalize())
    ind_dates = set(cal.loc[cal.category == "industrial", "date"].dt.normalize())

    day = index.normalize()
    feat = pd.DataFrame(index=index)
    feat["is_holiday"] = day.isin(hol_dates).astype(int)
    feat["is_holiday_eve"] = (day + pd.Timedelta(days=1)).isin(hol_dates).astype(int)
    feat["is_holiday_next"] = (day - pd.Timedelta(days=1)).isin(hol_dates).astype(int)
    feat["is_industrial_holiday"] = day.isin(ind_dates).astype(int)
    return feat


if __name__ == "__main__":
    cal = build_calendar([2017, 2026])
    print(cal.to_string())
    print("\nTotal:", len(cal), "| industrial:", (cal.category == "industrial").sum())
