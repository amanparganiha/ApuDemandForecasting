"""Generate the core EDA figures for the notebook / README."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from data_cleaning import clean, parse_mixed_datetime, FEEDERS

RAW = "/mnt/user-data/uploads/Utility_consumption.csv"
FIG = "/home/claude/apu_forecast/figures"
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .3,
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
C = ["#2563eb", "#16a34a", "#ea580c"]

# ---- Fig 0: the datetime trap (naive vs correct) ----
raw = pd.read_csv(RAW)
naive = pd.to_datetime(raw["Datetime"], dayfirst=True, errors="coerce")
correct = parse_mixed_datetime(raw["Datetime"])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
for a, series, t in [(ax[0], naive, "Naive parse (dayfirst=True)"),
                     (ax[1], correct, "Format-aware parse")]:
    ok = series.notna()
    a.bar(["parsed", "lost as NaT"], [ok.sum(), (~ok).sum()], color=["#16a34a", "#dc2626"])
    a.set_title(f"{t}\n{(~ok).sum():,} rows lost", fontsize=10)
    a.set_ylim(0, len(raw) * 1.05)
fig.suptitle("The hidden trap: mixed date formats", fontweight="bold")
fig.tight_layout(); fig.savefig(f"{FIG}/00_datetime_trap.png", bbox_inches="tight"); plt.close()

df, _ = clean(RAW, verbose=False)
df = df.set_index("Datetime")
df["block"] = df.index.hour * 6 + df.index.minute // 10
df["dow"] = df.index.dayofweek
df["month"] = df.index.month
df["weekend"] = df["dow"] >= 5

# ---- Fig 1: average daily load profile (144 blocks) ----
fig, ax = plt.subplots(figsize=(10, 4))
hours = np.arange(144) / 6
for c, col in zip(FEEDERS, C):
    prof = df.groupby("block")[c].mean()
    ax.plot(hours, prof.values, label=c.split("_")[0], color=col, lw=2)
ax.set_xlabel("Hour of day"); ax.set_ylabel("Mean load (kW)")
ax.set_xticks(range(0, 25, 2)); ax.set_xlim(0, 24)
ax.set_title("Average daily load profile per feeder (144 ten-minute blocks)", fontweight="bold")
ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/01_daily_profile.png", bbox_inches="tight"); plt.close()

# ---- Fig 2: weekday vs weekend ----
fig, ax = plt.subplots(figsize=(10, 4))
for label, sub, ls in [("Weekday", df[~df.weekend], "-"), ("Weekend", df[df.weekend], "--")]:
    prof = sub.groupby("block")["TotalLoad"].mean()
    ax.plot(hours, prof.values, ls, lw=2, label=label)
ax.set_xlabel("Hour of day"); ax.set_ylabel("Mean total load (kW)")
ax.set_xticks(range(0, 25, 2)); ax.set_xlim(0, 24)
ax.set_title("Weekday vs weekend demand shape", fontweight="bold")
ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/02_weekday_weekend.png", bbox_inches="tight"); plt.close()

# ---- Fig 3: monthly/seasonal totals ----
fig, ax = plt.subplots(figsize=(10, 4))
monthly = df.groupby("month")["TotalLoad"].mean()
ax.bar(monthly.index, monthly.values, color="#2563eb")
ax.set_xlabel("Month"); ax.set_ylabel("Mean total load (kW)")
ax.set_xticks(range(1, 13))
ax.set_title("Seasonality: mean total load by month (2017)", fontweight="bold")
fig.tight_layout(); fig.savefig(f"{FIG}/03_seasonality.png", bbox_inches="tight"); plt.close()

# ---- Fig 4: weather correlation ----
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
for a, w in zip(ax, ["Temperature", "Humidity", "WindSpeed"]):
    samp = df.sample(4000, random_state=1)
    a.scatter(samp[w], samp["TotalLoad"], s=4, alpha=.25, color="#2563eb")
    r = df[w].corr(df["TotalLoad"])
    a.set_title(f"{w}  (r = {r:+.2f})"); a.set_xlabel(w)
ax[0].set_ylabel("Total load (kW)")
fig.suptitle("Load vs weather", fontweight="bold")
fig.tight_layout(); fig.savefig(f"{FIG}/04_weather_corr.png", bbox_inches="tight"); plt.close()

# correlation summary to stdout
print("Pearson r with TotalLoad:")
for w in ["Temperature", "Humidity", "WindSpeed"]:
    print(f"  {w:12s} {df[w].corr(df['TotalLoad']):+.3f}")
print("\nFeeder share of total load:")
for c in FEEDERS:
    print(f"  {c.split('_')[0]}: {df[c].sum()/df['TotalLoad'].sum()*100:4.1f}%")
print("\nFigures saved to", FIG)
