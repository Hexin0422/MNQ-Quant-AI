
import pandas as pd
import numpy as np
from pathlib import Path

# 1. Load historical data
df = pd.read_csv(
    "data/raw/MNQ_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

macro = pd.read_csv(
    "data/raw/macro_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

# 2. MNQ return features
df["Return_1D"] = df["Close"].pct_change(
    fill_method=None
)

df["Return_5D"] = df["Close"].pct_change(
    5, fill_method=None
)

df["Return_20D"] = df["Close"].pct_change(
    20, fill_method=None
)

# 3. Z-score
mean = df["Close"].rolling(20).mean()
std = df["Close"].rolling(20).std()

df["Z_Score"] = (
    (df["Close"] - mean)
    / std.replace(0, np.nan)
)

# 4. Historical volatility
df["Volatility_20D"] = (
    df["Return_1D"].rolling(20).std()
    * np.sqrt(252)
)

# 5. Moving average ratio
ma20 = df["Close"].rolling(20).mean()
ma50 = df["Close"].rolling(50).mean()

df["MA_Ratio"] = ma20 / ma50 - 1

# 6. Relative trading volume
df["Volume_Ratio"] = (
    df["Volume"]
    / df["Volume"].rolling(20).mean().replace(0, np.nan)
)

# 7. Calculate external market features
vix = macro["VIX"].dropna()
tnx = macro["TNX"].dropna()
dxy = macro["DXY"].dropna()

vix_features = pd.DataFrame({
    "VIX_Level": vix,
    "VIX_Change": vix.pct_change(fill_method=None)
}).dropna()

tnx_features = pd.DataFrame({
    "TNX_Level": tnx,
    "TNX_Change": tnx.diff()
}).dropna()

dxy_features = pd.DataFrame({
    "DXY_Return": dxy.pct_change(fill_method=None)
}).dropna()

# 8. Align external data conservatively
for external in [
    vix_features,
    tnx_features,
    dxy_features
]:
    df = pd.merge_asof(
        df,
        external,
        left_index=True,
        right_index=True,
        direction="backward",
        allow_exact_matches=False,
        tolerance=pd.Timedelta(days=7)
    )

# 9. Define future trading return
df["Target"] = (
    df["Open"].shift(-2)
    / df["Open"].shift(-1) - 1
)

# 10. Record execution dates
dates = df.index.to_series()

df["Entry_Date"] = dates.shift(-1)
df["Exit_Date"] = dates.shift(-2)

# 11. Select model features
features = [
    "Return_1D",
    "Return_5D",
    "Return_20D",
    "Z_Score",
    "Volatility_20D",
    "MA_Ratio",
    "Volume_Ratio",
    "VIX_Level",
    "VIX_Change",
    "TNX_Level",
    "TNX_Change",
    "DXY_Return"
]

dataset = df[
    features + [
        "Target",
        "Entry_Date",
        "Exit_Date"
    ]
].copy()

# 12. Remove invalid observations
dataset = dataset.replace(
    [np.inf, -np.inf], np.nan
)

dataset = dataset.dropna()

# 13. Save processed dataset
Path("data/processed").mkdir(
    parents=True, exist_ok=True
)

dataset.to_csv(
    "data/processed/MNQ_features.csv"
)

# 14. Print feature report
print("===== FEATURE ENGINEERING REPORT =====")

print("Original observations:", len(df))
print("Valid observations:", len(dataset))
print("Removed observations:", len(df) - len(dataset))
print("Number of features:", len(features))
print("Start:", dataset.index.min())
print("End:", dataset.index.max())

print("\n===== FEATURE STATISTICS =====")
print(dataset[features].describe().round(4))

print("\n===== FEATURE-TARGET CORRELATION =====")

correlations = (
    dataset[features + ["Target"]]
    .corr()["Target"]
    .drop("Target")
    .sort_values(ascending=False)
)

print(correlations.round(4))

print("\nFeature engineering completed.")
