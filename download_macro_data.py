
import pandas as pd
import yfinance as yf
from pathlib import Path

# 1. Define external market factors
tickers = {
    "VIX": "^VIX",
    "TNX": "^TNX",
    "DXY": "DX-Y.NYB"
}

# 2. Match the MNQ research period
mnq = pd.read_csv(
    "data/raw/MNQ_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
)

end_date = (
    mnq.index.max() + pd.Timedelta(days=1)
).strftime("%Y-%m-%d")

# 3. Download historical data
series = {}

for name, ticker in tickers.items():

    print(f"\nDownloading {name}...")

    data = yf.download(
        ticker,
        start="2019-10-01",
        end=end_date,
        interval="1d",
        auto_adjust=False,
        multi_level_index=False
    )

    if data.empty:
        raise RuntimeError(f"No data for {name}")

    series[name] = data["Close"].dropna()

    print("Observations:", len(series[name]))
    print("Start:", series[name].index.min())
    print("End:", series[name].index.max())

# 4. Combine external factors
macro = pd.concat(series, axis=1).sort_index()
macro.index.name = "Date"

# 5. Check missing values
print("\n===== MACRO DATA REPORT =====")
print(macro.tail(10))

print("\nMissing values:")
print(macro.isna().sum())

print("\nDescriptive statistics:")
print(macro.describe().round(4))

# 6. Save data
Path("data/raw").mkdir(
    parents=True, exist_ok=True
)

macro.to_csv("data/raw/macro_daily.csv")

print("\nMacro data downloaded successfully!")
