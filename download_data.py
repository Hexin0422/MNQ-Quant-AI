
import yfinance as yf
import pandas as pd
from pathlib import Path

# Download MNQ historical data
data = yf.download(
    "MNQ=F",
    start="2020-01-01",
    interval="1d",
    auto_adjust=False,
    multi_level_index=False
)

# Check data
if data.empty:
    raise RuntimeError("No data downloaded.")

# Clean data
data = data.sort_index()
data = data.dropna(subset=["Close"])

# Save data
Path("data/raw").mkdir(parents=True, exist_ok=True)
data.to_csv("data/raw/MNQ_daily.csv")

# Display results
print(data.head())
print(data.tail())
print("Total observations:", len(data))
print("Data downloaded successfully!")
