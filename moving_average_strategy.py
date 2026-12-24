import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load data
df = pd.read_csv(
    "data/raw/MNQ_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
)

# 2. Calculate moving averages
df["MA_20"] = df["Close"].rolling(20).mean()
df["MA_50"] = df["Close"].rolling(50).mean()

# 3. Generate trading signal
df["Signal"] = 0
df.loc[df["MA_20"] > df["MA_50"], "Signal"] = 1
df.loc[df["MA_20"] < df["MA_50"], "Signal"] = -1

# 4. Calculate returns
df["Return"] = df["Close"].pct_change(fill_method=None)

# 5. Strategy return
df["Strategy_Return"] = df["Signal"].shift(1) * df["Return"]

# 6. Cumulative returns
df["Cumulative_Market"] = (1 + df["Return"]).cumprod()
df["Cumulative_Strategy"] = (1 + df["Strategy_Return"]).cumprod()

# 7. Print basic results
print("===== DUAL MOVING AVERAGE STRATEGY =====")
print("Total observations:", len(df))
print("Long signals:", (df["Signal"] == 1).sum())
print("Short signals:", (df["Signal"] == -1).sum())

strategy_total_return = df["Cumulative_Strategy"].iloc[-1] - 1
market_total_return = df["Cumulative_Market"].iloc[-1] - 1

print(f"Market total return: {market_total_return:.2%}")
print(f"Strategy total return: {strategy_total_return:.2%}")

# 8. Plot moving averages
Path("reports/figures").mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(14, 6))
plt.plot(df.index, df["Close"], label="MNQ Close", linewidth=1)
plt.plot(df.index, df["MA_20"], label="MA 20", linewidth=1.2)
plt.plot(df.index, df["MA_50"], label="MA 50", linewidth=1.2)

plt.title("MNQ Dual Moving Average Strategy")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reports/figures/MNQ_MA_strategy.png", dpi=300)
plt.show()

# 9. Plot cumulative returns
plt.figure(figsize=(14, 6))
plt.plot(df.index, df["Cumulative_Market"], label="Buy and Hold")
plt.plot(df.index, df["Cumulative_Strategy"], label="MA Strategy")

plt.title("Cumulative Returns: Market vs Strategy")
plt.xlabel("Date")
plt.ylabel("Growth of $1")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reports/figures/MNQ_strategy_vs_market.png", dpi=300)
plt.show()