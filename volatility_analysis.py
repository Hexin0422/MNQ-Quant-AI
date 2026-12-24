
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load historical data
df = pd.read_csv(
    "data/raw/MNQ_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
)

# 2. Calculate daily returns
df["Return"] = df["Close"].pct_change(fill_method=None)

# 3. Calculate annualized rolling volatility
for window in [20, 60, 252]:
    df[f"Vol_{window}"] = (
        df["Return"].rolling(window).std()
        * np.sqrt(252)
    )

# 4. Display volatility statistics
print("===== MNQ VOLATILITY ANALYSIS =====")

for window in [20, 60, 252]:
    vol = df[f"Vol_{window}"]

    print(f"\n{window}-Day Volatility:")
    print(f"Latest: {vol.iloc[-1]:.2%}")
    print(f"Average: {vol.mean():.2%}")
    print(f"Maximum: {vol.max():.2%}")
    print(f"Minimum: {vol.min():.2%}")
    print(f"Peak date: {vol.idxmax()}")

# 5. Plot volatility
plt.figure(figsize=(14, 6))

plt.plot(df.index, df["Vol_20"] * 100,
         label="20-Day Volatility", alpha=0.8)

plt.plot(df.index, df["Vol_60"] * 100,
         label="60-Day Volatility")

plt.plot(df.index, df["Vol_252"] * 100,
         label="252-Day Volatility", linewidth=2)

plt.title("MNQ Rolling Annualized Volatility")
plt.xlabel("Date")
plt.ylabel("Annualized Volatility (%)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# 6. Save chart
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

plt.savefig(
    "reports/figures/MNQ_volatility.png",
    dpi=300
)

plt.show()
