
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

# 2. Calculate daily returns
df["Return"] = df["Close"].pct_change()

df["Log_Return"] = np.log(
    df["Close"] / df["Close"].shift(1)
)

returns = df["Return"].dropna()

# 3. Descriptive statistics
print("===== MNQ RETURN STATISTICS =====")
print("Observations:", len(returns))
print(f"Mean: {returns.mean():.6%}")
print(f"Median: {returns.median():.6%}")
print(f"Variance: {returns.var():.8f}")
print(f"Standard deviation: {returns.std():.4%}")
print(f"Maximum: {returns.max():.4%}")
print(f"Minimum: {returns.min():.4%}")
print(f"Skewness: {returns.skew():.4f}")
print(f"Excess kurtosis: {returns.kurt():.4f}")

# 4. Create output folder
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

# 5. Plot daily returns
plt.figure(figsize=(14, 5))
plt.plot(returns.index, returns * 100,
         color="royalblue", linewidth=0.7)

plt.axhline(0, color="black", linewidth=0.8)
plt.title("MNQ Daily Returns")
plt.xlabel("Date")
plt.ylabel("Daily Return (%)")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_daily_returns.png",
    dpi=300
)

plt.show()
