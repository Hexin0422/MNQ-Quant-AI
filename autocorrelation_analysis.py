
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

# 2. Calculate returns
returns = df["Close"].pct_change(fill_method=None).dropna()
squared_returns = returns ** 2

# 3. Calculate autocorrelation
lags = range(1, 31)

acf = [returns.autocorr(lag=i) for i in lags]

acf_squared = [
    squared_returns.autocorr(lag=i)
    for i in lags
]

# 4. Approximate confidence bounds
conf = 1.96 / np.sqrt(len(returns))

# 5. Print results
print("===== AUTOCORRELATION ANALYSIS =====")

for lag in [1, 2, 3, 5, 10, 20, 30]:
    print(
        f"Lag {lag}: "
        f"Return ACF = {acf[lag-1]:.4f}, "
        f"Squared Return ACF = {acf_squared[lag-1]:.4f}"
    )

print(f"\nApproximate confidence bounds: +/-{conf:.4f}")

# 6. Plot autocorrelation
fig, axes = plt.subplots(2, 1, figsize=(12, 8))

for ax, values, title in [
    (axes[0], acf, "MNQ Return Autocorrelation"),
    (axes[1], acf_squared, "MNQ Squared Return Autocorrelation")
]:
    ax.bar(lags, values, color="royalblue")
    ax.axhline(0, color="black")
    ax.axhline(conf, color="red", linestyle="--")
    ax.axhline(-conf, color="red", linestyle="--")
    ax.set_title(title)
    ax.set_xlabel("Lag (Trading Days)")
    ax.set_ylabel("Autocorrelation")
    ax.grid(alpha=0.2)

plt.tight_layout()

# 7. Save chart
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

plt.savefig(
    "reports/figures/MNQ_autocorrelation.png",
    dpi=300
)

plt.show()
