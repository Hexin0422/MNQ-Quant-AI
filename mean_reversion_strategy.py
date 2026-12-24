
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load historical data
df = pd.read_csv(
    "data/raw/MNQ_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

# 2. Mean reversion parameters
window = 20
threshold = 2.0

# 3. Calculate Z-score
df["Mean"] = df["Close"].rolling(window).mean()
df["Std"] = df["Close"].rolling(window).std()

df["Z_Score"] = (
    (df["Close"] - df["Mean"])
    / df["Std"].replace(0, np.nan)
)

# 4. Generate mean reversion signals
df["MR_Signal"] = 0

df.loc[df["Z_Score"] <= -threshold, "MR_Signal"] = 1
df.loc[df["Z_Score"] >= threshold, "MR_Signal"] = -1

# 5. Moving average baseline
df["MA_20"] = df["Close"].rolling(20).mean()
df["MA_50"] = df["Close"].rolling(50).mean()

df["MA_Signal"] = np.sign(
    df["MA_20"] - df["MA_50"]
)

# 6. Next-open execution
df["MR_Position"] = df["MR_Signal"].shift(2)
df["MA_Position"] = df["MA_Signal"].shift(2)

df["Market"] = df["Open"].pct_change(fill_method=None)

df["Mean_Reversion"] = (
    df["MR_Position"] * df["Market"]
)

df["MA_Strategy"] = (
    df["MA_Position"] * df["Market"]
)

# 7. Align evaluation periods
columns = ["Market", "MA_Strategy", "Mean_Reversion"]

df = df.dropna(subset=columns)

# 8. Performance evaluation
def calculate_metrics(r):
    equity = (1 + r).cumprod()
    drawdown = equity / equity.cummax().clip(lower=1) - 1

    return {
        "Total Return (%)": (equity.iloc[-1] - 1) * 100,
        "Annual Return (%)": (
            equity.iloc[-1] ** (252 / len(r)) - 1
        ) * 100,
        "Annual Volatility (%)": r.std() * np.sqrt(252) * 100,
        "Sharpe Ratio": (
            r.mean() / r.std() * np.sqrt(252)
            if r.std() > 0 else np.nan
        ),
        "Max Drawdown (%)": drawdown.min() * 100,
        "Daily Win Rate (%)": (r > 0).mean() * 100
    }

results = pd.DataFrame({
    col: calculate_metrics(df[col])
    for col in columns
})

print("===== STRATEGY COMPARISON =====")
print(results.round(4).to_string())

print("\n===== MEAN REVERSION EXPOSURE =====")
print("Long days:", (df["MR_Position"] == 1).sum())
print("Short days:", (df["MR_Position"] == -1).sum())
print("Flat days:", (df["MR_Position"] == 0).sum())

# 9. Save results
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

results.to_csv("reports/strategy_comparison.csv")

# 10. Plot cumulative returns
plt.figure(figsize=(14, 6))

for col in columns:
    equity = (1 + df[col]).cumprod()
    plt.plot(equity.index, equity, label=col)

plt.title("MNQ Strategy Comparison")
plt.xlabel("Date")
plt.ylabel("Growth of $1")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_strategy_comparison.png",
    dpi=300
)

plt.show()
