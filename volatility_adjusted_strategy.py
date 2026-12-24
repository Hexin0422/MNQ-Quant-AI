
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

# 2. Model parameters
window = 20
threshold = 2.0
target_vol = 0.15
cost_rate = 0.0001

# 3. Calculate Z-score
df["Mean"] = df["Close"].rolling(window).mean()
df["Std"] = df["Close"].rolling(window).std()

df["Z_Score"] = (
    (df["Close"] - df["Mean"])
    / df["Std"].replace(0, np.nan)
)

# 4. Mean reversion signal
df["Signal"] = 0
df.loc[df["Z_Score"] <= -threshold, "Signal"] = 1
df.loc[df["Z_Score"] >= threshold, "Signal"] = -1

# 5. Estimate rolling volatility
df["Close_Return"] = df["Close"].pct_change(
    fill_method=None
)

df["Volatility"] = (
    df["Close_Return"].rolling(20).std()
    * np.sqrt(252)
)

# 6. Dynamic exposure
df["Weight"] = (
    target_vol / df["Volatility"].replace(0, np.nan)
).clip(upper=1.0)

# 7. Next-open execution
df["MR_Position"] = df["Signal"].shift(2)

df["Adjusted_Position"] = (
    df["Signal"] * df["Weight"]
).shift(2)

df["Market"] = df["Open"].pct_change(
    fill_method=None
)

# 8. Match previous evaluation period
valid = df["Close"].rolling(50).mean().shift(2).notna()

df = df.loc[valid].dropna(
    subset=["Market", "MR_Position", "Adjusted_Position"]
).copy()

# 9. Calculate gross returns
df["MR_Gross"] = df["MR_Position"] * df["Market"]

df["Adjusted_Gross"] = (
    df["Adjusted_Position"] * df["Market"]
)

# 10. Estimate transaction costs
for name, position in [
    ("MR", "MR_Position"),
    ("Adjusted", "Adjusted_Position")
]:
    turnover = (
        df[position] - df[position].shift(1).fillna(0)
    ).abs()

    df[f"{name}_Cost"] = turnover * cost_rate

    df[f"{name}_Net"] = (
        (1 - df[f"{name}_Cost"])
        * (1 + df[f"{name}_Gross"]) - 1
    )

# 11. Performance metrics
def calculate_metrics(r):
    equity = (1 + r).cumprod()
    drawdown = (
        equity / equity.cummax().clip(lower=1) - 1
    )

    return {
        "Total Return (%)":
            (equity.iloc[-1] - 1) * 100,

        "Annual Return (%)":
            (equity.iloc[-1] ** (252 / len(r)) - 1) * 100,

        "Annual Volatility (%)":
            r.std() * np.sqrt(252) * 100,

        "Sharpe Ratio":
            r.mean() / r.std() * np.sqrt(252)
            if r.std() > 0 else np.nan,

        "Max Drawdown (%)":
            drawdown.min() * 100
    }

columns = [
    "Market",
    "MR_Gross",
    "MR_Net",
    "Adjusted_Gross",
    "Adjusted_Net"
]

results = pd.DataFrame({
    col: calculate_metrics(df[col])
    for col in columns
})

print("===== VOLATILITY ADJUSTED STRATEGY =====")
print(results.round(4).to_string())

# 12. Save results
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

results.to_csv(
    "reports/volatility_adjusted_metrics.csv"
)

# 13. Plot strategy comparison
plt.figure(figsize=(14, 6))

for col in ["MR_Net", "Adjusted_Net"]:
    equity = (1 + df[col]).cumprod()
    plt.plot(equity.index, equity, label=col)

plt.title("Mean Reversion vs Volatility Adjusted Strategy")
plt.xlabel("Date")
plt.ylabel("Growth of $1")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_volatility_adjusted.png",
    dpi=300
)

plt.close()

# 14. Plot dynamic exposure
plt.figure(figsize=(14, 5))

plt.plot(
    df.index,
    df["Adjusted_Position"],
    linewidth=0.8
)

plt.title("Dynamic Position Exposure")
plt.xlabel("Date")
plt.ylabel("Position Weight")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_dynamic_position.png",
    dpi=300
)

plt.close()

print("\nAll charts and reports saved.")
