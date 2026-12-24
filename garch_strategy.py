
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load price data
df = pd.read_csv(
    "data/raw/MNQ_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

# 2. Load volatility forecasts
forecasts = pd.read_csv(
    "reports/garch_forecasts.csv",
    parse_dates=["Date"],
    index_col="Date"
)

# 3. Model parameters
window = 20
threshold = 2.0
target_vol = 0.15
cost_rate = 0.0001

# 4. Mean reversion signals
mean = df["Close"].rolling(window).mean()
std = df["Close"].rolling(window).std()

df["Z_Score"] = (
    (df["Close"] - mean)
    / std.replace(0, np.nan)
)

df["Signal"] = 0
df.loc[df["Z_Score"] <= -threshold, "Signal"] = 1
df.loc[df["Z_Score"] >= threshold, "Signal"] = -1

# 5. Next-open execution
df["Position"] = df["Signal"].shift(1)

df["Forward_Return"] = (
    df["Open"].shift(-1) / df["Open"] - 1
)

# 6. Merge volatility forecasts
df = df.join(
    forecasts[["GARCH_Var", "Rolling_Var"]]
)

# Convert percentage variance to decimal volatility
df["GARCH_Vol"] = (
    np.sqrt(df["GARCH_Var"]) * np.sqrt(252) / 100
)

df["Rolling_Vol"] = (
    np.sqrt(df["Rolling_Var"]) * np.sqrt(252) / 100
)

# 7. Dynamic position sizing
df["GARCH_Weight"] = (
    target_vol / df["GARCH_Vol"]
).clip(upper=1.0)

df["Rolling_Weight"] = (
    target_vol / df["Rolling_Vol"]
).clip(upper=1.0)

df["MR_Position"] = df["Position"]

df["Rolling_Position"] = (
    df["Position"] * df["Rolling_Weight"]
)

df["GARCH_Position"] = (
    df["Position"] * df["GARCH_Weight"]
)

# 8. Common evaluation period
df = df.dropna(subset=[
    "Forward_Return",
    "MR_Position",
    "Rolling_Position",
    "GARCH_Position"
]).copy()

# 9. Returns after transaction costs
strategies = {
    "MR": "MR_Position",
    "Rolling_MR": "Rolling_Position",
    "GARCH_MR": "GARCH_Position"
}

for name, position_col in strategies.items():

    position = df[position_col]

    turnover = (
        position - position.shift(1).fillna(0)
    ).abs()

    gross = position * df["Forward_Return"]

    net = (
        (1 - turnover * cost_rate)
        * (1 + gross) - 1
    )

    # Estimated final liquidation cost
    net.iloc[-1] = (
        (1 + net.iloc[-1])
        * (1 - abs(position.iloc[-1]) * cost_rate)
        - 1
    )

    df[name] = net

# 10. Performance evaluation
def metrics(r):

    equity = (1 + r).cumprod()

    drawdown = (
        equity / equity.cummax().clip(lower=1)
        - 1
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

results = pd.DataFrame({
    name: metrics(df[name])
    for name in strategies
})

print("===== GARCH STRATEGY COMPARISON =====")
print("Start:", df.index.min())
print("End:", df.index.max())
print("Observations:", len(df))
print(results.round(4).to_string())

# 11. Save performance report
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

results.to_csv(
    "reports/garch_strategy_metrics.csv"
)

# 12. Plot cumulative returns
plt.figure(figsize=(14, 6))

for name in strategies:
    equity = (1 + df[name]).cumprod()
    plt.plot(df.index, equity, label=name)

plt.title("MNQ GARCH-Enhanced Strategy Comparison")
plt.xlabel("Date")
plt.ylabel("Growth of $1")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_GARCH_strategy.png",
    dpi=300
)

plt.close()

print("\nGARCH strategy analysis completed.")
