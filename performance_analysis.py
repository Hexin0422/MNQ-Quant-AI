
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load data
df = pd.read_csv(
    "data/raw/MNQ_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

# 2. Moving averages
df["MA_20"] = df["Close"].rolling(20).mean()
df["MA_50"] = df["Close"].rolling(50).mean()

# 3. Trading signals
df["Signal"] = np.sign(df["MA_20"] - df["MA_50"])

# 4. Simulate next-open execution
df["Position"] = df["Signal"].shift(2)
df["Market_Return"] = df["Open"].pct_change(fill_method=None)
df["Strategy_Return"] = (
    df["Position"] * df["Market_Return"]
)

# 5. Align evaluation periods
df = df.dropna(
    subset=["Position", "Market_Return", "Strategy_Return"]
)

# 6. Performance evaluation function
def calculate_metrics(returns):
    equity = (1 + returns).cumprod()

    total_return = equity.iloc[-1] - 1
    annual_return = equity.iloc[-1] ** (
        252 / len(returns)
    ) - 1

    volatility = returns.std() * np.sqrt(252)

    sharpe = (
        returns.mean() / returns.std()
        * np.sqrt(252)
    )

    peak = equity.cummax().clip(lower=1.0)
    drawdown = equity / peak - 1

    return {
        "Total Return (%)": total_return * 100,
        "Annual Return (%)": annual_return * 100,
        "Annual Volatility (%)": volatility * 100,
        "Sharpe Ratio": sharpe,
        "Max Drawdown (%)": drawdown.min() * 100,
        "Daily Win Rate (%)": (returns > 0).mean() * 100
    }

# 7. Compare market and strategy
results = pd.DataFrame({
    "Market": calculate_metrics(df["Market_Return"]),
    "MA Strategy": calculate_metrics(df["Strategy_Return"])
})

print("===== PERFORMANCE REPORT =====")
print(results.round(4))

# 8. Save performance report
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

results.to_csv("reports/performance_metrics.csv")

# 9. Drawdown analysis
plt.figure(figsize=(14, 6))

for column, label in [
    ("Market_Return", "Market"),
    ("Strategy_Return", "MA Strategy")
]:
    equity = (1 + df[column]).cumprod()
    drawdown = equity / equity.cummax().clip(lower=1.0) - 1

    plt.plot(
        df.index,
        drawdown * 100,
        label=label
    )

plt.title("MNQ Drawdown Comparison")
plt.xlabel("Date")
plt.ylabel("Drawdown (%)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_drawdown.png",
    dpi=300
)

plt.show()
