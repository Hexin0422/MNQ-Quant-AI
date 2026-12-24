
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load market data
market = pd.read_csv(
    "data/raw/MNQ_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

# 2. Load walk-forward predictions
pred = pd.read_csv(
    "reports/walk_forward_predictions.csv",
    parse_dates=["Date", "Entry_Date", "Exit_Date"],
    index_col="Date"
).sort_index()

# 3. Backtest configuration
initial_capital = 10000
cost_rate = 0.0001
annual_days = 252

# 4. Validate execution dates
assert market.index.is_unique
assert pred["Entry_Date"].is_unique
assert (pred.index < pred["Entry_Date"]).all()
assert (pred["Entry_Date"] < pred["Exit_Date"]).all()

market["Exit_Date"] = (
    market.index.to_series().shift(-1)
)

market["Market_Return"] = (
    market["Open"].shift(-1)
    / market["Open"] - 1
)

pred = pred.set_index("Entry_Date").sort_index()

expected_exit = market["Exit_Date"].reindex(pred.index)
expected_return = market["Market_Return"].reindex(pred.index)

assert np.all(
    expected_exit.values == pred["Exit_Date"].values
)

assert np.allclose(
    expected_return.values,
    pred["Target"].values,
    atol=1e-10
)

# 5. Construct common trading calendar
start = pred.index.min()
end = pred["Exit_Date"].max()

bt = market.loc[
    (market.index >= start) &
    (market.index < end),
    ["Market_Return"]
].copy()

assert bt["Market_Return"].notna().all()

# 6. Select prediction models
models = [
    "Fixed_Single",
    "Expanding_Mean",
    "Expanding_Single",
    "Rolling_Single",
    "Expanding_Regime",
    "Rolling_Regime"
]

# 7. Generate positions
positions = pd.DataFrame(index=bt.index)

positions["Buy_and_Hold"] = 1.0

for name in models:

    forecast = pred[name].reindex(bt.index)

    positions[name] = np.sign(
        forecast.fillna(0)
    )

# 8. Backtesting function
def backtest(position):

    previous = position.shift(1).fillna(0)

    turnover = (
        position - previous
    ).abs()

    gross = position * bt["Market_Return"]

    cost = turnover * cost_rate

    net = (
        (1 - cost) * (1 + gross) - 1
    )

    # Final liquidation cost
    final_turnover = abs(position.iloc[-1])

    net.iloc[-1] = (
        (1 + net.iloc[-1])
        * (1 - final_turnover * cost_rate)
        - 1
    )

    equity = initial_capital * (
        1 + net
    ).cumprod()

    drawdown = (
        equity
        / equity.cummax().clip(lower=initial_capital)
        - 1
    )

    return {
        "Gross_Return": gross,
        "Net_Return": net,
        "Equity": equity,
        "Drawdown": drawdown,
        "Turnover":
            turnover.sum() + final_turnover,

        "Position_Changes":
            int((turnover > 0).sum())
            + int(final_turnover > 0)
    }

# 9. Performance metrics
def metrics(result, position):

    r = result["Net_Return"]
    equity = result["Equity"]

    return {
        "Gross Return (%)":
            ((1 + result["Gross_Return"]).prod() - 1) * 100,

        "Net Return (%)":
            (equity.iloc[-1] / initial_capital - 1) * 100,

        "Annual Return (%)":
            (
                (equity.iloc[-1] / initial_capital)
                ** (annual_days / len(r)) - 1
            ) * 100,

        "Annual Volatility (%)":
            r.std() * np.sqrt(annual_days) * 100,

        "Sharpe Ratio":
            r.mean() / r.std() * np.sqrt(annual_days)
            if r.std() > 0 else np.nan,

        "Max Drawdown (%)":
            result["Drawdown"].min() * 100,

        "Exposure (%)":
            (position.abs() > 0).mean() * 100,

        "Long Days (%)":
            (position > 0).mean() * 100,

        "Short Days (%)":
            (position < 0).mean() * 100,

        "Total Turnover":
            result["Turnover"],

        "Position Changes":
            result["Position_Changes"],

        "Final Equity ($)":
            equity.iloc[-1]
    }

# 10. Run all backtests
results = {}

equity_curves = pd.DataFrame(index=bt.index)
drawdown_curves = pd.DataFrame(index=bt.index)
daily_returns = pd.DataFrame(index=bt.index)

for name in positions.columns:

    position = positions[name]

    result = backtest(position)

    results[name] = metrics(result, position)

    equity_curves[name] = result["Equity"]

    drawdown_curves[name] = result["Drawdown"]

    daily_returns[name] = result["Net_Return"]

summary = pd.DataFrame(results).T

# 11. Print results
print("===== BACKTEST ENGINE V1 =====")

print("Initial capital:", initial_capital)
print("Trading periods:", len(bt))
print("Start:", start)
print("Final exit:", end)
print("Cost rate:", cost_rate)

print("\n===== BACKTEST PERFORMANCE =====")
print(summary.round(4).to_string())

# 12. Save reports
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

summary.to_csv("reports/backtest_metrics.csv")

equity_curves.to_csv(
    "reports/backtest_equity.csv"
)

drawdown_curves.to_csv(
    "reports/backtest_drawdown.csv"
)

daily_returns.to_csv(
    "reports/backtest_daily_returns.csv"
)

positions.to_csv(
    "reports/backtest_positions.csv"
)

# 13. Plot equity curves
plt.figure(figsize=(15, 7))

for name in equity_curves.columns:

    plt.plot(
        equity_curves.index,
        equity_curves[name],
        label=name
    )

plt.title("MNQ Walk-Forward Strategy Backtest")
plt.xlabel("Entry Date")
plt.ylabel("Simulated Portfolio Value ($)")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_Backtest_Equity.png",
    dpi=300
)

plt.close()

# 14. Plot drawdown curves
plt.figure(figsize=(15, 6))

for name in drawdown_curves.columns:

    plt.plot(
        drawdown_curves.index,
        drawdown_curves[name] * 100,
        label=name
    )

plt.title("MNQ Strategy Drawdown Comparison")
plt.xlabel("Entry Date")
plt.ylabel("Drawdown (%)")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_Backtest_Drawdown.png",
    dpi=300
)

plt.close()

print("\nBacktest completed successfully.")
