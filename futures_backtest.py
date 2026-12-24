
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Configuration
INITIAL_CAPITAL = 10000
MULTIPLIER = 2
TICK_SIZE = 0.25
COMMISSION = 0.75
SLIPPAGE_TICKS = 1
MIN_EQUITY = 5000

COST_PER_SIDE = (
    COMMISSION
    + SLIPPAGE_TICKS * TICK_SIZE * MULTIPLIER
)

# 2. Load market data
market = pd.read_csv(
    "data/raw/MNQ_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

# 3. Load positions from Backtest V1
positions = pd.read_csv(
    "reports/backtest_positions.csv",
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

assert market.index.is_unique
assert positions.index.is_unique
assert positions.isin([-1, 0, 1]).all().all()

# 4. Construct price intervals
market["Next_Open"] = market["Open"].shift(-1)

market["Exit_Date"] = (
    market.index.to_series().shift(-1)
)

prices = market.reindex(positions.index)[
    ["Open", "Next_Open", "Exit_Date"]
].copy()

assert prices.notna().all().all()
assert (prices[["Open", "Next_Open"]] > 0).all().all()

# Add cash benchmark
positions["Cash"] = 0

# 5. Futures backtesting engine
def run_backtest(signal):

    equity = INITIAL_CAPITAL
    previous_contracts = 0

    records = []

    for i, date in enumerate(prices.index):

        equity_start = equity

        entry_price = prices.loc[date, "Open"]
        exit_price = prices.loc[date, "Next_Open"]

        desired_contracts = int(signal.loc[date])

        # Check minimum equity requirement
        contracts = desired_contracts

        estimated_cost = (
            abs(contracts - previous_contracts)
            * COST_PER_SIDE
        )

        blocked = False

        if contracts != 0:

            if equity - estimated_cost < MIN_EQUITY:

                contracts = 0
                blocked = True

        # Actual contract turnover
        turnover = abs(
            contracts - previous_contracts
        )

        transaction_cost = (
            turnover * COST_PER_SIDE
        )

        # Contract-based profit and loss
        gross_pnl = (
            contracts
            * (exit_price - entry_price)
            * MULTIPLIER
        )

        # Final liquidation
        if i == len(prices) - 1:

            turnover += abs(contracts)

            transaction_cost += (
                abs(contracts) * COST_PER_SIDE
            )

        net_pnl = gross_pnl - transaction_cost

        equity += net_pnl

        records.append({
            "Date": date,
            "Exit_Date": prices.loc[date, "Exit_Date"],
            "Desired_Contracts": desired_contracts,
            "Contracts": contracts,
            "Entry_Price": entry_price,
            "Exit_Price": exit_price,
            "Gross_PnL": gross_pnl,
            "Trading_Cost": transaction_cost,
            "Net_PnL": net_pnl,
            "Equity_Start": equity_start,
            "Equity": equity,
            "Turnover": turnover,
            "Margin_Blocked": blocked,

            "Notional_Exposure":
                abs(contracts) * entry_price * MULTIPLIER,

            "Leverage":
                abs(contracts) * entry_price * MULTIPLIER
                / equity_start
                if equity_start > 0 else np.nan,

            "Daily_Return":
                net_pnl / equity_start
                if equity_start > 0 else np.nan
        })

        previous_contracts = contracts

    result = pd.DataFrame(records).set_index("Date")

    result["Drawdown"] = (
        result["Equity"]
        / result["Equity"].cummax().clip(
            lower=INITIAL_CAPITAL
        ) - 1
    )

    return result

# 6. Performance evaluation
def calculate_metrics(result):

    final_equity = result["Equity"].iloc[-1]

    r = result["Daily_Return"]

    solvent = (
        (result["Equity"] > 0).all()
        and r.notna().all()
    )

    return {
        "Net Return (%)":
            (final_equity / INITIAL_CAPITAL - 1) * 100,

        "Annual Return (%)":
            (
                (final_equity / INITIAL_CAPITAL)
                ** (252 / len(result)) - 1
            ) * 100
            if solvent else np.nan,

        "Sharpe Ratio":
            r.mean() / r.std() * np.sqrt(252)
            if solvent and r.std() > 0 else np.nan,

        "Max Drawdown (%)":
            result["Drawdown"].min() * 100,

        "Gross PnL ($)":
            result["Gross_PnL"].sum(),

        "Total Cost ($)":
            result["Trading_Cost"].sum(),

        "Net PnL ($)":
            result["Net_PnL"].sum(),

        "Total Turnover":
            result["Turnover"].sum(),

        "Exposure (%)":
            (result["Contracts"] != 0).mean() * 100,

        "Max Leverage":
            result["Leverage"].max(),

        "Margin Blocked Days":
            result["Margin_Blocked"].sum(),

        "Minimum Equity ($)":
            min(INITIAL_CAPITAL, result["Equity"].min()),

        "Final Equity ($)":
            final_equity
    }

# 7. Run all strategies
Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

Path("reports/futures_trades").mkdir(
    parents=True, exist_ok=True
)

summary = {}
equity_curves = pd.DataFrame(index=prices.index)
drawdown_curves = pd.DataFrame(index=prices.index)

for name in positions.columns:

    result = run_backtest(positions[name])

    summary[name] = calculate_metrics(result)

    equity_curves[name] = result["Equity"]

    drawdown_curves[name] = result["Drawdown"]

    # Save complete daily position and PnL ledger
    result.to_csv(
        f"reports/futures_trades/{name}.csv"
    )

summary = pd.DataFrame(summary).T

# 8. Print results
print("===== FUTURES BACKTEST ENGINE V2 =====")

print("Initial capital:", INITIAL_CAPITAL)
print("Contract multiplier:", MULTIPLIER)
print("Cost per side:", COST_PER_SIDE)
print("Minimum equity requirement:", MIN_EQUITY)
print("Trading periods:", len(prices))

print("\n===== FUTURES PERFORMANCE =====")

print(summary.round(4).to_string())

# 9. Save reports
summary.to_csv(
    "reports/futures_metrics.csv"
)

equity_curves.to_csv(
    "reports/futures_equity.csv"
)

drawdown_curves.to_csv(
    "reports/futures_drawdown.csv"
)

# 10. Plot equity curves
plt.figure(figsize=(15, 7))

for name in equity_curves.columns:

    plt.plot(
        prices["Exit_Date"],
        equity_curves[name],
        label=name
    )

plt.axhline(
    MIN_EQUITY,
    color="red",
    linestyle="--",
    label="Minimum Equity Threshold"
)

plt.axhline(
    INITIAL_CAPITAL,
    color="gray",
    linestyle=":",
    label="Initial Capital"
)

plt.title("MNQ Integer Contract Simulation")
plt.xlabel("Exit Date")
plt.ylabel("Account Equity ($)")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_Futures_Equity.png",
    dpi=300
)

plt.close()

print("\nFutures backtest completed.")
