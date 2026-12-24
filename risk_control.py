
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Configuration
INITIAL_CAPITAL = 10000
MULTIPLIER = 2
COST_PER_SIDE = 1.25
MIN_EQUITY = 5000

MAX_CONTRACTS = 1
MAX_LEVERAGE = 3.0
DAILY_RISK_BUDGET = 0.03
VOL_WINDOW = 20

# 2. Load market data
market = pd.read_csv(
    "data/raw/MNQ_daily.csv",
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

market["Next_Open"] = market["Open"].shift(-1)

market["Exit_Date"] = (
    market.index.to_series().shift(-1)
)

# Historical volatility available before entry
market["Daily_Vol"] = (
    market["Close"]
    .pct_change(fill_method=None)
    .rolling(VOL_WINDOW)
    .std()
    .shift(1)
)

# 3. Load original trading signals
positions = pd.read_csv(
    "reports/backtest_positions.csv",
    parse_dates=["Date"],
    index_col="Date"
).sort_index()

prices = market.reindex(positions.index)[[
    "Open",
    "Next_Open",
    "Exit_Date",
    "Daily_Vol"
]].copy()

assert prices.notna().all().all()

assert positions.isin([-1, 0, 1]).all().all()

strategies = [
    "Buy_and_Hold",
    "Fixed_Single",
    "Expanding_Single",
    "Expanding_Regime",
    "Rolling_Single",
    "Rolling_Regime"
]

# 4. Risk-control modes
modes = {
    "Baseline": (False, False),
    "Leverage_Control": (True, False),
    "Full_Risk_Control": (True, True)
}

# 5. Controlled futures backtest
def run_backtest(signal, leverage_control,
                 volatility_control):

    equity = INITIAL_CAPITAL
    previous = 0

    records = []

    for i, date in enumerate(prices.index):

        equity_start = equity

        price = prices.loc[date, "Open"]
        next_price = prices.loc[date, "Next_Open"]
        daily_vol = prices.loc[date, "Daily_Vol"]

        desired = int(signal.loc[date])

        notional = price * MULTIPLIER

        # Conservative initial transaction cost
        entry_cost = (
            abs(desired - previous) * COST_PER_SIDE
        )

        available_equity = equity - entry_cost

        contracts = 0
        reason = "Allowed"

        estimated_leverage = (
            notional / available_equity
            if available_equity > 0 else np.inf
        )

        estimated_risk = (
            notional * daily_vol / available_equity
            if available_equity > 0 else np.inf
        )

        # Risk checks for a maximum of one contract
        if desired == 0:

            reason = "No_Signal"

        elif available_equity < MIN_EQUITY:

            reason = "Equity_Floor"

        elif (
            leverage_control
            and estimated_leverage > MAX_LEVERAGE
        ):

            reason = "Leverage_Limit"

        elif (
            volatility_control
            and estimated_risk > DAILY_RISK_BUDGET
        ):

            reason = "Volatility_Limit"

        else:

            contracts = (
                int(np.sign(desired))
                * MAX_CONTRACTS
            )

        # Calculate actual execution costs
        turnover = abs(contracts - previous)

        execution_cost = turnover * COST_PER_SIDE

        equity_after_execution = (
            equity - execution_cost
        )

        gross_pnl = (
            contracts
            * (next_price - price)
            * MULTIPLIER
        )

        liquidation_cost = 0

        if i == len(prices) - 1:

            liquidation_cost = (
                abs(contracts) * COST_PER_SIDE
            )

        total_cost = (
            execution_cost + liquidation_cost
        )

        net_pnl = gross_pnl - total_cost

        equity += net_pnl

        actual_leverage = (
            abs(contracts) * notional
            / equity_after_execution
            if equity_after_execution > 0
            else np.nan
        )

        daily_return = (
            net_pnl / equity_start
            if equity_start > 0
            else np.nan
        )

        records.append({
            "Date": date,
            "Exit_Date":
                prices.loc[date, "Exit_Date"],

            "Desired_Contracts": desired,
            "Contracts": contracts,
            "Risk_Decision": reason,
            "Daily_Volatility": daily_vol,

            "Estimated_Leverage":
                estimated_leverage,

            "Estimated_Daily_Risk":
                estimated_risk,

            "Actual_Leverage": actual_leverage,
            "Trading_Cost": total_cost,
            "Gross_PnL": gross_pnl,
            "Net_PnL": net_pnl,
            "Equity_Start": equity_start,
            "Equity": equity,
            "Daily_Return": daily_return
        })

        previous = contracts

    result = pd.DataFrame(records).set_index("Date")

    result["Drawdown"] = (
        result["Equity"]
        / result["Equity"].cummax().clip(
            lower=INITIAL_CAPITAL
        ) - 1
    )

    return result

# 6. Historical expected shortfall
def cvar95(returns):

    losses = -returns.dropna().values

    if len(losses) == 0:
        return np.nan

    tail_count = max(
        1, int(np.ceil(len(losses) * 0.05))
    )

    return np.sort(losses)[-tail_count:].mean()

# 7. Performance and risk metrics
def calculate_metrics(result):

    r = result["Daily_Return"]

    active = result["Contracts"] != 0

    active_returns = r.loc[active]

    final_equity = result["Equity"].iloc[-1]

    solvent = (
        (result["Equity"] > 0).all()
        and r.notna().all()
    )

    return {
        "Net Return (%)":
            (final_equity / INITIAL_CAPITAL - 1) * 100,

        "Sharpe Ratio":
            r.mean() / r.std() * np.sqrt(252)
            if solvent and r.std() > 0 else np.nan,

        "Max Drawdown (%)":
            result["Drawdown"].min() * 100,

        "CVaR 95 (%)":
            cvar95(r) * 100,

        "Active CVaR 95 (%)":
            cvar95(active_returns) * 100,

        "Max Leverage":
            result["Actual_Leverage"].max(),

        "Exposure (%)":
            active.mean() * 100,

        "Equity Blocks":
            (result["Risk_Decision"]
             == "Equity_Floor").sum(),

        "Leverage Blocks":
            (result["Risk_Decision"]
             == "Leverage_Limit").sum(),

        "Volatility Blocks":
            (result["Risk_Decision"]
             == "Volatility_Limit").sum(),

        "Total Cost ($)":
            result["Trading_Cost"].sum(),

        "Final Equity ($)":
            final_equity
    }

# 8. Run controlled experiments
Path("reports/risk_control_ledgers").mkdir(
    parents=True, exist_ok=True
)

Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

records = []
equity_curves = {}

for strategy in strategies:

    for mode, settings in modes.items():

        result = run_backtest(
            positions[strategy],
            leverage_control=settings[0],
            volatility_control=settings[1]
        )

        # Audit account equity
        assert np.allclose(
            INITIAL_CAPITAL
            + result["Net_PnL"].cumsum(),
            result["Equity"]
        )

        # Audit leverage constraint
        if settings[0]:

            active = result["Contracts"] != 0

            assert (
                result.loc[active, "Actual_Leverage"]
                <= MAX_LEVERAGE + 1e-10
            ).all()

        metrics = calculate_metrics(result)

        metrics["Strategy"] = strategy
        metrics["Mode"] = mode

        records.append(metrics)

        name = f"{strategy}_{mode}"

        equity_curves[name] = result["Equity"]

        result.to_csv(
            f"reports/risk_control_ledgers/{name}.csv"
        )

# 9. Save results
summary = pd.DataFrame(records).set_index([
    "Strategy", "Mode"
])

summary.to_csv(
    "reports/risk_control_metrics.csv"
)

equity_df = pd.DataFrame(equity_curves)

equity_df.to_csv(
    "reports/risk_control_equity.csv"
)

# 10. Print results
print("===== RISK CONTROL ENGINE =====")

print("Initial capital:", INITIAL_CAPITAL)
print("Maximum leverage:", MAX_LEVERAGE)
print("Daily risk budget:", DAILY_RISK_BUDGET)

print("\n===== PERFORMANCE COMPARISON =====")

print(summary[[
    "Net Return (%)",
    "Sharpe Ratio",
    "Max Drawdown (%)",
    "Max Leverage",
    "Exposure (%)",
    "Final Equity ($)"
]].round(4).to_string())

print("\n===== RISK CONTROL STATISTICS =====")

print(summary[[
    "CVaR 95 (%)",
    "Active CVaR 95 (%)",
    "Equity Blocks",
    "Leverage Blocks",
    "Volatility Blocks"
]].round(4).to_string())

# 11. Plot risk-control comparison
fig, axes = plt.subplots(
    3, 2, figsize=(16, 14)
)

for ax, strategy in zip(
    axes.flatten(), strategies
):

    for mode in modes:

        name = f"{strategy}_{mode}"

        ax.plot(
            prices["Exit_Date"],
            equity_df[name],
            label=mode
        )

    ax.axhline(
        INITIAL_CAPITAL,
        color="gray",
        linestyle=":"
    )

    ax.set_title(strategy)
    ax.set_ylabel("Account Equity ($)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

plt.suptitle(
    "MNQ Risk Management Engine",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_Risk_Control.png",
    dpi=300
)

plt.close()

print("\nRisk control analysis completed.")
