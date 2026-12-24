
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Risk management configuration
INITIAL_CAPITAL = 10000
MULTIPLIER = 2
COST_PER_SIDE = 1.25

MIN_EQUITY = 5000
MAX_LEVERAGE = 3.0
DAILY_RISK_BUDGET = 0.03

DRAWDOWN_LIMIT = 0.15
COOLDOWN_DAYS = 10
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

market["Daily_Vol"] = (
    market["Close"]
    .pct_change(fill_method=None)
    .rolling(VOL_WINDOW)
    .std()
    .shift(1)
)

# 3. Load trading signals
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

# 4. Risk eligibility check
def risk_check(equity, desired, previous,
               price, volatility):

    if desired == 0:
        return "No_Signal"

    estimated_cost = (
        abs(desired - previous) * COST_PER_SIDE
    )

    available = equity - estimated_cost

    if available < MIN_EQUITY:
        return "Equity_Floor"

    notional = price * MULTIPLIER

    leverage = notional / available

    daily_risk = (
        notional * volatility / available
    )

    if leverage > MAX_LEVERAGE:
        return "Leverage_Limit"

    if daily_risk > DAILY_RISK_BUDGET:
        return "Volatility_Limit"

    return "Allowed"

# 5. Automatic recovery backtesting engine
def run_backtest(signal, enable_recovery):

    equity = INITIAL_CAPITAL

    global_peak = INITIAL_CAPITAL
    cycle_peak = INITIAL_CAPITAL

    previous = 0

    paused = False
    cooldown = 0

    records = []

    for i, date in enumerate(prices.index):

        equity_start = equity

        price = prices.loc[date, "Open"]
        next_price = prices.loc[date, "Next_Open"]
        volatility = prices.loc[date, "Daily_Vol"]

        desired = int(signal.loc[date])

        decision = risk_check(
            equity,
            desired,
            previous,
            price,
            volatility
        )

        contracts = 0
        resumed = False
        triggered = False

        # 6. Circuit breaker and recovery logic
        if enable_recovery and paused:

            if cooldown > 0:

                decision = "Cooldown"
                cooldown -= 1

            elif decision == "Allowed":

                paused = False
                resumed = True

                # Reset only the risk-cycle peak
                # Never reset account equity
                cycle_peak = equity

                contracts = desired
                decision = "Auto_Resume"

            else:

                decision = "Waiting_" + decision

        elif decision == "Allowed":

            contracts = desired

        # 7. Execute simulated position
        turnover = abs(contracts - previous)

        execution_cost = (
            turnover * COST_PER_SIDE
        )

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

        # 8. Update historical equity peaks
        global_peak = max(
            global_peak, equity
        )

        cycle_peak = max(
            cycle_peak, equity
        )

        global_drawdown = (
            equity / global_peak - 1
        )

        cycle_drawdown = (
            equity / cycle_peak - 1
        )

        # 9. Trigger circuit breaker
        # Applies to the next trading period
        if (
            enable_recovery
            and not paused
            and cycle_drawdown <= -DRAWDOWN_LIMIT
            and i < len(prices) - 1
        ):

            paused = True
            cooldown = COOLDOWN_DAYS
            triggered = True

        # 10. Calculate risk exposure
        actual_leverage = (
            abs(contracts) * price * MULTIPLIER
            / equity_after_execution
            if equity_after_execution > 0
            else np.nan
        )

        daily_return = (
            net_pnl / equity_start
            if equity_start > 0 else np.nan
        )

        if contracts != 0:

            assert actual_leverage <= (
                MAX_LEVERAGE + 1e-10
            )

            assert (
                actual_leverage * volatility
                <= DAILY_RISK_BUDGET + 1e-10
            )

        records.append({
            "Date": date,
            "Exit_Date":
                prices.loc[date, "Exit_Date"],

            "Desired_Contracts": desired,
            "Contracts": contracts,

            "Risk_Decision": decision,
            "Circuit_Breaker": triggered,
            "Auto_Resume": resumed,

            "Paused": paused,
            "Cooldown_Remaining": cooldown,

            "Gross_PnL": gross_pnl,
            "Trading_Cost": total_cost,
            "Net_PnL": net_pnl,

            "Equity_Start": equity_start,
            "Equity": equity,

            "Global_Drawdown": global_drawdown,
            "Cycle_Drawdown": cycle_drawdown,

            "Leverage": actual_leverage,
            "Daily_Return": daily_return
        })

        previous = contracts

    result = pd.DataFrame(records).set_index(
        "Date"
    )

    # Audit account equity
    assert np.allclose(
        INITIAL_CAPITAL
        + result["Net_PnL"].cumsum(),
        result["Equity"]
    )

    return result

# 11. Historical tail risk
def cvar95(returns):

    losses = -returns.dropna().values

    if len(losses) == 0:
        return np.nan

    n = max(
        1, int(np.ceil(len(losses) * 0.05))
    )

    return np.sort(losses)[-n:].mean()

# 12. Performance evaluation
def calculate_metrics(result):

    r = result["Daily_Return"]

    active = result["Contracts"] != 0

    final_equity = result["Equity"].iloc[-1]

    solvent = (
        (result["Equity"] > 0).all()
        and r.notna().all()
    )

    return {
        "Net Return (%)":
            (final_equity / INITIAL_CAPITAL - 1)
            * 100,

        "Sharpe Ratio":
            r.mean() / r.std() * np.sqrt(252)
            if solvent and r.std() > 0
            else np.nan,

        "Max Drawdown (%)":
            result["Global_Drawdown"].min() * 100,

        "CVaR 95 (%)":
            cvar95(r) * 100,

        "Active CVaR 95 (%)":
            cvar95(r.loc[active]) * 100,

        "Exposure (%)":
            active.mean() * 100,

        "Max Leverage":
            result["Leverage"].max(),

        "Circuit Breakers":
            result["Circuit_Breaker"].sum(),

        "Auto Resumes":
            result["Auto_Resume"].sum(),

        "Cooldown Days":
            (result["Risk_Decision"]
             == "Cooldown").sum(),

        "Waiting Days":
            result["Risk_Decision"]
            .str.startswith("Waiting_").sum(),

        "Total Cost ($)":
            result["Trading_Cost"].sum(),

        "Final Equity ($)":
            final_equity
    }

# 13. Run comparative experiments
Path("reports/recovery_ledgers").mkdir(
    parents=True, exist_ok=True
)

Path("reports/figures").mkdir(
    parents=True, exist_ok=True
)

summary = []
equity_curves = {}

for strategy in strategies:

    for mode, enabled in [
        ("Full_Risk_Control", False),
        ("Auto_Recovery", True)
    ]:

        result = run_backtest(
            positions[strategy],
            enable_recovery=enabled
        )

        metrics = calculate_metrics(result)

        metrics["Strategy"] = strategy
        metrics["Mode"] = mode

        summary.append(metrics)

        name = f"{strategy}_{mode}"

        equity_curves[name] = result["Equity"]

        result.to_csv(
            f"reports/recovery_ledgers/{name}.csv"
        )

# 14. Construct comparison report
summary = pd.DataFrame(summary).set_index([
    "Strategy", "Mode"
])

equity_df = pd.DataFrame(equity_curves)

# Verify the original risk-control benchmark
old = pd.read_csv(
    "reports/risk_control_metrics.csv",
    index_col=[0, 1]
)

for strategy in strategies:

    key = (strategy, "Full_Risk_Control")

    assert np.isclose(
        summary.loc[key, "Final Equity ($)"],
        old.loc[key, "Final Equity ($)"]
    ), f"Baseline mismatch: {strategy}"

print("Previous risk-control benchmark: PASS")

print("\n===== AUTO RECOVERY ENGINE =====")

print("Drawdown limit:", DRAWDOWN_LIMIT)
print("Cooldown days:", COOLDOWN_DAYS)

print("\n===== PERFORMANCE COMPARISON =====")

print(summary[[
    "Net Return (%)",
    "Sharpe Ratio",
    "Max Drawdown (%)",
    "Exposure (%)",
    "Final Equity ($)"
]].round(4).to_string())

print("\n===== RECOVERY STATISTICS =====")

print(summary[[
    "Circuit Breakers",
    "Auto Resumes",
    "Cooldown Days",
    "Waiting Days",
    "CVaR 95 (%)",
    "Active CVaR 95 (%)"
]].round(4).to_string())

# 15. Save research results
summary.to_csv(
    "reports/auto_recovery_metrics.csv"
)

equity_df.to_csv(
    "reports/auto_recovery_equity.csv"
)

# 16. Plot equity curves
fig, axes = plt.subplots(
    3, 2, figsize=(16, 14)
)

for ax, strategy in zip(
    axes.flatten(), strategies
):

    for mode in [
        "Full_Risk_Control",
        "Auto_Recovery"
    ]:

        name = f"{strategy}_{mode}"

        ax.plot(
            prices["Exit_Date"],
            equity_df[name],
            label=mode
        )

    ax.axhline(
        INITIAL_CAPITAL,
        linestyle=":",
        color="gray"
    )

    ax.set_title(strategy)
    ax.set_ylabel("Account Equity ($)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

plt.suptitle(
    "MNQ Automatic Recovery Engine",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_Auto_Recovery.png",
    dpi=300
)

plt.close()

print("\nAuto recovery analysis completed.")
