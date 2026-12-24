
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Configuration
INITIAL_CAPITAL = 10000
MIN_EQUITY = 5000
CONFIDENCE = 0.95
MULTIPLIER = 2
COST_PER_SIDE = 1.25

trade_dir = Path("reports/futures_trades")

files = sorted(trade_dir.glob("*.csv"))

if not files:
    raise RuntimeError("No futures trade ledgers found.")

# 2. Historical VaR and Expected Shortfall
def historical_risk(returns, confidence):

    losses = -np.asarray(returns.dropna())

    if len(losses) == 0:
        return np.nan, np.nan

    var = np.quantile(losses, confidence)

    tail_count = max(
        1,
        int(np.ceil(len(losses) * (1 - confidence)))
    )

    worst_losses = np.sort(losses)[-tail_count:]

    cvar = worst_losses.mean()

    return var, cvar

# 3. Audit each strategy
records = []

for file in files:

    name = file.stem

    df = pd.read_csv(
        file,
        parse_dates=["Date", "Exit_Date"],
        index_col="Date"
    ).sort_index()

    # Validate unique trading dates
    assert df.index.is_unique

    # Check contract-based PnL
    expected_pnl = (
        df["Contracts"]
        * (df["Exit_Price"] - df["Entry_Price"])
        * MULTIPLIER
    )

    assert np.allclose(
        expected_pnl,
        df["Gross_PnL"]
    ), f"{name}: Gross PnL mismatch"

    # Check transaction costs
    assert np.allclose(
        df["Turnover"] * COST_PER_SIDE,
        df["Trading_Cost"]
    ), f"{name}: Trading cost mismatch"

    # Check net profit
    assert np.allclose(
        df["Gross_PnL"] - df["Trading_Cost"],
        df["Net_PnL"]
    ), f"{name}: Net PnL mismatch"

    # Check account equity
    expected_equity = (
        INITIAL_CAPITAL
        + df["Net_PnL"].cumsum()
    )

    assert np.allclose(
        expected_equity,
        df["Equity"]
    ), f"{name}: Equity mismatch"

    # Check daily return
    valid = df["Equity_Start"] > 0

    returns = (
        df.loc[valid, "Net_PnL"]
        / df.loc[valid, "Equity_Start"]
    )

    assert np.allclose(
        returns,
        df.loc[valid, "Daily_Return"]
    ), f"{name}: Return mismatch"

    # Historical risk metrics
    var95, cvar95 = historical_risk(
        returns, CONFIDENCE
    )

    worst_date = df["Net_PnL"].idxmin()

    blocked = df.loc[df["Margin_Blocked"] == True]

    first_blocked = (
        blocked.index.min()
        if not blocked.empty else pd.NaT
    )

    records.append({
        "Strategy": name,

        "Ledger_Audit": "PASS",

        "Daily VaR 95 (%)":
            var95 * 100,

        "Daily CVaR 95 (%)":
            cvar95 * 100,

        "Worst Daily Return (%)":
            returns.min() * 100,

        "Worst Daily PnL ($)":
            df["Net_PnL"].min(),

        "Worst PnL Exit Date":
            df.loc[worst_date, "Exit_Date"],

        "Max Drawdown (%)":
            df["Drawdown"].min() * 100,

        "Average Leverage":
            df["Leverage"].mean(),

        "Max Leverage":
            df["Leverage"].max(),

        "Days Leverage Above 3x":
            (df["Leverage"] > 3).sum(),

        "Days Below Equity Floor":
            (df["Equity"] < MIN_EQUITY).sum(),

        "Margin Blocked Days":
            len(blocked),

        "First Blocked Date":
            first_blocked,

        "Final Equity ($)":
            df["Equity"].iloc[-1]
    })

# 4. Construct risk report
results = pd.DataFrame(records).set_index(
    "Strategy"
)

results = results.sort_values(
    "Daily CVaR 95 (%)"
)

print("===== RISK AUDIT =====")
print("Strategies audited:", len(results))

print("\n===== TAIL RISK METRICS =====")

print(results[[
    "Ledger_Audit",
    "Daily VaR 95 (%)",
    "Daily CVaR 95 (%)",
    "Worst Daily Return (%)",
    "Worst Daily PnL ($)",
    "Max Drawdown (%)"
]].round(4).to_string())

print("\n===== LEVERAGE AND EQUITY RISK =====")

print(results[[
    "Average Leverage",
    "Max Leverage",
    "Days Leverage Above 3x",
    "Days Below Equity Floor",
    "Margin Blocked Days",
    "First Blocked Date",
    "Final Equity ($)"
]].round(4).to_string())

# 5. Save risk report
Path("reports/figures").mkdir(
    parents=True,
    exist_ok=True
)

results.to_csv("reports/risk_audit.csv")

# 6. Plot VaR and CVaR
results[[
    "Daily VaR 95 (%)",
    "Daily CVaR 95 (%)"
]].plot(
    kind="bar",
    figsize=(14, 7)
)

plt.title("MNQ Historical Tail Risk Comparison")
plt.xlabel("Strategy")
plt.ylabel("Daily Loss (%)")
plt.xticks(rotation=30, ha="right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/MNQ_Tail_Risk.png",
    dpi=300
)

plt.close()

print("\nRisk audit completed successfully.")
