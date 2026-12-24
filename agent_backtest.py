
import json
import numpy as np
import pandas as pd

from pathlib import Path
import monte_carlo as mc

BASE_DIR = Path(__file__).resolve().parent


def run_historical_backtest(
    strategy,
    capital,
    recovery
):

    # 1. Validate parameters

    if strategy not in mc.strategies:
        return {"error": "Unknown strategy"}

    if (
        type(capital) not in (int, float)
        or not np.isfinite(capital)
        or not 1000 <= capital <= 10000000
    ):
        return {"error": "Invalid initial capital"}

    if type(recovery) is not bool:
        return {"error": "Invalid recovery setting"}

    # 2. Prepare chronological historical path

    signal = mc.positions[strategy].to_numpy()

    n_periods = len(mc.open_prices)

    if len(signal) != n_periods:
        return {"error": "Signal alignment failed"}

    indices = np.arange(
        n_periods
    ).reshape(1, -1)

    start_price = float(mc.open_prices[0])

    # 3. Execute historical replay

    result = mc.simulate(
        indices,
        signal,
        start_price,
        recovery=recovery,
        replay=True,
        initial_capital=float(capital)
    )

    # 4. Extract equity results

    equity = np.asarray(
        result["Equity_Paths"][0],
        dtype=float
    )

    final_equity = float(
        result["Final_Equity"][0]
    )

    max_drawdown = float(
        result["Max_Drawdown"][0] * 100
    )

    if not np.isclose(equity[0], capital):
        return {
            "error": "Initial equity mismatch"
        }

    if not np.isclose(equity[-1], final_equity):
        return {
            "error": "Final equity mismatch"
        }

    net_return = (
        final_equity / capital - 1
    ) * 100

    # 5. Calculate annualized return

    annual_return = (
        (
            final_equity / capital
        ) ** (252 / n_periods) - 1
    ) * 100 if final_equity > 0 else None

    # 6. Retrieve historical date information

    ledger = pd.read_csv(
        BASE_DIR / "reports"
        / "futures_trades"
        / f"{strategy}.csv"
    )

    if len(ledger) != n_periods:
        return {
            "error": "Historical ledger length mismatch"
        }

    # 7. Return structured research results

    return {

        "experiment":
            "Dynamic Historical Backtest",

        "methodology":
            "Chronological historical replay "
            "with integer futures contracts",

        "strategy": strategy,

        "initial_capital": float(capital),

        "auto_recovery": recovery,

        "historical_periods": n_periods,

        "start_date":
            str(ledger["Date"].iloc[0]),

        "end_date":
            str(ledger["Exit_Date"].iloc[-1]),

        "start_price": start_price,

        "performance": {

            "net_return_pct":
                float(net_return),

            "annualized_return_pct":
                annual_return,

            "max_drawdown_pct":
                max_drawdown,

            "final_equity":
                final_equity,

            "net_profit":
                final_equity - capital,

            "minimum_equity":
                float(equity.min()),

            "maximum_equity":
                float(equity.max())
        },

        "risk": {

            "floor_hit":
                bool(result["Floor_Hit"][0]),

            "active_days":
                int(result["Active_Days"][0]),

            "exposure_pct":
                float(
                    result["Active_Days"][0]
                    / n_periods * 100
                ),

            "circuit_breakers":
                int(result["Breakers"][0]),

            "automatic_resumes":
                int(result["Resumes"][0])
        },

        "risk_configuration": {

            "maximum_leverage":
                mc.MAX_LEVERAGE,

            "daily_risk_budget":
                mc.RISK_BUDGET,

            "minimum_equity_threshold":
                mc.MIN_EQUITY,

            "drawdown_limit":
                mc.DRAWDOWN_LIMIT,

            "cooldown_days":
                mc.COOLDOWN_DAYS,

            "transaction_cost_per_side":
                mc.COST_PER_SIDE
        },

        "limitations": [

            "Historical simulation, not live trading.",

            "Previously generated strategy signals "
            "are reused rather than retrained.",

            "Continuous futures prices.",

            "Unverified contract roll execution.",

            "Hypothetical transaction costs.",

            "No intraday liquidation modeling.",

            "No independent untouched holdout."
        ]
    }


# 8. Independent validation

if __name__ == "__main__":

    reference = pd.read_csv(
        BASE_DIR / "reports"
        / "auto_recovery_metrics.csv",
        index_col=[0, 1]
    )

    # Reproduce previous historical experiments

    for recovery in [False, True]:

        mode = (
            "Auto_Recovery"
            if recovery
            else "Full_Risk_Control"
        )

        result = run_historical_backtest(
            strategy="Expanding_Single",
            capital=10000,
            recovery=recovery
        )

        if "error" in result:
            raise RuntimeError(result["error"])

        expected = float(
            reference.loc[
                ("Expanding_Single", mode),
                "Final Equity ($)"
            ]
        )

        actual = result[
            "performance"
        ]["final_equity"]

        assert np.isclose(
            expected,
            actual,
            atol=0.0001,
            rtol=0
        ), f"Replay mismatch: {mode}"

        print(
            f"Historical replay: {mode} PASS"
        )

    # Run a new customized experiment

    result = run_historical_backtest(
        strategy="Expanding_Single",
        capital=35000,
        recovery=True
    )

    if "error" in result:
        raise RuntimeError(result["error"])

    print(json.dumps(
        result,
        indent=4,
        allow_nan=False
    ))

    print("\nDynamic backtest completed.")
