from agent_backtest import run_historical_backtest
from agent_sensitivity import run_capital_sensitivity
from agent_experiments import compare_recovery
from agent_inference import infer_recovery_effect
from agent_simulation import run_monte_carlo
import pandas as pd
import numpy as np
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


# 1. Market analysis tool
def get_market_summary():

    df = pd.read_csv(
        BASE_DIR / "data/raw/MNQ_daily.csv",
        parse_dates=["Date"]
    ).sort_values("Date")

    returns = df["Close"].pct_change(
        fill_method=None
    ).dropna()

    return {
        "instrument": "MNQ",
        "data_source": "Yahoo Finance",
        "data_type": "Historical continuous futures",
        "observations": len(df),
        "start_date": str(df["Date"].min().date()),
        "end_date": str(df["Date"].max().date()),
        "last_close": float(df["Close"].iloc[-1]),
        "daily_volatility_pct":
            float(returns.std() * 100),
        "annual_volatility_pct":
            float(returns.std() * np.sqrt(252) * 100),
        "recent_20_day_volatility_pct":
            float(returns.tail(20).std() * 100)
    }


# 2. Strategy comparison tool
def compare_strategies():

    df = pd.read_csv(
        BASE_DIR / "reports/futures_metrics.csv",
        index_col=0
    )

    df.index.name = "Strategy"

    columns = [
        "Net Return (%)",
        "Sharpe Ratio",
        "Max Drawdown (%)",
        "Max Leverage",
        "Final Equity ($)"
    ]

    result = df[columns].reset_index()

    return {
        "initial_capital": 10000,
        "simulation_type":
            "Historical integer contract simulation",
        "strategies": json.loads(
            result.to_json(orient="records")
        )
    }


# 3. Strategy risk analysis tool
def get_strategy_risk(strategy):

    df = pd.read_csv(
        BASE_DIR / "reports/risk_audit.csv",
        index_col=0
    )

    if strategy not in df.index:

        return {
            "error": "Unknown strategy",
            "available_strategies": df.index.tolist()
        }

    result = df.loc[strategy]

    return {
        "strategy": strategy,
        "risk_metrics": json.loads(
            result.to_json(date_format="iso")
        ),
        "interpretation":
            "Historical simulated risk, not a forecast."
    }


# 4. Capital adequacy calculator
def check_capital_adequacy(
    capital,
    price,
    daily_volatility_pct
):

    values = np.array([
        capital, price, daily_volatility_pct
    ], dtype=float)

    if (
        not np.isfinite(values).all()
        or capital <= 0
        or price <= 0
        or daily_volatility_pct < 0
    ):

        return {"error": "Invalid input parameters"}

    multiplier = 2
    max_leverage = 3.0
    risk_budget = 0.03
    min_equity = 5000
    entry_cost = 1.25

    notional = price * multiplier

    daily_vol = daily_volatility_pct / 100

    required_capital = max(
        min_equity,
        notional / max_leverage,
        notional * daily_vol / risk_budget
    ) + entry_cost

    allowed = capital >= required_capital

    available = capital - entry_cost

    leverage = (
        notional / available
        if available > 0 else None
    )

    return {
        "capital": capital,
        "market_price": price,
        "contract_notional": notional,
        "daily_volatility_pct": daily_volatility_pct,
        "estimated_leverage": leverage,
        "required_capital": required_capital,
        "capital_shortfall":
            max(0, required_capital - capital),
        "allowed_contracts": int(allowed),
        "decision": "ALLOW" if allowed else "BLOCK",
        "basis": "Hypothetical research risk rules"
    }


# 5. Data integrity audit tool
def get_data_audit():

    df = pd.read_csv(
        BASE_DIR / "reports/data_integrity_checks.csv"
    )

    anomalies = pd.read_csv(
        BASE_DIR / "reports/market_anomalies.csv"
    )

    return {
        "total_checks": len(df),
        "passed_checks":
            int((df["Status"] == "PASS").sum()),
        "failed_checks":
            int((df["Status"] == "FAIL").sum()),
        "flagged_observations": len(anomalies),
        "limitations": [
            "Continuous futures data",
            "Unverified contract roll transactions",
            "Unverified intraday execution timestamps",
            "No independent untouched holdout",
            "Hypothetical transaction costs"
        ]
    }


# 6. Tool registry
TOOLS = {
    "get_market_summary": get_market_summary,
    "compare_strategies": compare_strategies,
    "get_strategy_risk": get_strategy_risk,
    "check_capital_adequacy": check_capital_adequacy,
    "get_data_audit": get_data_audit,
    "run_monte_carlo": run_monte_carlo,
    "compare_recovery": compare_recovery,
    "infer_recovery_effect": infer_recovery_effect,
    "run_capital_sensitivity": run_capital_sensitivity,
    "run_historical_backtest": run_historical_backtest
}


# Register read-only forward research tools
from agent_forward import FORWARD_TOOLS

TOOLS.update(FORWARD_TOOLS)

# Register read-only broker tools
from agent_broker import (
    BROKER_FUNCTIONS,
    execute_broker_tool
)

def _make_broker_handler(name):
    def handler(**kwargs):
        return execute_broker_tool(name, kwargs)
    return handler

for _name in BROKER_FUNCTIONS:
    if _name in TOOLS:
        raise RuntimeError(
            f"Duplicate tool name: {_name}"
        )

    TOOLS[_name] = _make_broker_handler(_name)

# 7. Standardized tool execution
def execute_tool(name, arguments=None):

    if name not in TOOLS:

        return {
            "error": "Unknown tool",
            "available_tools": list(TOOLS.keys())
        }

    try:

        return TOOLS[name](**(arguments or {}))

    except Exception as error:

        return {
            "error": str(error)
        }


# 8. Test tools
if __name__ == "__main__":

    tests = [
        ("get_market_summary", {}),
        ("compare_strategies", {}),
        ("get_strategy_risk", {
            "strategy": "Expanding_Single"
        }),
        ("check_capital_adequacy", {
            "capital": 30000,
            "price": 27674.75,
            "daily_volatility_pct": 1.5
        }),
        ("get_data_audit", {})
    ]

    for name, arguments in tests:

        print(f"\n===== {name.upper()} =====")

        result = execute_tool(name, arguments)

        print(json.dumps(
            result,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        ))

    print("\nAgent tool layer test completed.")
