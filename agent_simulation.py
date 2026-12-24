
import numpy as np
import monte_carlo as mc


def run_monte_carlo(
    strategy,
    capital,
    n_simulations,
    recovery
):

    # 1. Validate input parameters
    if strategy not in mc.strategies:

        return {
            "error": "Unknown strategy",
            "available_strategies": mc.strategies
        }

    if not np.isfinite(capital) or not (
        1000 <= capital <= 10000000
    ):

        return {
            "error": "Capital must be between "
                     "1000 and 10000000 USD."
        }

    if type(n_simulations) is not int or not (
        100 <= n_simulations <= 5000
    ):

        return {
            "error": "Simulations must be an "
                     "integer between 100 and 5000."
        }

    if type(recovery) is not bool:

        return {
            "error": "Recovery must be true or false."
        }

    # 2. Experiment configuration
    horizon = 252
    block_size = 20
    seed = 42

    start_price = float(mc.next_prices[-1])

    rng = np.random.default_rng(seed)

    # 3. Generate new bootstrap samples
    n_blocks = int(
        np.ceil(horizon / block_size)
    )

    starts = rng.integers(
        0,
        len(mc.data) - block_size + 1,
        size=(n_simulations, n_blocks)
    )

    indices = (
        starts[:, :, None]
        + np.arange(block_size)
    ).reshape(n_simulations, -1)

    indices = indices[:, :horizon]

    # 4. Retrieve historical strategy signals
    signal = mc.positions[strategy].to_numpy()

    # 5. Execute new simulation
    result = mc.simulate(
        indices,
        signal,
        start_price,
        recovery=recovery,
        initial_capital=float(capital)
    )

    # 6. Calculate performance metrics
    final = result["Final_Equity"]

    returns = (
        final / capital - 1
    ) * 100

    drawdowns = (
        result["Max_Drawdown"] * 100
    )

    q05, q50, q95 = np.quantile(
        final, [0.05, 0.50, 0.95]
    )

    tail_count = max(
        1, int(np.ceil(n_simulations * 0.05))
    )

    tail_returns = np.sort(
        returns
    )[:tail_count]

    # 7. Return structured JSON-compatible results
    return {
        "experiment": "Dynamic Monte Carlo",
        "strategy": strategy,
        "initial_capital": float(capital),
        "simulations": n_simulations,
        "horizon_days": horizon,
        "block_size": block_size,
        "random_seed": seed,
        "start_price": start_price,

        "start_price_basis":
            "Last historical exit open",

        "data_end_date":
            str(mc.market.index.max().date()),

        "auto_recovery": recovery,

        "performance": {

            "mean_return_pct":
                float(returns.mean()),

            "median_return_pct":
                float(np.median(returns)),

            "loss_probability_pct":
                float((returns < 0).mean() * 100),

            "median_max_drawdown_pct":
                float(np.median(drawdowns)),

            "drawdown_over_30_probability_pct":
                float((drawdowns <= -30).mean() * 100),

            "equity_p05":
                float(q05),

            "equity_p50":
                float(q50),

            "equity_p95":
                float(q95),

            "tail_mean_return_5_pct":
                float(tail_returns.mean())
        },

        "risk": {

            "floor_hit_probability_pct":
                float(result["Floor_Hit"].mean() * 100),

            "no_trade_probability_pct":
                float(
                    (result["Active_Days"] == 0)
                    .mean() * 100
                ),

            "median_exposure_pct":
                float(
                    np.median(result["Active_Days"])
                    / horizon * 100
                ),

            "mean_circuit_breakers":
                float(result["Breakers"].mean()),

            "mean_auto_resumes":
                float(result["Resumes"].mean())
        },

        "risk_configuration": {
            "max_leverage": mc.MAX_LEVERAGE,
            "daily_risk_budget": mc.RISK_BUDGET,
            "minimum_equity": mc.MIN_EQUITY,
            "drawdown_limit": mc.DRAWDOWN_LIMIT,
            "cooldown_days": mc.COOLDOWN_DAYS,
            "cost_per_side": mc.COST_PER_SIDE
        },

        "limitations": [
            "Historical block bootstrap simulation",
            "Historical signals are resampled, not retrained",
            "Continuous futures data",
            "Hypothetical trading costs",
            "No verified contract rolls",
            "No intraday liquidation modeling",
            "Not a forecast of future profitability"
        ]
    }


# 8. Independent tool test
if __name__ == "__main__":

    import json

    result = run_monte_carlo(
        strategy="Expanding_Single",
        capital=35000,
        n_simulations=2000,
        recovery=True
    )

    print(json.dumps(
        result,
        indent=4,
        allow_nan=False
    ))

    print("\nDynamic simulation test completed.")
