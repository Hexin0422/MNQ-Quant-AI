
import json
import numpy as np
import monte_carlo as mc


# 1. Paired bootstrap confidence interval
def paired_bootstrap(
    differences,
    n_bootstrap=3000,
    seed=2026
):

    differences = np.asarray(
        differences, dtype=float
    )

    n = len(differences)

    rng = np.random.default_rng(seed)

    estimates = np.empty(n_bootstrap)

    for i in range(n_bootstrap):

        sample = rng.choice(
            differences,
            size=n,
            replace=True
        )

        estimates[i] = sample.mean()

    lower, upper = np.quantile(
        estimates, [0.025, 0.975]
    )

    estimate = float(differences.mean())

    if lower > 0:

        conclusion = "Positive effect"

    elif upper < 0:

        conclusion = "Negative effect"

    else:

        conclusion = "Effect uncertain"

    return {
        "estimate": estimate,
        "bootstrap_standard_error":
            float(estimates.std(ddof=1)),

        "ci_95_lower": float(lower),
        "ci_95_upper": float(upper),

        "ci_excludes_zero":
            bool(lower > 0 or upper < 0),

        "conclusion": conclusion
    }


# 2. Recovery mechanism inference
def infer_recovery_effect(
    strategy,
    capital,
    n_simulations
):

    # Validate parameters
    if strategy not in mc.strategies:

        return {"error": "Unknown strategy"}

    if not np.isfinite(capital) or not (
        1000 <= capital <= 10000000
    ):

        return {"error": "Invalid capital"}

    if type(n_simulations) is not int or not (
        100 <= n_simulations <= 5000
    ):

        return {"error": "Invalid simulation count"}

    # 3. Controlled experimental configuration
    horizon = 252
    block_size = 20
    seed = 42
    n_bootstrap = 3000

    start_price = float(mc.next_prices[-1])

    rng = np.random.default_rng(seed)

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

    signal = mc.positions[strategy].to_numpy()

    # 4. Control group
    control = mc.simulate(
        indices,
        signal,
        start_price,
        recovery=False,
        initial_capital=float(capital)
    )

    # 5. Treatment group
    treatment = mc.simulate(
        indices,
        signal,
        start_price,
        recovery=True,
        initial_capital=float(capital)
    )

    # 6. Extract paired observations
    c_return = (
        control["Final_Equity"] / capital - 1
    ) * 100

    t_return = (
        treatment["Final_Equity"] / capital - 1
    ) * 100

    c_dd = control["Max_Drawdown"] * 100

    t_dd = treatment["Max_Drawdown"] * 100

    # Paired return differences
    return_diff = t_return - c_return

    # Paired drawdown differences
    drawdown_diff = t_dd - c_dd

    # Paired loss indicators
    loss_diff = (
        (t_return < 0).astype(float)
        - (c_return < 0).astype(float)
    ) * 100

    # Paired severe drawdown indicators
    severe_diff = (
        (t_dd <= -30).astype(float)
        - (c_dd <= -30).astype(float)
    ) * 100

    # 7. Statistical inference
    effects = {

        "mean_return_effect_pp":
            paired_bootstrap(
                return_diff,
                n_bootstrap
            ),

        "mean_drawdown_effect_pp":
            paired_bootstrap(
                drawdown_diff,
                n_bootstrap
            ),

        "loss_probability_effect_pp":
            paired_bootstrap(
                loss_diff,
                n_bootstrap
            ),

        "severe_drawdown_effect_pp":
            paired_bootstrap(
                severe_diff,
                n_bootstrap
            )
    }

    # 8. Path-level comparisons
    path_comparison = {

        "return_improved_pct":
            float(
                (return_diff > 1e-8).mean() * 100
            ),

        "return_worsened_pct":
            float(
                (return_diff < -1e-8).mean() * 100
            ),

        "return_unchanged_pct":
            float(
                (np.abs(return_diff) <= 1e-8)
                .mean() * 100
            ),

        "drawdown_improved_pct":
            float(
                (drawdown_diff > 1e-8).mean() * 100
            ),

        "drawdown_worsened_pct":
            float(
                (drawdown_diff < -1e-8).mean() * 100
            )
    }

    # 9. Return structured inference results
    return {

        "experiment":
            "Paired Statistical Inference",

        "method":
            "Paired nonparametric percentile bootstrap",

        "strategy": strategy,

        "initial_capital": float(capital),

        "paired_simulations": n_simulations,

        "bootstrap_resamples": n_bootstrap,

        "confidence_level": 0.95,

        "simulation_seed": seed,

        "bootstrap_seed": 2026,

        "horizon_days": horizon,

        "block_size": block_size,

        "start_price": start_price,

        "data_end_date":
            str(mc.market.index.max().date()),

        "group_means": {
            "control_return_pct":
                float(c_return.mean()),

            "treatment_return_pct":
                float(t_return.mean())
        },

        "estimated_effects": effects,

        "path_comparison": path_comparison,

        "interpretation": [

            "Effects are treatment minus control.",

            "Positive return effect means "
            "higher mean simulated returns.",

            "Positive drawdown effect means "
            "smaller average drawdown magnitude.",

            "Negative loss probability effect "
            "means fewer losing paths.",

            "Negative severe drawdown effect "
            "means fewer severe drawdown paths."
        ],

        "limitations": [

            "Confidence intervals measure "
            "Monte Carlo sampling uncertainty "
            "conditional on historical data.",

            "They do not quantify future "
            "market uncertainty.",

            "Historical signals are resampled, "
            "not retrained.",

            "No correction for multiple comparisons.",

            "No independent untouched holdout.",

            "Results do not establish future "
            "trading effectiveness."
        ]
    }


# 10. Independent test
if __name__ == "__main__":

    result = infer_recovery_effect(
        strategy="Expanding_Single",
        capital=35000,
        n_simulations=2000
    )

    print(json.dumps(
        result,
        indent=4,
        allow_nan=False
    ))

    print("\nStatistical inference completed.")
