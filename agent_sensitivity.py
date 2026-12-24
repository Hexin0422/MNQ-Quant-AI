
import json
import numpy as np

from agent_simulation import run_monte_carlo


def run_capital_sensitivity(
    strategy,
    capital_levels,
    n_simulations
):

    # 1. Validate experiment parameters

    if not isinstance(capital_levels, list):
        return {
            "error": "Capital levels must be a list."
        }

    if not 2 <= len(capital_levels) <= 8:
        return {
            "error": "Provide 2 to 8 capital levels."
        }

    for capital in capital_levels:

        if (
            type(capital) not in (int, float)
            or not np.isfinite(capital)
            or not 1000 <= capital <= 10000000
        ):

            return {
                "error": "Invalid capital level."
            }

    capital_levels = sorted(
        set(float(c) for c in capital_levels)
    )

    if len(capital_levels) < 2:
        return {
            "error": "Capital levels must be distinct."
        }

    if type(n_simulations) is not int or not (
        100 <= n_simulations <= 2000
    ):
        return {
            "error": "Use 100 to 2000 paths per experiment."
        }

    # 2. Initialize experiment containers

    results = []
    comparisons = []
    reference_config = None

    # 3. Run controlled experiments

    for capital in capital_levels:

        groups = {}

        for recovery in [False, True]:

            result = run_monte_carlo(
                strategy=strategy,
                capital=capital,
                n_simulations=n_simulations,
                recovery=recovery
            )

            if "error" in result:
                return result

            # Verify shared experiment configuration
            config = {
                key: result[key]
                for key in [
                    "strategy",
                    "simulations",
                    "horizon_days",
                    "block_size",
                    "random_seed",
                    "start_price",
                    "data_end_date",
                    "risk_configuration"
                ]
            }

            if reference_config is None:

                reference_config = config

            elif config != reference_config:

                return {
                    "error": "Experiment consistency failed."
                }

            p = result["performance"]
            r = result["risk"]

            row = {
                "capital": capital,

                "auto_recovery": recovery,

                "mean_return_pct":
                    p["mean_return_pct"],

                "median_return_pct":
                    p["median_return_pct"],

                "loss_probability_pct":
                    p["loss_probability_pct"],

                "median_drawdown_pct":
                    p["median_max_drawdown_pct"],

                "severe_drawdown_probability_pct":
                    p["drawdown_over_30_probability_pct"],

                "tail_mean_return_pct":
                    p["tail_mean_return_5_pct"],

                "floor_hit_probability_pct":
                    r["floor_hit_probability_pct"],

                "no_trade_probability_pct":
                    r["no_trade_probability_pct"],

                "median_exposure_pct":
                    r["median_exposure_pct"],

                "median_final_equity":
                    p["equity_p50"]
            }

            results.append(row)

            groups[recovery] = row

        # 4. Compare recovery effects by capital

        control = groups[False]
        treatment = groups[True]

        comparisons.append({

            "capital": capital,

            "mean_return_effect_pp":
                treatment["mean_return_pct"]
                - control["mean_return_pct"],

            "loss_probability_effect_pp":
                treatment["loss_probability_pct"]
                - control["loss_probability_pct"],

            "drawdown_improvement_pp":
                treatment["median_drawdown_pct"]
                - control["median_drawdown_pct"],

            "severe_drawdown_effect_pp":
                treatment[
                    "severe_drawdown_probability_pct"
                ]
                - control[
                    "severe_drawdown_probability_pct"
                ],

            "tail_return_improvement_pp":
                treatment["tail_mean_return_pct"]
                - control["tail_mean_return_pct"],

            "exposure_change_pp":
                treatment["median_exposure_pct"]
                - control["median_exposure_pct"]
        })

    # 5. Return complete sensitivity report

    return {

        "experiment":
            "Capital Sensitivity Analysis",

        "methodology":
            "Controlled Monte Carlo experiments "
            "with common random numbers",

        "strategy": strategy,

        "capital_levels": capital_levels,

        "simulations_per_experiment":
            n_simulations,

        "total_experiments":
            len(results),

        "total_path_executions":
            len(results) * n_simulations,

        "experiment_consistency": "PASS",

        "controlled_configuration":
            reference_config,

        "results": results,

        "recovery_effects_by_capital":
            comparisons,

        "interpretation_rules": [

            "Compare results across capital levels.",

            "Higher capital may change leverage "
            "and risk-rule eligibility.",

            "Zero return with zero exposure "
            "does not indicate strategy robustness.",

            "Recovery effects are calculated as "
            "treatment minus control.",

            "pp means percentage points.",

            "Severe drawdown means a drawdown "
            "of at least 30 percent."
        ],

        "limitations": [

            "Historical block bootstrap simulation.",

            "Results are conditional on historical "
            "data and selected model assumptions.",

            "Shared random paths are not independent "
            "experiments across capital levels.",

            "Only capital and recovery settings "
            "are varied in this experiment.",

            "No confidence intervals are calculated "
            "for the sensitivity comparisons.",

            "No independent untouched holdout.",

            "Results are not recommendations "
            "for actual account funding."
        ]
    }


# 6. Independent test

if __name__ == "__main__":

    result = run_capital_sensitivity(

        strategy="Expanding_Single",

        capital_levels=[
            10000,
            20000,
            30000,
            35000,
            50000
        ],

        n_simulations=1000
    )

    print(json.dumps(
        result,
        indent=4,
        allow_nan=False
    ))

    print("\nSensitivity analysis completed.")
