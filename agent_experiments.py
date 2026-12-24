
import json
from agent_simulation import run_monte_carlo


def compare_recovery(
    strategy,
    capital,
    n_simulations
):

    # 1. Run control group
    control = run_monte_carlo(
        strategy=strategy,
        capital=capital,
        n_simulations=n_simulations,
        recovery=False
    )

    if "error" in control:
        return control

    # 2. Run treatment group
    treatment = run_monte_carlo(
        strategy=strategy,
        capital=capital,
        n_simulations=n_simulations,
        recovery=True
    )

    if "error" in treatment:
        return treatment

    # 3. Verify experiment consistency
    controlled_variables = [
        "strategy",
        "initial_capital",
        "simulations",
        "horizon_days",
        "block_size",
        "random_seed",
        "start_price",
        "data_end_date",
        "risk_configuration"
    ]

    for variable in controlled_variables:

        if control[variable] != treatment[variable]:

            return {
                "error": "Experiment consistency failed",
                "variable": variable
            }

    # 4. Extract performance metrics
    c = control["performance"]
    t = treatment["performance"]

    cr = control["risk"]
    tr = treatment["risk"]

    # 5. Calculate treatment differences
    differences = {

        "mean_return_change_pp":
            t["mean_return_pct"]
            - c["mean_return_pct"],

        "median_return_change_pp":
            t["median_return_pct"]
            - c["median_return_pct"],

        "loss_probability_change_pp":
            t["loss_probability_pct"]
            - c["loss_probability_pct"],

        "median_drawdown_improvement_pp":
            t["median_max_drawdown_pct"]
            - c["median_max_drawdown_pct"],

        "severe_drawdown_probability_change_pp":
            t["drawdown_over_30_probability_pct"]
            - c["drawdown_over_30_probability_pct"],

        "tail_return_improvement_pp":
            t["tail_mean_return_5_pct"]
            - c["tail_mean_return_5_pct"],

        "median_final_equity_change_usd":
            t["equity_p50"]
            - c["equity_p50"],

        "downside_equity_p05_change_usd":
            t["equity_p05"]
            - c["equity_p05"],

        "floor_hit_probability_change_pp":
            tr["floor_hit_probability_pct"]
            - cr["floor_hit_probability_pct"],

        "no_trade_probability_change_pp":
            tr["no_trade_probability_pct"]
            - cr["no_trade_probability_pct"],

        "median_exposure_change_pp":
            tr["median_exposure_pct"]
            - cr["median_exposure_pct"]
    }

    # 6. Evaluate risk-return trade-offs
    evaluation = {

        "median_return_improved":
            differences[
                "median_return_change_pp"
            ] > 0,

        "median_drawdown_improved":
            differences[
                "median_drawdown_improvement_pp"
            ] > 0,

        "loss_probability_reduced":
            differences[
                "loss_probability_change_pp"
            ] < 0,

        "tail_risk_improved":
            differences[
                "tail_return_improvement_pp"
            ] > 0,

        "severe_drawdown_probability_reduced":
            differences[
                "severe_drawdown_probability_change_pp"
            ] < 0
    }

    # 7. Return comparative experiment report
    return {

        "experiment":
            "Controlled Recovery Comparison",

        "methodology":
            "Historical block bootstrap with "
            "common random numbers",

        "research_question":
            "Does automatic recovery improve "
            "simulated downside risk, and at "
            "what cost to returns?",

        "strategy": strategy,

        "initial_capital": capital,

        "simulations_per_group":
            n_simulations,

        "total_path_executions":
            n_simulations * 2,

        "experiment_consistency": "PASS",

        "control_group": {
            "recovery": False,
            "performance": c,
            "risk": cr
        },

        "treatment_group": {
            "recovery": True,
            "performance": t,
            "risk": tr
        },

        "differences": differences,

        "evaluation": evaluation,

        "interpretation_rules": [

            "Differences are treatment minus control.",

            "Positive drawdown improvement means "
            "a smaller absolute drawdown.",

            "Negative loss probability change "
            "means fewer simulated losing paths.",

            "Positive tail return improvement "
            "means less severe average tail losses.",

            "pp means percentage points."
        ],

        "limitations": [

            "Results are conditional on the selected "
            "historical sample and parameters.",

            "The two groups use shared random paths "
            "and are not independent samples.",

            "No statistical confidence intervals "
            "or significance tests are calculated.",

            "Simulated comparisons do not establish "
            "future trading effectiveness."
        ]
    }


# Independent experiment test
if __name__ == "__main__":

    result = compare_recovery(
        strategy="Expanding_Single",
        capital=35000,
        n_simulations=2000
    )

    print(json.dumps(
        result,
        indent=4,
        allow_nan=False
    ))

    print("\nComparative experiment completed.")
