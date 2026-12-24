
import json

from forward_evaluation import (
    get_forward_performance
)


# ==================================================
# 1. Shared research context
# ==================================================

def research_context(result):

    return {

        "experiment":
            result["Experiment"],

        "evaluated_at_utc":
            result["Evaluated_At_UTC"],

        "mode":
            result["Mode"],

        "official_performance":
            False,

        "registered_predictions":
            result["Registered_Predictions"],

        "settled_predictions":
            result["Settled_Predictions"],

        "limitations":
            result["Limitations"]

    }


# ==================================================
# 2. Forward experiment status
# ==================================================

def get_forward_status():

    result = get_forward_performance()

    upcoming = [

        row for row in result["Prediction_Ledger"]

        if row["Status"] in (

            "WAITING_FOR_ENTRY",
            "ENTRY_CAPTURE_WINDOW"

        )

    ]

    return {

        **research_context(result),

        "settlement_coverage_pct":
            result["Settlement_Coverage_Pct"],

        "lifecycle_counts":
            result["Lifecycle_Counts"],

        "next_candidate_entry":

            upcoming[0]
            if upcoming
            else None,

        "message":

            "Waiting for settled observations."

            if result["Settled_Predictions"] == 0

            else "Shadow observations available."

    }


# ==================================================
# 3. Registered forward predictions
# ==================================================

def get_forward_predictions(limit=10):

    if type(limit) is not int or not 1 <= limit <= 50:

        raise ValueError(
            "limit must be an integer from 1 to 50."
        )

    result = get_forward_performance()

    records = result["Prediction_Ledger"]

    return {

        **research_context(result),

        "returned_predictions":
            min(limit, len(records)),

        "prediction_ledger":
            records[-limit:][::-1],

        "prediction_units":
            "Percent",

        "interpretation":
            "Registered model forecasts, "
            "not trading recommendations."

    }


# ==================================================
# 4. Forward portfolio performance
# ==================================================

def get_forward_portfolio():

    result = get_forward_performance()

    return {

        **research_context(result),

        "portfolio_metrics":
            result["Portfolio_Metrics"],

        "equity_curve_recent":
            result["Equity_Curve"][-30:],

        "equity_basis":
            "Settled equity, not mark-to-market.",

        "performance_available":
            result["Settled_Predictions"] > 0,

        "comparison_note":
            "All accounts are independent "
            "shadow research experiments."

    }


# ==================================================
# 5. Forward prediction performance
# ==================================================

def get_forward_model_performance():

    result = get_forward_performance()

    return {

        **research_context(result),

        "model_metrics":
            result["Model_Metrics"],

        "recent_completed_predictions":
            result["Completed_Predictions"][-20:],

        "completed_return_units":
            "Decimal returns",

        "benchmark":
            "Expanding_Mean",

        "performance_available":
            result["Settled_Predictions"] > 0,

        "interpretation":

            "Insufficient observations "
            "to evaluate prediction accuracy."

            if result["Settled_Predictions"] == 0

            else

            "Descriptive forward performance "
            "based on settled proxy observations."

    }


# ==================================================
# 6. Model drift monitoring
# ==================================================

def get_forward_drift():

    result = get_forward_performance()

    return {

        **research_context(result),

        "drift_monitor":
            result["Drift_Monitor"],

        "window_size":
            30,

        "required_observations":
            60,

        "rmse_ratio_threshold":
            1.25,

        "formal_statistical_test":
            False,

        "interpretation":
            "An error-increase alert is descriptive "
            "and does not establish statistically "
            "significant model drift."

    }


# ==================================================
# 7. Forward tool registry
# ==================================================

FORWARD_TOOLS = {

    "get_forward_status":
        get_forward_status,

    "get_forward_predictions":
        get_forward_predictions,

    "get_forward_portfolio":
        get_forward_portfolio,

    "get_forward_model_performance":
        get_forward_model_performance,

    "get_forward_drift":
        get_forward_drift

}


# ==================================================
# 8. Tool integration tests
# ==================================================

def self_test():

    print("=" * 60)

    print("FORWARD AGENT TOOL TEST")

    print("=" * 60)

    for name, function in FORWARD_TOOLS.items():

        result = function()

        assert isinstance(result, dict)

        assert result["experiment"] == "MNQ_FORWARD_V2"

        assert result["official_performance"] is False

        assert "limitations" in result

        # Verify JSON compatibility for AI tool output
        json.dumps(
            result,
            allow_nan=False
        )

        print(f"PASS: {name}")

    try:

        get_forward_predictions(limit=0)

    except ValueError:

        print("PASS: Invalid prediction limit rejected")

    else:

        raise AssertionError(
            "Invalid limit was accepted."
        )

    print("\nAll forward agent tool checks passed.")

    print("Database access: Read-only")

    print("No OpenAI API calls submitted.")


# ==================================================
# 9. Main entry
# ==================================================

if __name__ == "__main__":

    self_test()

    print("\n===== FORWARD STATUS PREVIEW =====")

    print(
        json.dumps(
            get_forward_status(),
            indent=4,
            allow_nan=False
        )
    )
