from forward_rollover import (
    verify_rollover,
    ROLLOVER_DATE
)

from forward_contracts import plan_contract
import sys
import json
import sqlite3
import numpy as np
import pandas as pd

from contextlib import closing

from forward_registry import DB_PATH

from forward_v2 import EXPERIMENT_ID

from forward_portfolio import INITIAL_CAPITAL

from forward_ledger import STRATEGIES

from forward_execution import (
    verify_execution,
    EVIDENCE_TYPE,
    ENTRY_WINDOW_MINUTES,
    EXIT_WINDOW_HOURS,
    CONTRACT_EXPIRY
)


# ==================================================
# 1. Evaluation configuration
# ==================================================

MODELS = [
    "Expanding_Mean",
    "Expanding_Single"
]

DRIFT_WINDOW = 30

DRIFT_RATIO = 1.25


# ==================================================
# 2. Read-only database connection
# ==================================================

def connect_readonly():

    if not DB_PATH.is_file():

        raise FileNotFoundError(DB_PATH)

    conn = sqlite3.connect(
        DB_PATH.resolve().as_uri() + "?mode=ro",
        uri=True,
        timeout=30
    )

    conn.row_factory = sqlite3.Row

    conn.execute("PRAGMA query_only = ON")

    return conn


# ==================================================
# 3. Prediction performance metrics
# ==================================================

def prediction_metrics(actual, predicted):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    if actual.shape != predicted.shape:

        raise ValueError(
            "Prediction and actual shapes differ."
        )

    if not (
        np.isfinite(actual).all()
        and np.isfinite(predicted).all()
    ):

        raise ValueError(
            "Non-finite prediction observations."
        )

    n = len(actual)

    if n == 0:

        return {
            "Observations": 0,
            "RMSE (%)": None,
            "MAE (%)": None,
            "Bias (%)": None,
            "Direction Accuracy (%)": None
        }

    error = predicted - actual

    return {

        "Observations": n,

        "RMSE (%)":
            float(
                np.sqrt(np.mean(error ** 2))
                * 100
            ),

        "MAE (%)":
            float(
                np.mean(np.abs(error))
                * 100
            ),

        "Bias (%)":
            float(
                np.mean(error) * 100
            ),

        "Direction Accuracy (%)":
            float(
                np.mean(
                    (actual > 0)
                    == (predicted > 0)
                ) * 100
            )

    }


# ==================================================
# 4. Matched benchmark comparison
# ==================================================

def relative_skill(
    actual,
    predicted,
    benchmark
):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    benchmark = np.asarray(
        benchmark,
        dtype=float
    )

    if len(actual) == 0:

        return None

    model_sse = np.sum(
        (actual - predicted) ** 2
    )

    benchmark_sse = np.sum(
        (actual - benchmark) ** 2
    )

    if benchmark_sse <= 0:

        return None

    return float(
        1 - model_sse / benchmark_sse
    )


# ==================================================
# 5. Descriptive model drift monitoring
# ==================================================

def drift_monitor(actual, predicted):

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    required = DRIFT_WINDOW * 2

    if len(actual) < required:

        return {

            "Status":
                "INSUFFICIENT_DATA",

            "Available_Observations":
                len(actual),

            "Required_Observations":
                required,

            "Previous_RMSE_Pct":
                None,

            "Recent_RMSE_Pct":
                None,

            "RMSE_Ratio":
                None

        }

    error = actual - predicted

    previous = error[
        -required:-DRIFT_WINDOW
    ]

    recent = error[
        -DRIFT_WINDOW:
    ]

    previous_rmse = float(
        np.sqrt(np.mean(previous ** 2))
    )

    recent_rmse = float(
        np.sqrt(np.mean(recent ** 2))
    )

    if previous_rmse <= 1e-12:

        ratio = None

        status = "UNDEFINED_RATIO"

    else:

        ratio = (
            recent_rmse / previous_rmse
        )

        status = (

            "ERROR_INCREASE_ALERT"

            if ratio >= DRIFT_RATIO

            else "NO_THRESHOLD_BREACH"

        )

    return {

        "Status": status,

        "Available_Observations":
            len(actual),

        "Window_Size":
            DRIFT_WINDOW,

        "Previous_RMSE_Pct":
            previous_rmse * 100,

        "Recent_RMSE_Pct":
            recent_rmse * 100,

        "RMSE_Ratio":
            ratio,

        "Alert_Threshold":
            DRIFT_RATIO,

        "Interpretation":
            "Descriptive monitoring only; "
            "not a formal statistical drift test."

    }


# ==================================================
# 6. Validate stored execution evidence
# ==================================================

def validate_event(
    event,
    prediction,
    protocol_hash,
    expected_type
):

    payload = json.loads(
        event["payload_json"]
    )

    if event["event_type"] != expected_type:

        raise RuntimeError(
            "Unexpected event type."
        )

    if payload.get(
        "evidence_type"
    ) != EVIDENCE_TYPE:

        raise RuntimeError(
            "Unexpected execution evidence."
        )

    if payload.get(
        "execution_protocol_hash"
    ) != protocol_hash:

        raise RuntimeError(
            "Execution protocol mismatch."
        )

    if payload.get(
        "official_scoring_eligible"
    ) is not False:

        raise RuntimeError(
            "Unexpected scoring eligibility."
        )

    evidence = payload["price_evidence"]

    timestamp_field = (

        "entry_time_utc"

        if expected_type == "ENTRY"

        else "exit_time_utc"

    )

    expected_time = pd.Timestamp(
        prediction[timestamp_field]
    )

    observed_time = pd.Timestamp(
        evidence["bar_time_utc"]
    )

    if expected_time != observed_time:

        raise RuntimeError(
            "Execution timestamp mismatch."
        )

    if evidence.get("verified_fill") is not False:

        raise RuntimeError(
            "Unexpected fill status."
        )

    if payload["contract"] != evidence["contract"]:

        raise RuntimeError(
            "Contract identity mismatch."
        )

    price = float(
        evidence["proxy_price"]
    )

    field = (

        "entry_price"

        if expected_type == "ENTRY"

        else "exit_price"

    )

    if (
        not np.isfinite(price)
        or price <= 0
        or float(payload[field]) != price
    ):

        raise RuntimeError(
            "Invalid stored proxy price."
        )

    return payload


# ==================================================
# 7. Prediction lifecycle classification
# ==================================================

def prediction_status(
    row,
    events,
    now
):

    if "SETTLEMENT" in events:

        return "SHADOW_SETTLED"

    entry = pd.Timestamp(
        row["entry_time_utc"]
    )

    exit_time = pd.Timestamp(
        row["exit_time_utc"]
    )

    if "ENTRY" in events:

        deadline = (
            exit_time
            + pd.Timedelta(
                hours=EXIT_WINDOW_HOURS
            )
        )

        if now > deadline:

            return "SETTLEMENT_OVERDUE"

        if now < exit_time:

            return "SHADOW_OPEN"

        return "WAITING_FOR_SETTLEMENT"

    try:

        plan_contract(
            row["entry_date"],
            row["exit_date"]
        )

    except (ValueError, RuntimeError):

        return "CONTRACT_EXPIRY_BLOCK"

    if now < entry:

        return "WAITING_FOR_ENTRY"

    if now <= entry + pd.Timedelta(
        minutes=ENTRY_WINDOW_MINUTES
    ):

        return "ENTRY_CAPTURE_WINDOW"

    return "ENTRY_WINDOW_MISSED"


# ==================================================
# 8. Portfolio performance statistics
# ==================================================

def portfolio_metrics(records):

    if not records:

        return {

            "Settled Intervals": 0,

            "Final Equity ($)":
                INITIAL_CAPITAL,

            "Net PnL ($)": 0.0,

            "Net Return (%)": 0.0,

            "Max Drawdown (%)": None,

            "Trading Cost ($)": 0.0,

            "Exposure (%)": None,

            "Circuit Breakers": 0,

            "Auto Resumes": 0

        }

    equity = np.asarray(

        [INITIAL_CAPITAL]
        + [
            row["Equity"]
            for row in records
        ],

        dtype=float

    )

    peak = np.maximum.accumulate(
        equity
    )

    drawdown = equity / peak - 1

    return {

        "Settled Intervals":
            len(records),

        "Final Equity ($)":
            float(equity[-1]),

        "Net PnL ($)":
            float(
                equity[-1]
                - INITIAL_CAPITAL
            ),

        "Net Return (%)":
            float(
                (
                    equity[-1]
                    / INITIAL_CAPITAL
                    - 1
                ) * 100
            ),

        "Max Drawdown (%)":
            float(drawdown.min() * 100),

        "Trading Cost ($)":
            float(
                sum(
                    r["Trading_Cost"]
                    for r in records
                )
            ),

        "Exposure (%)":
            float(
                np.mean([
                    r["Contracts"] != 0
                    for r in records
                ]) * 100
            ),

        "Circuit Breakers":
            sum(
                bool(r["Circuit_Breaker"])
                for r in records
            ),

        "Auto Resumes":
            sum(
                bool(r["Auto_Resume"])
                for r in records
            )

    }


# ==================================================
# 9. Main forward evaluation
# ==================================================

def get_forward_performance():

    now = pd.Timestamp.now(tz="UTC")

    with closing(connect_readonly()) as conn:

        conn.execute("BEGIN")

        protocol = verify_execution(conn)

        protocol_hash = protocol[
            "protocol_hash"
        ]
        rollover_protocol = verify_rollover(conn)

        rollover_hash = rollover_protocol[
            "protocol_hash"
        ]
        predictions = conn.execute(
            """
            SELECT *
            FROM predictions
            WHERE experiment_id = ?
            ORDER BY entry_time_utc
            """,
            (EXPERIMENT_ID,)
        ).fetchall()

        events = conn.execute(
            """
            SELECT *
            FROM paper_events
            WHERE experiment_id = ?
            ORDER BY event_id
            """,
            (EXPERIMENT_ID,)
        ).fetchall()

    event_map = {}

    for event in events:

        prediction_id = event[
            "prediction_id"
        ]

        event_map.setdefault(
            prediction_id,
            {}
        )[event["event_type"]] = event

    prediction_rows = []

    completed_rows = []

    account_records = {
        name: []
        for name in STRATEGIES
    }

    equity_curve = []

    # Process each registered prediction
    for row in predictions:

        prediction_id = row[
            "prediction_id"
        ]

        pair = event_map.get(
            prediction_id,
            {}
        )
        expected_hash = (
            protocol_hash

            if row["entry_date"] < ROLLOVER_DATE

            else rollover_hash
        )

        if pair:

            expected_contract = plan_contract(
                row["entry_date"],
                row["exit_date"]
            )["entry_contract"]

            for event in pair.values():

                payload = json.loads(
                    event["payload_json"]
                )

                if payload["contract"] != expected_contract:

                    raise RuntimeError(
                        "Unexpected execution contract."
                    )

        result = json.loads(
            row["prediction_json"]
        )

        status = prediction_status(
            row,
            pair,
            now
        )

        prediction_rows.append({

            "Prediction_ID":
                prediction_id,

            "Feature_Date":
                row["feature_date"],

            "Registered_UTC":
                row["registered_at_utc"],

            "Entry_Date":
                row["entry_date"],

            "Exit_Date":
                row["exit_date"],

            "Entry_Time_UTC":
                row["entry_time_utc"],

            "Exit_Time_UTC":
                row["exit_time_utc"],

            "Expanding_Mean_Pct":
                result["Expanding_Mean"] * 100,

            "Expanding_Single_Pct":
                result["Expanding_Single"] * 100,

            "Status":
                status

        })

        if "ENTRY" in pair:

            entry_payload = validate_event(
                pair["ENTRY"],
                row,
                expected_hash,
                "ENTRY"
            )

        # Only settled intervals can be evaluated
        if "SETTLEMENT" not in pair:

            continue

        if "ENTRY" not in pair:

            raise RuntimeError(
                "Settlement without entry."
            )

        exit_payload = validate_event(
            pair["SETTLEMENT"],
            row,
            expected_hash,
            "SETTLEMENT"
        )

        if (
            entry_payload["contract"]
            != exit_payload["contract"]
        ):

            raise RuntimeError(
                "Entry and exit contract mismatch."
            )

        entry_price = entry_payload[
            "entry_price"
        ]

        exit_price = exit_payload[
            "exit_price"
        ]

        # Contract minute-open proxy return
        actual = (
            exit_price / entry_price - 1
        )

        completed_rows.append({

            "Prediction_ID":
                prediction_id,

            "Exit_Date":
                row["exit_date"],

            "Contract":
                entry_payload["contract"],

            "Actual_Proxy_Return":
                actual,

            "Expanding_Mean":
                result["Expanding_Mean"],

            "Expanding_Single":
                result["Expanding_Single"]

        })

        curve_row = {

            "Date":
                row["exit_date"]

        }

        for name in STRATEGIES:

            settlement = exit_payload[
                "accounts"
            ][name]["settlement"]

            account_records[name].append(
                settlement
            )

            curve_row[name] = settlement[
                "Equity"
            ]

        equity_curve.append(curve_row)

    # ==================================================
    # 10. Compute model metrics
    # ==================================================

    actual = [
        r["Actual_Proxy_Return"]
        for r in completed_rows
    ]

    benchmark = [
        r["Expanding_Mean"]
        for r in completed_rows
    ]

    model_results = []

    drift_results = []

    for model in MODELS:

        predicted = [
            r[model]
            for r in completed_rows
        ]

        metrics = prediction_metrics(
            actual,
            predicted
        )

        metrics[
            "Relative OOS R-squared"
        ] = relative_skill(
            actual,
            predicted,
            benchmark
        )

        model_results.append({

            "Model": model,

            **metrics

        })

        drift_results.append({

            "Model": model,

            **drift_monitor(
                actual,
                predicted
            )

        })

    # ==================================================
    # 11. Compute account metrics
    # ==================================================

    account_results = []

    for name in STRATEGIES:

        account_results.append({

            "Strategy": name,

            **portfolio_metrics(
                account_records[name]
            )

        })

    registered = len(predictions)

    settled = len(completed_rows)

    coverage = (

        settled / registered * 100

        if registered > 0

        else None

    )

    lifecycle = {}

    for row in prediction_rows:

        status = row["Status"]

        lifecycle[status] = (
            lifecycle.get(status, 0) + 1
        )

    # ==================================================
    # 12. Structured research output
    # ==================================================

    return {

        "Experiment":
            EXPERIMENT_ID,

        "Evaluated_At_UTC":
            now.isoformat(),

        "Mode":
            "SHADOW_PROXY_RESEARCH",

        "Official_Performance":
            False,

        "Registered_Predictions":
            registered,

        "Settled_Predictions":
            settled,

        "Settlement_Coverage_Pct":
            coverage,

        "Lifecycle_Counts":
            lifecycle,

        "Model_Metrics":
            model_results,

        "Portfolio_Metrics":
            account_results,

        "Drift_Monitor":
            drift_results,

        "Prediction_Ledger":
            prediction_rows,

        "Completed_Predictions":
            completed_rows,

        "Equity_Curve":
            equity_curve,

        "Limitations": [

            "Contract minute-bar proxy prices "
            "are not verified broker fills.",

            "Prediction targets and evaluation "
            "prices use different data sources.",

            "Metrics include settled intervals "
            "only and may have selection bias.",

            "Settlement coverage includes "
            "predictions that are not yet due.",

            "Drawdowns use settled equity only, "
            "not intraday account values.",

            "Drift alerts are descriptive "
            "and not formal hypothesis tests.",

            "No annualization is performed "
            "on sparse forward observations."

        ]

    }


# ==================================================
# 13. Terminal report
# ==================================================

def show_report():

    result = get_forward_performance()

    print("=" * 60)
    print("FORWARD PERFORMANCE EVALUATION")
    print("=" * 60)

    print("Experiment:", result["Experiment"])

    print("Mode:", result["Mode"])

    print(
        "Registered predictions:",
        result["Registered_Predictions"]
    )

    print(
        "Settled predictions:",
        result["Settled_Predictions"]
    )

    print(
        "Lifecycle counts:",
        result["Lifecycle_Counts"]
    )

    sections = [

        (
            "MODEL PERFORMANCE",
            "Model_Metrics"
        ),

        (
            "PAPER PORTFOLIO PERFORMANCE",
            "Portfolio_Metrics"
        ),

        (
            "MODEL DRIFT MONITOR",
            "Drift_Monitor"
        ),

        (
            "PREDICTION LEDGER",
            "Prediction_Ledger"
        )

    ]

    for title, key in sections:

        print(
            "\n===== " + title + " ====="
        )

        frame = pd.DataFrame(
            result[key]
        )

        if frame.empty:

            print("No observations.")

        else:

            print(
                frame.round(6)
                .to_string(index=False)
            )

    if result[
        "Settled_Predictions"
    ] == 0:

        print(
            "\nNo settled forward observations yet. "
            "Prediction performance is unavailable."
        )

    print("\n===== LIMITATIONS =====")

    for text in result["Limitations"]:

        print("-", text)

    print(
        "\nForward performance evaluation completed."
    )


# ==================================================
# 14. Synthetic numerical tests
# ==================================================

def self_test():

    # Test 1: Empty experiment
    empty = prediction_metrics([], [])

    assert empty["Observations"] == 0

    assert empty["RMSE (%)"] is None

    print(
        "PASS: Empty observations handled correctly"
    )

    # Test 2: Perfect predictions
    actual = [
        0.01,
        -0.01,
        0.02
    ]

    metrics = prediction_metrics(
        actual,
        actual
    )

    assert metrics["RMSE (%)"] == 0

    assert metrics["MAE (%)"] == 0

    assert (
        metrics["Direction Accuracy (%)"]
        == 100
    )

    print("PASS: Prediction metrics")

    # Test 3: Matched benchmark skill
    skill = relative_skill(
        actual,
        actual,
        [0, 0, 0]
    )

    assert skill == 1

    print("PASS: Relative benchmark skill")

    # Test 4: Insufficient drift observations
    result = drift_monitor(
        actual,
        actual
    )

    assert (
        result["Status"]
        == "INSUFFICIENT_DATA"
    )

    print(
        "PASS: Insufficient drift data detected"
    )

    # Test 5: Synthetic increase in error
    actual = np.zeros(60)

    predicted = np.concatenate([

        np.full(30, 0.01),

        np.full(30, 0.02)

    ])

    result = drift_monitor(
        actual,
        predicted
    )

    assert np.isclose(
        result["RMSE_Ratio"],
        2.0
    )

    assert (
        result["Status"]
        == "ERROR_INCREASE_ALERT"
    )

    print(
        "PASS: Descriptive error increase alert"
    )

    # Test 6: Empty portfolio
    result = portfolio_metrics([])

    assert (
        result["Final Equity ($)"]
        == INITIAL_CAPITAL
    )

    assert result["Exposure (%)"] is None

    print(
        "PASS: Initial portfolio state"
    )

    # Test 7: Portfolio accounting metrics
    records = [

        {
            "Equity": 36000,
            "Trading_Cost": 2.5,
            "Contracts": 1,
            "Circuit_Breaker": False,
            "Auto_Resume": False
        },

        {
            "Equity": 34000,
            "Trading_Cost": 2.5,
            "Contracts": 1,
            "Circuit_Breaker": False,
            "Auto_Resume": False
        }

    ]

    result = portfolio_metrics(records)

    assert result["Net PnL ($)"] == -1000

    assert result["Trading Cost ($)"] == 5

    assert np.isclose(

        result["Max Drawdown (%)"],

        (34000 / 36000 - 1) * 100

    )

    print(
        "PASS: Portfolio return and drawdown"
    )

    print(
        "\nAll synthetic evaluation tests passed."
    )

    print("Original database untouched.")


# ==================================================
# 15. Command-line interface
# ==================================================

if __name__ == "__main__":

    command = (

        sys.argv[1]

        if len(sys.argv) > 1

        else "report"

    )

    if command == "test":

        self_test()

    elif command == "report":

        show_report()

    elif command == "json":

        print(
            json.dumps(
                get_forward_performance(),
                indent=4,
                allow_nan=False
            )
        )

    else:

        raise SystemExit(
            "Commands: test, report, json"
        )
