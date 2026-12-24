
import sys
import json
import hashlib
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from contextlib import closing

from forward_registry import (
    ROOT,
    CONFIG,
    connect,
    protocol,
    digest,
    utc_now,
    canonical_json
)

from forward_features import build_forward_features
from forward_data import load_latest_snapshot


# ==================================================
# 1. V2 experiment configuration
# ==================================================

EXPERIMENT_ID = "MNQ_FORWARD_V2"

ENTRY_OFFSET = 3
EXIT_OFFSET = 4

MIN_LEAD_SECONDS = 60


def v2_protocol():

    payload = protocol()

    payload["configuration"] = {
        **CONFIG,

        "experiment_id": EXPERIMENT_ID,

        "entry_offset_sessions": ENTRY_OFFSET,

        "exit_offset_sessions": EXIT_OFFSET,

        "target":
            "Session t+3 open to session t+4 open",

        "minimum_lead_seconds":
            MIN_LEAD_SECONDS,

        "execution_mode":
            "DELAYED_SHADOW_RESEARCH_ONLY"
    }

    payload["source_code"]["forward_v2.py"] = (
        digest(ROOT / "forward_v2.py")
    )

    return payload


def protocol_record():

    payload = canonical_json(v2_protocol())

    signature = hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

    return payload, signature


# ==================================================
# 2. Initialize experiment
# ==================================================

def initialize():

    payload, signature = protocol_record()

    with closing(connect()) as conn:

        with conn:

            conn.execute("BEGIN IMMEDIATE")

            existing = conn.execute(
                """
                SELECT *
                FROM experiments
                WHERE experiment_id = ?
                """,
                (EXPERIMENT_ID,)
            ).fetchone()

            if existing is not None:

                if (
                    existing["protocol_hash"] != signature
                    or existing["protocol_json"] != payload
                ):

                    raise RuntimeError(
                        "V2 protocol has changed."
                    )

                print(
                    "V2 experiment already initialized."
                )

                return

            conn.execute(
                """
                INSERT INTO experiments
                VALUES (?, ?, ?, ?)
                """,
                (
                    EXPERIMENT_ID,
                    utc_now(),
                    payload,
                    signature
                )
            )

    print("=" * 60)
    print("FORWARD V2 EXPERIMENT REGISTERED")
    print("=" * 60)

    print("Experiment:", EXPERIMENT_ID)
    print("Entry offset:", ENTRY_OFFSET)
    print("Exit offset:", EXIT_OFFSET)
    print("Protocol hash:", signature)
    print("Protocol locked: PASS")


# ==================================================
# 3. Verify locked experiment
# ==================================================

def verify(conn):

    row = conn.execute(
        """
        SELECT *
        FROM experiments
        WHERE experiment_id = ?
        """,
        (EXPERIMENT_ID,)
    ).fetchone()

    if row is None:

        raise RuntimeError(
            "Initialize V2 first."
        )

    payload, signature = protocol_record()

    if (
        row["protocol_hash"] != signature
        or row["protocol_json"] != payload
    ):

        raise RuntimeError(
            "V2 protocol integrity check failed."
        )

    return row


# ==================================================
# 4. Exchange session calendar
# ==================================================

def get_schedule(market, date):

    calendar = mcal.get_calendar("CME_Equity")

    schedule = calendar.schedule(
        start_date=market.index.min().date(),
        end_date=(
            date + pd.Timedelta(days=21)
        ).date()
    )

    schedule.index = (
        pd.DatetimeIndex(schedule.index)
        .normalize()
    )

    if date not in schedule.index:

        raise ValueError(
            "Feature date is not a calendar session."
        )

    return schedule


# ==================================================
# 5. Delayed prediction model
# ==================================================

def predict_v2(market, macro, as_of):

    date = pd.Timestamp(as_of).normalize()

    dataset = build_forward_features(
        market,
        macro,
        date
    )

    schedule = get_schedule(
        market,
        date
    )

    # Match scheduled sessions rather than
    # blindly shifting observed market rows.

    opens = (
        market.loc[
            market.index <= date,
            "Open"
        ]
        .reindex(schedule.index)
    )

    target = (
        opens.shift(-EXIT_OFFSET)
        / opens.shift(-ENTRY_OFFSET)
        - 1
    )

    dates = schedule.index.to_series()

    dataset["Target"] = target.reindex(
        dataset.index
    )

    dataset["Entry_Date"] = (
        dates.shift(-ENTRY_OFFSET)
        .reindex(dataset.index)
    )

    dataset["Exit_Date"] = (
        dates.shift(-EXIT_OFFSET)
        .reindex(dataset.index)
    )

    dataset = dataset.replace(
        [np.inf, -np.inf],
        np.nan
    )

    completed = dataset.dropna(
        subset=[
            "Target",
            "Entry_Date",
            "Exit_Date"
        ]
    ).copy()

    completed["Vol_Threshold"] = (
        completed["Volatility_20D"]
        .shift(1)
        .rolling(252, min_periods=126)
        .median()
    )

    history = completed.loc[
        (completed.index < date)
        & (completed["Exit_Date"] < date)
    ].dropna(
        subset=["Vol_Threshold"]
    )

    if len(history) < 2:

        raise ValueError(
            "Insufficient training observations."
        )

    if date not in dataset.index:

        raise ValueError(
            "Latest features are incomplete."
        )

    if not (
        history["Exit_Date"] < date
    ).all():

        raise RuntimeError(
            "Training chronology violation."
        )

    y = history["Target"].to_numpy(
        dtype=float
    )

    X = np.column_stack([
        np.ones(len(history)),
        history["Return_1D"].to_numpy(
            dtype=float
        )
    ])

    beta, _, rank, _ = np.linalg.lstsq(
        X,
        y,
        rcond=None
    )

    current_return = float(
        dataset.loc[date, "Return_1D"]
    )

    mean_prediction = float(y.mean())

    if rank < 2:

        intercept = None
        slope = None

        prediction = mean_prediction

    else:

        intercept, slope = map(float, beta)

        prediction = float(
            intercept
            + slope * current_return
        )

    future = schedule.loc[
        schedule.index > date
    ]

    if len(future) < EXIT_OFFSET:

        raise ValueError(
            "Insufficient future sessions."
        )

    entry = future.iloc[ENTRY_OFFSET - 1]

    exit_row = future.iloc[EXIT_OFFSET - 1]

    return {

        "Date": date.date().isoformat(),

        "Expanding_Mean": mean_prediction,

        "Expanding_Single": prediction,

        "Expanding_Intercept": intercept,

        "Expanding_Beta": slope,

        "Training_Observations": len(history),

        "Latest_Training_Exit":
            history["Exit_Date"]
            .max()
            .date()
            .isoformat(),

        "Return_1D": current_return,

        "Desired_Direction":
            int(np.sign(prediction)),

        "Feature_Close_UTC":
            schedule.loc[
                date,
                "market_close"
            ].isoformat(),

        "Entry_Date":
            future.index[ENTRY_OFFSET - 1]
            .date()
            .isoformat(),

        "Exit_Date":
            future.index[EXIT_OFFSET - 1]
            .date()
            .isoformat(),

        "Entry_Time_UTC":
            entry["market_open"].isoformat(),

        "Exit_Time_UTC":
            exit_row["market_open"].isoformat()

    }


# ==================================================
# 6. Preview
# ==================================================

def preview():

    market, macro, metadata = (
        load_latest_snapshot()
    )

    result = predict_v2(
        market,
        macro,
        market.index.max()
    )

    print("=" * 60)
    print("FORWARD V2 PREDICTION PREVIEW")
    print("=" * 60)

    print("Snapshot:", metadata["snapshot_id"])

    print(
        json.dumps(
            result,
            indent=4,
            allow_nan=False
        )
    )

    entry = pd.Timestamp(
        result["Entry_Time_UTC"]
    )

    deadline = entry - pd.Timedelta(
        seconds=MIN_LEAD_SECONDS
    )

    print(
        "\nCandidate entry Chicago time:",
        entry.tz_convert("America/Chicago")
    )

    if pd.Timestamp.now(tz="UTC") >= deadline:

        print("ENTRY WINDOW MISSED.")

    else:

        print("ENTRY WINDOW AVAILABLE.")

    print("PREVIEW ONLY.")

    return result


# ==================================================
# 7. Register prospective prediction
# ==================================================

def register():

    with closing(connect()) as conn:

        with conn:

            conn.execute("BEGIN IMMEDIATE")

            experiment = verify(conn)

            market, macro, metadata = (
                load_latest_snapshot()
            )

            locked = json.loads(
                experiment["protocol_json"]
            )

            if (
                metadata["original_data_hashes"]
                != locked["historical_data"]
            ):

                raise RuntimeError(
                    "Historical data mismatch."
                )

            locked_at = pd.Timestamp(
                experiment["created_at_utc"]
            )

            started_at = pd.Timestamp(
                metadata["download_started_utc"]
            )

            downloaded_at = pd.Timestamp(
                metadata["download_completed_utc"]
            )

            now = pd.Timestamp.now(tz="UTC")

            if not (
                locked_at
                <= started_at
                <= downloaded_at
                <= now
            ):

                print(
                    "SKIPPED: Generate a fresh snapshot "
                    "after initializing V2."
                )

                return False

            date = market.index.max()

            feature_date = date.date().isoformat()

            if (
                feature_date
                <= metadata["historical_market_end"]
            ):

                print(
                    "SKIPPED: No new market observation."
                )

                return False

            result = predict_v2(
                market,
                macro,
                date
            )

            entry = pd.Timestamp(
                result["Entry_Time_UTC"]
            )

            close = pd.Timestamp(
                result["Feature_Close_UTC"]
            )

            if started_at < close:

                print(
                    "SKIPPED: Data download began "
                    "before the scheduled feature close."
                )

                return False

            deadline = entry - pd.Timedelta(
                seconds=MIN_LEAD_SECONDS
            )

            existing = conn.execute(
                """
                SELECT prediction_id
                FROM predictions
                WHERE experiment_id = ?
                AND feature_date = ?
                """,
                (
                    EXPERIMENT_ID,
                    feature_date
                )
            ).fetchone()

            if existing is not None:

                print(
                    "SKIPPED: Prediction already registered."
                )

                return False

            prediction_json = canonical_json(
                result
            )

            registered_at = pd.Timestamp.now(
                tz="UTC"
            )

            if registered_at >= deadline:

                print(
                    "SKIPPED: Entry window missed."
                )

                return False

            conn.execute(
                """
                INSERT INTO predictions (

                    experiment_id,
                    feature_date,
                    registered_at_utc,
                    entry_date,
                    exit_date,
                    entry_time_utc,
                    exit_time_utc,
                    snapshot_id,
                    prediction_json,
                    snapshot_hashes_json,
                    status

                )

                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    EXPERIMENT_ID,
                    feature_date,
                    registered_at.isoformat(),
                    result["Entry_Date"],
                    result["Exit_Date"],
                    result["Entry_Time_UTC"],
                    result["Exit_Time_UTC"],
                    metadata["snapshot_id"],
                    prediction_json,
                    canonical_json(
                        metadata["snapshot_hashes"]
                    ),
                    "SHADOW_PENDING_VALIDATION"
                )
            )

    print("=" * 60)
    print("V2 SHADOW PREDICTION REGISTERED")
    print("=" * 60)

    print("Feature date:", feature_date)

    print("Registered UTC:", registered_at)

    print("Entry date:", result["Entry_Date"])

    print("Exit date:", result["Exit_Date"])

    print(
        "Predicted return:",
        f"{result['Expanding_Single']:.6%}"
    )

    print(
        "Desired direction:",
        {
            1: "LONG",
            0: "FLAT",
            -1: "SHORT"
        }[result["Desired_Direction"]]
    )

    print(
        "Prediction timing check: PASS"
    )

    print(
        "Pending actual price-timestamp validation."
    )

    print("No orders submitted.")

    return True


# ==================================================
# 8. Experiment status
# ==================================================

def status():

    with closing(connect()) as conn:

        experiment = verify(conn)

        predictions = pd.read_sql_query(
            """
            SELECT
                prediction_id,
                feature_date,
                registered_at_utc,
                entry_date,
                exit_date,
                status
            FROM predictions
            WHERE experiment_id = ?
            ORDER BY prediction_id
            """,
            conn,
            params=(EXPERIMENT_ID,)
        )

    print("=" * 60)
    print("FORWARD V2 STATUS")
    print("=" * 60)

    print("Experiment:", EXPERIMENT_ID)

    print(
        "Created UTC:",
        experiment["created_at_utc"]
    )

    print("Protocol integrity: PASS")

    print(
        "Registered shadow predictions:",
        len(predictions)
    )

    if not predictions.empty:

        print(
            predictions.to_string(
                index=False
            )
        )

    print(
        "Performance scoring: "
        "Pending execution-data validation."
    )


# ==================================================
# 9. Command-line interface
# ==================================================

if __name__ == "__main__":

    command = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "status"
    )

    commands = {
        "initialize": initialize,
        "preview": preview,
        "register": register,
        "status": status
    }

    if command not in commands:

        raise SystemExit(
            "Commands: initialize, preview, "
            "register, status"
        )

    commands[command]()
