
import sys
import json
import math
import hashlib
import sqlite3
import pandas as pd
import pandas_market_calendars as mcal

from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version

from forward_data import load_latest_snapshot
from forward_signal import predict_as_of


# ==================================================
# 1. Configuration
# ==================================================

ROOT = Path(__file__).resolve().parent

FORWARD_DIR = ROOT / "data" / "forward"

DB_PATH = FORWARD_DIR / "forward_registry.db"

EXPERIMENT_ID = "MNQ_FORWARD_V1"

CALENDAR_NAME = "CME_Equity"

MIN_LEAD_SECONDS = 60

CONFIG = {

    "experiment_id": EXPERIMENT_ID,

    "instrument": "MNQ=F",

    "frequency": "Daily",

    "initial_capital": 35000,

    "contract_multiplier": 2,

    "tick_size": 0.25,

    "cost_per_side": 1.25,

    "max_contracts": 1,

    "min_equity": 5000,

    "max_leverage": 3.0,

    "daily_risk_budget": 0.03,

    "drawdown_limit": 0.15,

    "cooldown_days": 10,

    "volatility_window": 20,

    "strategies": [
        "Buy_and_Hold",
        "Expanding_Mean",
        "Expanding_Single",
        "Expanding_Single_Auto_Recovery",
        "Cash"
    ],

    "prediction_models": [
        "Expanding_Mean",
        "Expanding_Single"
    ],

    "training_rule":
        "Expanding window; Exit_Date < Feature_Date",

    "target":
        "Next session open to following session open",

    "signal_rule":
        "Sign of predicted return",

    "calendar": CALENDAR_NAME,

    "minimum_lead_seconds": MIN_LEAD_SECONDS,

    "execution_mode": "SHADOW_RESEARCH_ONLY",

    "price_timestamp_verification":
        "REQUIRED_BEFORE_SCORING",

    "live_trading": False

}


# ==================================================
# 2. Utility functions
# ==================================================

def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def digest(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def canonical_json(value):

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False
    )


def code_fingerprints():

    files = [
        "forward_features.py",
        "forward_signal.py",
        "forward_data.py",
        "forward_registry.py"
    ]

    return {
        name: digest(ROOT / name)
        for name in files
    }


def historical_fingerprints():

    return {

        "market": digest(
            ROOT / "data/raw/MNQ_daily.csv"
        ),

        "macro": digest(
            ROOT / "data/raw/macro_daily.csv"
        )

    }


def protocol():

    return {

        "configuration": CONFIG,

        "source_code": code_fingerprints(),

        "historical_data":
            historical_fingerprints(),

        "dependencies": {

            "python":
                sys.version.split()[0],

            "numpy":
                version("numpy"),

            "pandas":
                version("pandas"),

            "yfinance":
                version("yfinance"),

            "pandas_market_calendars":
                version("pandas_market_calendars")

        }

    }


# ==================================================
# 3. Database initialization
# ==================================================

def connect():

    FORWARD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = sqlite3.connect(
        DB_PATH,
        timeout=30
    )

    conn.row_factory = sqlite3.Row

    conn.execute(
        "PRAGMA foreign_keys = ON"
    )

    conn.executescript("""

        CREATE TABLE IF NOT EXISTS experiments (

            experiment_id TEXT PRIMARY KEY,

            created_at_utc TEXT NOT NULL,

            protocol_json TEXT NOT NULL,

            protocol_hash TEXT NOT NULL

        );

        CREATE TABLE IF NOT EXISTS predictions (

            prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,

            experiment_id TEXT NOT NULL,

            feature_date TEXT NOT NULL,

            registered_at_utc TEXT NOT NULL,

            entry_date TEXT NOT NULL,

            exit_date TEXT NOT NULL,

            entry_time_utc TEXT NOT NULL,

            exit_time_utc TEXT NOT NULL,

            snapshot_id TEXT NOT NULL,

            prediction_json TEXT NOT NULL,

            snapshot_hashes_json TEXT NOT NULL,

            status TEXT NOT NULL,

            FOREIGN KEY (experiment_id)
                REFERENCES experiments(experiment_id),

            UNIQUE(experiment_id, feature_date)

        );

        CREATE TRIGGER IF NOT EXISTS
        prevent_experiment_update

        BEFORE UPDATE ON experiments

        BEGIN
            SELECT RAISE(
                ABORT,
                'Experiment is locked'
            );
        END;

        CREATE TRIGGER IF NOT EXISTS
        prevent_experiment_delete

        BEFORE DELETE ON experiments

        BEGIN
            SELECT RAISE(
                ABORT,
                'Experiment cannot be deleted'
            );
        END;

        CREATE TRIGGER IF NOT EXISTS
        prevent_prediction_update

        BEFORE UPDATE ON predictions

        BEGIN
            SELECT RAISE(
                ABORT,
                'Prediction is immutable'
            );
        END;

        CREATE TRIGGER IF NOT EXISTS
        prevent_prediction_delete

        BEFORE DELETE ON predictions

        BEGIN
            SELECT RAISE(
                ABORT,
                'Prediction cannot be deleted'
            );
        END;

    """)

    return conn


# ==================================================
# 4. Register and lock experiment
# ==================================================

def initialize_experiment():

    payload = canonical_json(
        protocol()
    )

    protocol_hash = hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

    conn = connect()

    try:

        with conn:

            conn.execute(
                "BEGIN IMMEDIATE"
            )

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
                    existing["protocol_hash"]
                    != protocol_hash
                    or existing["protocol_json"]
                    != payload
                ):

                    raise RuntimeError(
                        "Existing experiment differs "
                        "from the current protocol. "
                        "Create a new experiment version."
                    )

                print(
                    "Experiment already initialized."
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
                    protocol_hash
                )
            )

    finally:

        conn.close()

    print("=" * 60)
    print("FORWARD EXPERIMENT REGISTERED")
    print("=" * 60)

    print("Experiment ID:", EXPERIMENT_ID)

    print("Initial capital:", CONFIG["initial_capital"])

    print("Protocol hash:", protocol_hash)

    print("Database:", DB_PATH)

    print("Experiment configuration locked: PASS")

    print("Source code fingerprints recorded: PASS")

    print("Historical data fingerprints recorded: PASS")

    print("Dependency versions recorded: PASS")


# ==================================================
# 5. Verify experiment integrity
# ==================================================

def verify_experiment(conn):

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
            "Run initialize before registering predictions."
        )

    payload = canonical_json(
        protocol()
    )

    current_hash = hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

    if (
        current_hash != row["protocol_hash"]
        or payload != row["protocol_json"]
    ):

        raise RuntimeError(
            "Experiment integrity check failed. "
            "Code, data, dependencies or parameters changed."
        )

    return row


# ==================================================
# 6. Determine candidate execution window
# ==================================================

def execution_window(feature_date):

    feature_date = pd.Timestamp(
        feature_date
    ).normalize()

    calendar = mcal.get_calendar(
        CALENDAR_NAME
    )

    schedule = calendar.schedule(

        start_date=(
            feature_date
            - pd.Timedelta(days=5)
        ).date(),

        end_date=(
            feature_date
            + pd.Timedelta(days=14)
        ).date()

    )

    if feature_date not in schedule.index:

        raise ValueError(
            "Feature date is not a recognized "
            "calendar session."
        )

    future_sessions = schedule.loc[
        schedule.index > feature_date
    ]

    if len(future_sessions) < 2:

        raise ValueError(
            "Insufficient future calendar sessions."
        )

    entry = future_sessions.iloc[0]

    exit_row = future_sessions.iloc[1]

    return {

        "feature_close":
            schedule.loc[
                feature_date,
                "market_close"
            ],

        "entry_date":
            future_sessions.index[0]
            .date().isoformat(),

        "exit_date":
            future_sessions.index[1]
            .date().isoformat(),

        "entry_time":
            entry["market_open"],

        "exit_time":
            exit_row["market_open"]

    }


# ==================================================
# 7. Preview the latest signal
# ==================================================

def preview_prediction():

    market, macro, metadata = (
        load_latest_snapshot()
    )

    date = market.index.max()

    result = predict_as_of(
        market,
        macro,
        date
    )

    window = execution_window(date)

    print("=" * 60)
    print("FORWARD PREDICTION PREVIEW")
    print("=" * 60)

    print("Snapshot:", metadata["snapshot_id"])

    print("Feature date:", date.date())

    print(
        "Training observations:",
        result["Training_Observations"]
    )

    print(
        "Expanding Mean:",
        f"{result['Expanding_Mean']:.6%}"
    )

    print(
        "Expanding Single:",
        f"{result['Expanding_Single']:.6%}"
    )

    print(
        "Desired direction:",
        {
            -1: "SHORT",
            0: "FLAT",
            1: "LONG"
        }[result["Desired_Direction"]]
    )

    print(
        "Candidate entry:",
        window["entry_time"].tz_convert(
            "America/Chicago"
        )
    )

    print(
        "Candidate exit:",
        window["exit_time"].tz_convert(
            "America/Chicago"
        )
    )

    now = pd.Timestamp.now(tz="UTC")

    if now >= window["entry_time"]:

        print(
            "\nENTRY WINDOW MISSED: "
            "Prediction cannot be registered."
        )

    else:

        print(
            "\nCandidate entry is still in the future."
        )

    print(
        "\nPREVIEW ONLY: No prediction stored."
    )

    return result


# ==================================================
# 8. Register prospective prediction
# ==================================================

def register_prediction():

    conn = connect()

    try:

        with conn:

            conn.execute(
                "BEGIN IMMEDIATE"
            )

            experiment = verify_experiment(
                conn
            )

            market, macro, metadata = (
                load_latest_snapshot()
            )

            date = market.index.max()

            feature_date = (
                date.date().isoformat()
            )

            window = execution_window(
                date
            )

            entry_time = window["entry_time"]

            exit_time = window["exit_time"]

            now = pd.Timestamp.now(tz="UTC")

            deadline = (
                entry_time
                - pd.Timedelta(
                    seconds=MIN_LEAD_SECONDS
                )
            )

            # Reject already-started execution windows
            if now >= deadline:

                print(
                    "SKIPPED: Entry window missed."
                )

                print(
                    "Feature date:",
                    feature_date
                )

                print(
                    "Candidate entry UTC:",
                    entry_time
                )

                print(
                    "No prediction registered."
                )

                return False

            # Verify data provenance
            locked_protocol = json.loads(
                experiment["protocol_json"]
            )

            if (
                metadata["original_data_hashes"]
                != locked_protocol["historical_data"]
            ):

                raise RuntimeError(
                    "Historical data fingerprint mismatch."
                )

            downloaded_at = pd.Timestamp(
                metadata["download_completed_utc"]
            )

            locked_at = pd.Timestamp(
                experiment["created_at_utc"]
            )

            if downloaded_at > now:

                raise RuntimeError(
                    "Snapshot timestamp is in the future."
                )

            if downloaded_at < locked_at:

                print(
                    "SKIPPED: Snapshot predates "
                    "experiment registration."
                )

                return False

            if (
                downloaded_at
                < window["feature_close"]
            ):

                print(
                    "SKIPPED: Snapshot predates "
                    "scheduled session close."
                )

                return False

            if (
                date.date().isoformat()
                <= metadata["historical_market_end"]
            ):

                print(
                    "SKIPPED: No new market observation."
                )

                return False

            # Reject duplicate feature dates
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
                    "SKIPPED: Prediction already exists."
                )

                return False

            # Generate model output
            result = predict_as_of(
                market,
                macro,
                date
            )

            # Convert unavailable coefficients to null
            result = {

                key: (
                    None
                    if isinstance(value, float)
                    and not math.isfinite(value)
                    else value
                )

                for key, value in result.items()

            }

            for key in [
                "Expanding_Mean",
                "Expanding_Single"
            ]:

                if result[key] is None:

                    raise ValueError(
                        f"Invalid prediction: {key}"
                    )

            # Check time again after computation
            registered_at = pd.Timestamp.now(
                tz="UTC"
            )

            if registered_at >= deadline:

                print(
                    "SKIPPED: Computation exceeded "
                    "the registration deadline."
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
                    window["entry_date"],
                    window["exit_date"],
                    entry_time.isoformat(),
                    exit_time.isoformat(),
                    metadata["snapshot_id"],
                    canonical_json(result),
                    canonical_json(
                        metadata["snapshot_hashes"]
                    ),
                    "SHADOW_PENDING_VALIDATION"
                )
            )

    finally:

        conn.close()

    print("Prospective shadow prediction recorded.")

    print("Feature date:", feature_date)

    print(
        "Registered at:",
        registered_at.isoformat()
    )

    print(
        "Entry time:",
        entry_time.isoformat()
    )

    print(
        "Prediction is locked and "
        "cannot be updated through the application."
    )

    print(
        "Pending price-timestamp validation. "
        "Not eligible for performance scoring yet."
    )

    print("No orders submitted.")

    return True


# ==================================================
# 9. Display experiment status
# ==================================================

def show_status():

    conn = connect()

    try:

        experiment = verify_experiment(
            conn
        )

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

    finally:

        conn.close()

    print("=" * 60)
    print("FORWARD EXPERIMENT STATUS")
    print("=" * 60)

    print("Experiment:", EXPERIMENT_ID)

    print(
        "Created UTC:",
        experiment["created_at_utc"]
    )

    print("Protocol integrity: PASS")

    print("Initial capital: $35,000")

    print(
        "Registered shadow predictions:",
        len(predictions)
    )

    print("Execution mode: Research only")

    if predictions.empty:

        print(
            "\nWaiting for an eligible "
            "prospective observation."
        )

    else:

        print(
            "\n===== PREDICTION LEDGER ====="
        )

        print(
            predictions.to_string(
                index=False
            )
        )


# ==================================================
# 10. Command-line interface
# ==================================================

if __name__ == "__main__":

    command = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "status"
    )

    commands = {

        "initialize":
            initialize_experiment,

        "preview":
            preview_prediction,

        "register":
            register_prediction,

        "status":
            show_status

    }

    if command not in commands:

        print(
            "Available commands: "
            "initialize, preview, register, status"
        )

        sys.exit(1)

    commands[command]()
