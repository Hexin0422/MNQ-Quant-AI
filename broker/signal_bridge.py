
import sys
import json
import time
import tempfile
import subprocess

from pathlib import Path
from decimal import Decimal
from datetime import datetime, timezone, timedelta

from broker.broker_ledger import (
    ROOT,
    connect,
    digest,
    canonical_json,
    utc_now
)


SIGNAL_DB = ROOT / "data/broker/signal_bridge.db"

RESEARCH_PYTHON = ROOT / ".venv/bin/python"

EXPERIMENT = "MNQ_FORWARD_V2"
STRATEGY = "Expanding_Single"

CHECK_INTERVAL = 300
MIN_LEAD_SECONDS = 60


def initialize(path=SIGNAL_DB):

    with connect(path) as conn:

        conn.executescript("""
        CREATE TABLE IF NOT EXISTS signals (
            signal_id TEXT PRIMARY KEY,
            prediction_id INTEGER NOT NULL UNIQUE,
            payload_json TEXT NOT NULL,
            payload_hash TEXT NOT NULL,
            recorded_at_utc TEXT NOT NULL
        );

        CREATE TRIGGER IF NOT EXISTS protect_signal_update
        BEFORE UPDATE ON signals
        BEGIN
            SELECT RAISE(ABORT, 'Append-only signals');
        END;

        CREATE TRIGGER IF NOT EXISTS protect_signal_delete
        BEFORE DELETE ON signals
        BEGIN
            SELECT RAISE(ABORT, 'Append-only signals');
        END;
        """)


def read_research():

    # Use the locked research environment without
    # installing research dependencies in mnq-broker.

    if not RESEARCH_PYTHON.exists():

        raise FileNotFoundError(
            "Research Python environment unavailable."
        )

    script = """
import json
from forward_evaluation import get_forward_performance

result = get_forward_performance()

rows = result["Prediction_Ledger"]

if hasattr(rows, "to_dict"):
    rows = rows.to_dict("records")

output = {
    "Experiment": result["Experiment"],
    "Mode": result["Mode"],
    "Official_Performance": result["Official_Performance"],
    "Registered_Predictions": result["Registered_Predictions"],
    "Settled_Predictions": result["Settled_Predictions"],
    "Prediction_Ledger": rows
}

print("SIGNAL_BRIDGE_JSON=" + json.dumps(
    output, default=str
))
"""

    result = subprocess.run(
        [str(RESEARCH_PYTHON), "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=90
    )

    if result.returncode != 0:

        raise RuntimeError(
            "Research verification failed:\n"
            + result.stderr[-2000:]
        )

    for line in reversed(result.stdout.splitlines()):

        if line.startswith("SIGNAL_BRIDGE_JSON="):

            return json.loads(
                line.split("=", 1)[1]
            )

    raise RuntimeError("Research output unavailable.")


def parse_timestamp(value):

    timestamp = datetime.fromisoformat(
        str(value)
    )

    if timestamp.tzinfo is None:

        raise RuntimeError(
            "Timezone required."
        )

    return timestamp.astimezone(timezone.utc)


def build_signals(research, now=None):

    now = now or datetime.now(timezone.utc)

    if research["Experiment"] != EXPERIMENT:
        raise RuntimeError("Unexpected experiment.")

    if research["Mode"] != "SHADOW_PROXY_RESEARCH":
        raise RuntimeError("Unexpected research mode.")

    if research["Official_Performance"] is not False:
        raise RuntimeError("Unexpected research classification.")

    signals = []

    for row in research["Prediction_Ledger"]:

        # Never generate new actionable plans
        # for missed or previously executed intervals.

        if row["Status"] != "WAITING_FOR_ENTRY":
            continue

        entry = parse_timestamp(
            row["Entry_Time_UTC"]
        )

        exit_ = parse_timestamp(
            row["Exit_Time_UTC"]
        )

        registered = parse_timestamp(
            row["Registered_UTC"]
        )

        if registered > now:
            raise RuntimeError("Future registration time.")

        if registered >= entry or exit_ <= entry:
            raise RuntimeError("Invalid prediction chronology.")

        if (entry - now).total_seconds() < MIN_LEAD_SECONDS:
            continue

        prediction_id = int(
            row["Prediction_ID"]
        )

        if prediction_id <= 0:
            raise RuntimeError("Invalid prediction ID.")

        # This is the reported prediction percentage,
        # not an independently reconstructed model.

        prediction = Decimal(
            str(row["Expanding_Single_Pct"])
        )

        if not prediction.is_finite():
            raise RuntimeError("Invalid forecast.")

        direction = (
            "LONG" if prediction > 0
            else "SHORT" if prediction < 0
            else "FLAT"
        )

        signal_id = digest({
            "experiment": EXPERIMENT,
            "prediction_id": prediction_id,
            "strategy": STRATEGY
        })

        signals.append({
            "signal_id": signal_id,
            "experiment": EXPERIMENT,
            "prediction_id": prediction_id,
            "strategy": STRATEGY,
            "symbol": "MNQ",
            "feature_date": str(row["Feature_Date"]),
            "registered_at_utc": registered.isoformat(),
            "entry_time_utc": entry.isoformat(),
            "exit_time_utc": exit_.isoformat(),
            "reported_prediction_pct": str(
                prediction.normalize()
            ),
            "direction": direction,
            "requested_target_contracts": (
                0 if direction == "FLAT" else 1
            ),
            "mode": "SIGNAL_ONLY",
            "risk_verified": False,
            "execution_authorized": False,
            "order_submission_enabled": False,
            "official_strategy_performance": False
        })

    return sorted(
        signals,
        key=lambda row: row["entry_time_utc"]
    )


def save_signal(signal, path=SIGNAL_DB):

    payload = canonical_json(signal)
    checksum = digest(signal)

    with connect(path) as conn:

        conn.execute("BEGIN IMMEDIATE")

        existing = conn.execute("""
            SELECT payload_hash
            FROM signals
            WHERE signal_id = ?
        """, (signal["signal_id"],)).fetchone()

        if existing:

            if existing["payload_hash"] != checksum:

                raise RuntimeError(
                    "Registered signal changed."
                )

            return False

        conn.execute("""
            INSERT INTO signals
            VALUES (?, ?, ?, ?, ?)
        """, (
            signal["signal_id"],
            signal["prediction_id"],
            payload,
            checksum,
            utc_now()
        ))

        return True


def read_signals(path=SIGNAL_DB):

    with connect(path) as conn:

        rows = conn.execute("""
            SELECT *
            FROM signals
            ORDER BY prediction_id
        """).fetchall()

    result = []

    for row in rows:

        signal = json.loads(row["payload_json"])

        if digest(signal) != row["payload_hash"]:
            raise RuntimeError("Signal integrity mismatch.")

        if signal["signal_id"] != row["signal_id"]:
            raise RuntimeError("Signal identity mismatch.")

        result.append(signal)

    return result


def run_once():

    initialize()

    research = read_research()

    signals = build_signals(research)

    created = 0
    duplicates = 0

    for signal in signals:

        entry = parse_timestamp(
            signal["entry_time_utc"]
        )

        remaining = (
            entry - datetime.now(timezone.utc)
        ).total_seconds()

        if remaining < MIN_LEAD_SECONDS:
            continue

        if save_signal(signal):

            created += 1

        else:

            duplicates += 1

    result = {
        "timestamp_utc": utc_now(),
        "research_connection": "PASS",
        "experiment": EXPERIMENT,
        "strategy": STRATEGY,
        "registered_predictions":
            research["Registered_Predictions"],
        "settled_predictions":
            research["Settled_Predictions"],
        "eligible_signals": len(signals),
        "new_signals": created,
        "duplicate_signals_prevented": duplicates,
        "total_archived_signals": len(read_signals()),
        "signals": signals,
        "execution_authorized": False,
        "order_submission_enabled": False
    }

    print(json.dumps(result, indent=4))

    if not signals:

        print("No eligible future signal.")

    print("SIGNAL BRIDGE: PASS")
    print("No broker orders submitted.")


def report():

    initialize()

    signals = read_signals()

    now = datetime.now(timezone.utc)

    for signal in signals:

        entry = parse_timestamp(
            signal["entry_time_utc"]
        )

        exit_ = parse_timestamp(
            signal["exit_time_utc"]
        )

        signal["schedule_status"] = (
            "FUTURE" if now < entry
            else "INTERVAL_STARTED" if now < exit_
            else "EXPIRED"
        )

    print(json.dumps({
        "mode": "SIGNAL_ONLY",
        "total_signals": len(signals),
        "signals": signals,
        "order_submission_enabled": False
    }, indent=4))


def watch():

    print("Signal scheduler started.")
    print("Interval: 300 seconds.")
    print("Broker execution disabled.")
    print("Press Control+C to stop.")

    try:

        while True:

            try:

                run_once()

            except Exception as exc:

                print("SIGNAL CHECK FAILED:", exc)
                print("No execution attempted.")

            time.sleep(CHECK_INTERVAL)

    except KeyboardInterrupt:

        print("\nSignal scheduler stopped.")


def self_test():

    with tempfile.TemporaryDirectory() as directory:

        path = Path(directory) / "signals.db"

        initialize(path)

        now = datetime.now(timezone.utc)

        prediction = {
            "Prediction_ID": 1,
            "Feature_Date": "2026-12-15",
            "Registered_UTC": (
                now - timedelta(hours=1)
            ).isoformat(),
            "Entry_Time_UTC": (
                now + timedelta(hours=2)
            ).isoformat(),
            "Exit_Time_UTC": (
                now + timedelta(hours=26)
            ).isoformat(),
            "Expanding_Single_Pct": "0.075",
            "Status": "WAITING_FOR_ENTRY"
        }

        research = {
            "Experiment": EXPERIMENT,
            "Mode": "SHADOW_PROXY_RESEARCH",
            "Official_Performance": False,
            "Prediction_Ledger": [prediction]
        }

        signal = build_signals(research, now)[0]

        assert signal["direction"] == "LONG"

        print("Long signal conversion: PASS")

        short = {
            **prediction,
            "Expanding_Single_Pct": "-0.075"
        }

        assert build_signals({
            **research,
            "Prediction_Ledger": [short]
        }, now)[0]["direction"] == "SHORT"

        print("Short signal conversion: PASS")

        flat = {
            **prediction,
            "Expanding_Single_Pct": "0"
        }

        assert build_signals({
            **research,
            "Prediction_Ledger": [flat]
        }, now)[0]["direction"] == "FLAT"

        print("Flat signal conversion: PASS")

        assert save_signal(signal, path)
        assert not save_signal(signal, path)

        assert len(read_signals(path)) == 1

        print("Persistent duplicate protection: PASS")

        assert not build_signals(
            research,
            now + timedelta(hours=3)
        )

        print("Expired signal rejection: PASS")

        try:

            save_signal({
                **signal,
                "direction": "SHORT"
            }, path)

        except RuntimeError:

            print("Conflicting signal rejection: PASS")

        else:

            raise AssertionError(
                "Conflicting signal accepted."
            )

        assert signal["execution_authorized"] is False

        print("Execution safety lock: PASS")

        print("\nALL SIGNAL BRIDGE TESTS PASSED")
        print("Production databases untouched.")
        print("No broker orders submitted.")


def main():

    command = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "once"
    )

    if command == "test":
        self_test()

    elif command == "once":
        run_once()

    elif command == "report":
        report()

    elif command == "watch":
        watch()

    else:
        raise ValueError("Unknown command.")


if __name__ == "__main__":
    main()
