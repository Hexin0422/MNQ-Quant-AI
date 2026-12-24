
import sys
import json
import hashlib

import pandas as pd
import pandas_market_calendars as mcal
import yfinance as yf

from dataclasses import asdict
from contextlib import closing

import forward_execution as legacy

from forward_contracts import (
    plan_contract,
    validate_calendar
)

from forward_registry import (
    ROOT,
    connect,
    digest,
    utc_now,
    canonical_json
)

from forward_v2 import EXPERIMENT_ID

from forward_ledger import (
    pending_entry,
    get_prediction,
    load_accounts,
    build_entry_plans,
    calculate_settlement,
    append_event
)


# ==================================================
# 1. Rollover configuration
# ==================================================

ROLLOVER_DATE = "2026-12-14"

ENTRY_WINDOW_MINUTES = legacy.ENTRY_WINDOW_MINUTES

EXIT_WINDOW_HOURS = legacy.EXIT_WINDOW_HOURS

EVIDENCE_TYPE = legacy.EVIDENCE_TYPE


def now_utc():
    return pd.Timestamp.now(tz="UTC")


def rollover_start():

    calendar = mcal.get_calendar("CME_Equity")

    schedule = calendar.schedule(
        start_date=ROLLOVER_DATE,
        end_date=ROLLOVER_DATE
    )

    if len(schedule) != 1:
        raise RuntimeError("Invalid rollover session.")

    return schedule.iloc[0]["market_open"]


# ==================================================
# 2. Versioned rollover protocol
# ==================================================

def create_schema(conn):

    conn.executescript("""

        CREATE TABLE IF NOT EXISTS rollover_protocols (

            experiment_id TEXT PRIMARY KEY,

            created_at_utc TEXT NOT NULL,

            protocol_json TEXT NOT NULL,

            protocol_hash TEXT NOT NULL,

            FOREIGN KEY (experiment_id)
                REFERENCES execution_protocols(experiment_id)

        );

        CREATE TRIGGER IF NOT EXISTS
        prevent_rollover_update

        BEFORE UPDATE ON rollover_protocols

        BEGIN
            SELECT RAISE(
                ABORT,
                'Rollover protocol is locked'
            );
        END;

        CREATE TRIGGER IF NOT EXISTS
        prevent_rollover_delete

        BEFORE DELETE ON rollover_protocols

        BEGIN
            SELECT RAISE(
                ABORT,
                'Rollover protocol cannot be deleted'
            );
        END;

    """)


def protocol_record(legacy_protocol):

    config = {

        "experiment_id": EXPERIMENT_ID,

        "effective_entry_date": ROLLOVER_DATE,

        "previous_execution_protocol_hash":
            legacy_protocol["protocol_hash"],

        "selection_policy":
            "Fixed quarterly contract calendar",

        "position_policy":
            "Same contract for entry and exit",

        "account_policy":
            "Continue existing shadow accounts",

        "entry_window_minutes":
            ENTRY_WINDOW_MINUTES,

        "exit_window_hours":
            EXIT_WINDOW_HOURS,

        "price_rule":
            "Open of exact scheduled minute bar",

        "official_performance_scoring":
            False,

        "live_trading": False,

        "source_code": {

            name: digest(ROOT / name)

            for name in [
                "forward_contracts.py",
                "forward_rollover.py"
            ]

        }

    }

    payload = canonical_json(config)

    signature = hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

    return payload, signature


def initialize():

    validate_calendar()

    with closing(connect()) as conn:

        create_schema(conn)

        with conn:

            conn.execute("BEGIN IMMEDIATE")

            original = legacy.verify_execution(conn)

            payload, signature = protocol_record(
                original
            )

            existing = conn.execute(
                """
                SELECT *
                FROM rollover_protocols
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
                        "Rollover protocol changed."
                    )

                print("Rollover already initialized.")
                return

            conn.execute(
                """
                INSERT INTO rollover_protocols
                VALUES (?, ?, ?, ?)
                """,
                (
                    EXPERIMENT_ID,
                    utc_now(),
                    payload,
                    signature
                )
            )

    print("ROLLOVER PROTOCOL INITIALIZED")
    print("Protocol hash:", signature)
    print("Existing accounts preserved.")
    print("Rollover protocol locked: PASS")


def verify_rollover(conn):

    original = legacy.verify_execution(conn)

    payload, signature = protocol_record(original)

    row = conn.execute(
        """
        SELECT *
        FROM rollover_protocols
        WHERE experiment_id = ?
        """,
        (EXPERIMENT_ID,)
    ).fetchone()

    if row is None:
        raise RuntimeError("Initialize rollover first.")

    if (
        row["protocol_hash"] != signature
        or row["protocol_json"] != payload
    ):
        raise RuntimeError(
            "Rollover integrity check failed."
        )

    return row


# ==================================================
# 3. Dynamic contract price acquisition
# ==================================================

def get_contract_price(symbol, scheduled_time):

    started = now_utc()

    bars = yf.download(

        symbol,

        period="5d",

        interval="1m",

        auto_adjust=False,

        multi_level_index=False,

        ignore_tz=False,

        progress=False,

        threads=False,

        timeout=30

    )

    completed = now_utc()

    if bars is None or bars.empty:
        raise RuntimeError(
            f"No minute data for {symbol}."
        )

    if not isinstance(
        bars.index,
        pd.DatetimeIndex
    ):
        raise ValueError("Invalid timestamp index.")

    if bars.index.tz is None:
        raise ValueError("Missing timezone.")

    bars = bars.copy().sort_index()

    bars.index = bars.index.tz_convert("UTC")

    if bars.index.has_duplicates:
        raise ValueError("Duplicate timestamps.")

    # Reuse the original MNQ OHLCV validation.
    evidence = legacy.extract_price(
        bars,
        scheduled_time,
        started,
        completed
    )

    # Identify the actual requested contract rather
    # than the legacy module's fixed contract.
    evidence["contract"] = symbol

    return evidence


# ==================================================
# 4. Entry eligibility
# ==================================================

def eligible(row, protocol, now):

    if row["entry_date"] < ROLLOVER_DATE:
        return False

    if row["status"] != "SHADOW_PENDING_VALIDATION":
        return False

    entry = pd.Timestamp(row["entry_time_utc"])

    exit_time = pd.Timestamp(row["exit_time_utc"])

    registered = pd.Timestamp(
        row["registered_at_utc"]
    )

    locked = pd.Timestamp(
        protocol["created_at_utc"]
    )

    deadline = entry - pd.Timedelta(
        seconds=legacy.MIN_LEAD_SECONDS
    )

    if registered >= deadline or locked >= deadline:
        return False

    if exit_time <= entry:
        return False

    if now < entry + pd.Timedelta(minutes=1):
        return False

    if now > entry + pd.Timedelta(
        minutes=ENTRY_WINDOW_MINUTES
    ):
        return False

    return True


# ==================================================
# 5. Dynamic shadow entry
# ==================================================

def process_entry():

    with closing(connect()) as conn:

        with conn:

            conn.execute("BEGIN IMMEDIATE")

            protocol = verify_rollover(conn)

            if pending_entry(
                conn, EXPERIMENT_ID
            ) is not None:

                print("Previous interval unsettled.")
                return False

            rows = conn.execute(
                """
                SELECT p.*
                FROM predictions AS p

                WHERE p.experiment_id = ?

                AND NOT EXISTS (

                    SELECT 1
                    FROM paper_events AS e

                    WHERE e.experiment_id =
                          p.experiment_id

                    AND e.prediction_id =
                        p.prediction_id

                    AND e.event_type = 'ENTRY'

                )

                ORDER BY p.entry_time_utc
                """,
                (EXPERIMENT_ID,)
            ).fetchall()

            candidates = [

                row for row in rows

                if eligible(
                    row,
                    protocol,
                    now_utc()
                )

            ]

            if not candidates:

                print("No eligible rollover entry.")
                return False

            row = candidates[0]

            contract = plan_contract(
                row["entry_date"],
                row["exit_date"]
            )

            symbol = contract["entry_contract"]

            evidence = get_contract_price(
                symbol,
                row["entry_time_utc"]
            )

            volatility = legacy.frozen_volatility(
                row
            )

            accounts = load_accounts(
                conn,
                EXPERIMENT_ID
            )

            prediction = json.loads(
                row["prediction_json"]
            )

            plans = build_entry_plans(
                accounts,
                prediction,
                evidence["proxy_price"],
                volatility
            )

            if not eligible(
                row,
                protocol,
                now_utc()
            ):
                raise RuntimeError(
                    "Entry capture deadline expired."
                )

            payload = {

                "evidence_type": EVIDENCE_TYPE,

                "execution_protocol_hash":
                    protocol["protocol_hash"],

                "contract": symbol,

                "contract_plan": contract,

                "entry_price":
                    evidence["proxy_price"],

                "daily_vol": volatility,

                "price_evidence": evidence,

                "official_scoring_eligible": False,

                "accounts": {

                    name: asdict(plan)

                    for name, plan in plans.items()

                }

            }

            append_event(
                conn,
                EXPERIMENT_ID,
                row["prediction_id"],
                "ENTRY",
                payload
            )

    print("ROLLOVER SHADOW ENTRY RECORDED")
    print("Contract:", symbol)
    print("Prediction ID:", row["prediction_id"])

    return True


# ==================================================
# 6. Dynamic shadow settlement
# ==================================================

def process_exit():

    with closing(connect()) as conn:

        with conn:

            conn.execute("BEGIN IMMEDIATE")

            protocol = verify_rollover(conn)

            entry = pending_entry(
                conn,
                EXPERIMENT_ID
            )

            if entry is None:
                return False

            row = get_prediction(
                conn,
                EXPERIMENT_ID,
                entry["prediction_id"]
            )

            payload = json.loads(
                entry["payload_json"]
            )

            expected = plan_contract(
                row["entry_date"],
                row["exit_date"]
            )

            if (
                payload["execution_protocol_hash"]
                != protocol["protocol_hash"]

                or payload["evidence_type"]
                != EVIDENCE_TYPE

                or payload["contract_plan"]
                != expected

                or payload["contract"]
                != expected["entry_contract"]
            ):

                raise RuntimeError(
                    "Frozen entry contract mismatch."
                )

            symbol = payload["contract"]

            exit_time = pd.Timestamp(
                row["exit_time_utc"]
            )

            if pd.Timestamp(
                entry["recorded_at_utc"]
            ) >= exit_time:

                raise RuntimeError(
                    "Entry chronology violation."
                )

            if now_utc() < exit_time + pd.Timedelta(
                minutes=1
            ):

                print("Exit bar not available yet.")
                return False

            deadline = exit_time + pd.Timedelta(
                hours=EXIT_WINDOW_HOURS
            )

            if now_utc() > deadline:

                raise RuntimeError(
                    "Settlement deadline missed."
                )

            evidence = get_contract_price(
                symbol,
                exit_time
            )

            results = calculate_settlement(
                payload,
                evidence["proxy_price"]
            )

            if now_utc() > deadline:

                raise RuntimeError(
                    "Settlement deadline expired."
                )

            append_event(
                conn,
                EXPERIMENT_ID,
                row["prediction_id"],
                "SETTLEMENT",
                {

                    "evidence_type": EVIDENCE_TYPE,

                    "execution_protocol_hash":
                        protocol["protocol_hash"],

                    "contract": symbol,

                    "contract_plan": expected,

                    "exit_price":
                        evidence["proxy_price"],

                    "price_evidence": evidence,

                    "official_scoring_eligible":
                        False,

                    "accounts": results

                }
            )

    print("ROLLOVER SHADOW SETTLEMENT RECORDED")
    print("Contract:", symbol)

    for name, result in results.items():

        print(
            name,
            "| Equity:",
            result["state"]["equity"]
        )

    return True


# ==================================================
# 7. Route legacy and rollover execution
# ==================================================

def run():

    with closing(connect()) as conn:

        new_protocol = verify_rollover(conn)

        old_protocol = legacy.verify_execution(conn)

        entry = pending_entry(
            conn,
            EXPERIMENT_ID
        )

    print("FORWARD ROLLOVER EXECUTION")

    # Always settle the existing contract first.
    if entry is not None:

        payload = json.loads(
            entry["payload_json"]
        )

        signature = payload[
            "execution_protocol_hash"
        ]

        if signature == old_protocol["protocol_hash"]:

            print("Routing legacy settlement.")
            legacy.process_exit()

        elif signature == new_protocol["protocol_hash"]:

            print("Routing rollover settlement.")
            process_exit()

        else:

            raise RuntimeError(
                "Unknown execution protocol."
            )

    # Do not open a new interval until the
    # prior interval has settled.
    with closing(connect()) as conn:

        if pending_entry(
            conn,
            EXPERIMENT_ID
        ) is not None:

            print("Waiting for existing settlement.")
            return

    # The December 14 session starts on
    # December 13 in Chicago time.
    if now_utc() < rollover_start():

        print("Legacy execution route.")
        legacy.process_entry()

    else:

        print("Dynamic contract execution route.")
        process_entry()

    print("Execution cycle completed.")
    print("No broker or live orders submitted.")


# ==================================================
# 8. Read-only routing tests
# ==================================================

def self_test():

    first = plan_contract(
        "2026-12-11",
        "2026-12-14"
    )

    assert first["entry_contract"] == "MNQZ26.CME"
    assert first["exit_contract"] == "MNQZ26.CME"

    print("PASS: Original contract preserved")

    second = plan_contract(
        "2026-12-14",
        "2026-12-15"
    )

    assert second["entry_contract"] == "MNQH27.CME"
    assert second["exit_contract"] == "MNQH27.CME"

    print("PASS: New quarterly contract selected")

    assert rollover_start() == pd.Timestamp(
        "2026-12-13T23:00:00Z"
    )

    print("PASS: Rollover session timestamp")

    print("All rollover routing tests passed.")
    print("No database events created.")


# ==================================================
# 9. Command-line interface
# ==================================================

if __name__ == "__main__":

    command = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "run"
    )

    commands = {
        "initialize": initialize,
        "test": self_test,
        "run": run
    }

    if command not in commands:
        raise SystemExit(
            "Commands: initialize, test, run"
        )

    commands[command]()
