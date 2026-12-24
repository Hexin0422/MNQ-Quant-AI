
import sys
import json
import math
import hashlib

import pandas as pd
import numpy as np
import yfinance as yf

from contextlib import closing
from dataclasses import asdict

from forward_registry import (
    ROOT,
    connect,
    digest,
    utc_now,
    canonical_json
)

from forward_data import read_history

from forward_v2 import EXPERIMENT_ID

from forward_ledger import (
    verify_accounting,
    load_accounts,
    pending_entry,
    get_prediction,
    build_entry_plans,
    calculate_settlement,
    append_event
)


# ==================================================
# 1. Execution configuration
# ==================================================

CONTRACT = "MNQZ26.CME"

CONTRACT_EXPIRY = "2026-12-18"

ENTRY_WINDOW_MINUTES = 60

EXIT_WINDOW_HOURS = 48

MIN_LEAD_SECONDS = 60

EVIDENCE_TYPE = "YAHOO_MINUTE_BAR_PROXY"


def now_utc():

    return pd.Timestamp.now(tz="UTC")


# ==================================================
# 2. Execution protocol database
# ==================================================

def create_schema(conn):

    conn.executescript("""

        CREATE TABLE IF NOT EXISTS execution_protocols (

            experiment_id TEXT PRIMARY KEY,

            created_at_utc TEXT NOT NULL,

            protocol_json TEXT NOT NULL,

            protocol_hash TEXT NOT NULL,

            FOREIGN KEY (experiment_id)
                REFERENCES paper_protocols(experiment_id)

        );

        CREATE TRIGGER IF NOT EXISTS
        prevent_execution_protocol_update

        BEFORE UPDATE ON execution_protocols

        BEGIN

            SELECT RAISE(
                ABORT,
                'Execution protocol is locked'
            );

        END;

        CREATE TRIGGER IF NOT EXISTS
        prevent_execution_protocol_delete

        BEFORE DELETE ON execution_protocols

        BEGIN

            SELECT RAISE(
                ABORT,
                'Execution protocol cannot be deleted'
            );

        END;

    """)


# ==================================================
# 3. Lock execution rules
# ==================================================

def execution_protocol(accounting):

    config = {

        "experiment_id":
            EXPERIMENT_ID,

        "accounting_protocol_hash":
            accounting["protocol_hash"],

        "contract":
            CONTRACT,

        "contract_expiry":
            CONTRACT_EXPIRY,

        "data_source":
            "Yahoo Finance via yfinance",

        "interval":
            "1m",

        "price_rule":
            "Open of exact scheduled minute bar",

        "entry_capture_minutes":
            ENTRY_WINDOW_MINUTES,

        "exit_capture_hours":
            EXIT_WINDOW_HOURS,

        "minimum_lead_seconds":
            MIN_LEAD_SECONDS,

        "missing_price_policy":
            "Reject; no substitute price",

        "risk_volatility":
            "20 completed daily returns "
            "from registered feature snapshot",

        "execution_mode":
            "Shadow proxy accounting only",

        "verified_broker_fills":
            False,

        "official_performance_scoring":
            False,

        "live_trading":
            False,

        "source_code_hash":
            digest(ROOT / "forward_execution.py")

    }

    payload = canonical_json(config)

    signature = hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

    return payload, signature


def initialize():

    with closing(connect()) as conn:

        create_schema(conn)

        with conn:

            conn.execute("BEGIN IMMEDIATE")

            accounting = verify_accounting(conn)

            payload, signature = (
                execution_protocol(accounting)
            )

            existing = conn.execute(
                """
                SELECT *
                FROM execution_protocols
                WHERE experiment_id = ?
                """,
                (EXPERIMENT_ID,)
            ).fetchone()

            if existing is not None:

                if (
                    existing["protocol_hash"]
                    != signature
                    or existing["protocol_json"]
                    != payload
                ):

                    raise RuntimeError(
                        "Execution protocol changed."
                    )

                print(
                    "Execution protocol already initialized."
                )

                return

            conn.execute(
                """
                INSERT INTO execution_protocols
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
    print("FORWARD EXECUTION INITIALIZED")
    print("=" * 60)

    print("Experiment:", EXPERIMENT_ID)

    print("Contract:", CONTRACT)

    print("Protocol hash:", signature)

    print("Execution protocol locked: PASS")

    print("Mode: Shadow proxy accounting")

    print("No orders submitted.")


def verify_execution(conn):

    accounting = verify_accounting(conn)

    payload, signature = (
        execution_protocol(accounting)
    )

    row = conn.execute(
        """
        SELECT *
        FROM execution_protocols
        WHERE experiment_id = ?
        """,
        (EXPERIMENT_ID,)
    ).fetchone()

    if row is None:

        raise RuntimeError(
            "Initialize execution first."
        )

    if (
        row["protocol_hash"] != signature
        or row["protocol_json"] != payload
    ):

        raise RuntimeError(
            "Execution protocol integrity failed."
        )

    return row


# ==================================================
# 4. Download timestamped contract data
# ==================================================

def download_bars():

    started = now_utc()

    data = yf.download(

        CONTRACT,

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

    if data is None or data.empty:

        raise RuntimeError(
            "No intraday contract data returned."
        )

    if not isinstance(
        data.index,
        pd.DatetimeIndex
    ):

        raise ValueError(
            "Invalid market timestamp index."
        )

    if data.index.tz is None:

        raise ValueError(
            "Market timestamps lack timezone information."
        )

    data = data.copy()

    data.index = data.index.tz_convert("UTC")

    data = data.sort_index()

    if data.index.has_duplicates:

        raise ValueError(
            "Duplicate market timestamps."
        )

    return data, started, completed


# ==================================================
# 5. Validate exact minute-bar evidence
# ==================================================

def extract_price(
    data,
    scheduled_time,
    started,
    completed
):

    scheduled_time = pd.Timestamp(
        scheduled_time
    )

    if scheduled_time.tzinfo is None:

        raise ValueError(
            "Scheduled timestamp lacks timezone."
        )

    scheduled_time = (
        scheduled_time.tz_convert("UTC")
    )

    bar_end = scheduled_time + pd.Timedelta(
        minutes=1
    )

    if started < bar_end:

        raise RuntimeError(
            "Scheduled minute bar is not complete."
        )

    if completed < started:

        raise RuntimeError(
            "Invalid download chronology."
        )

    if scheduled_time not in data.index:

        raise RuntimeError(
            "Exact scheduled minute is unavailable. "
            "No substitute price accepted."
        )

    row = data.loc[scheduled_time]

    values = {

        field: float(row[field])

        for field in [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        ]

    }

    if not all(
        math.isfinite(x)
        for x in values.values()
    ):

        raise ValueError(
            "Invalid minute-bar values."
        )

    if min(
        values["Open"],
        values["High"],
        values["Low"],
        values["Close"]
    ) <= 0:

        raise ValueError(
            "Non-positive contract price."
        )

    if values["Volume"] <= 0:

        raise ValueError(
            "No recorded trading volume."
        )

    if (
        values["High"]
        < max(
            values["Open"],
            values["Close"],
            values["Low"]
        )
        or values["Low"]
        > min(
            values["Open"],
            values["Close"],
            values["High"]
        )
    ):

        raise ValueError(
            "Invalid OHLC relationships."
        )

    price = values["Open"]

    if not np.isclose(
        price / 0.25,
        round(price / 0.25),
        atol=1e-6,
        rtol=0
    ):

        raise ValueError(
            "Price does not match MNQ tick size."
        )

    return {

        "evidence_type":
            EVIDENCE_TYPE,

        "contract":
            CONTRACT,

        "bar_time_utc":
            scheduled_time.isoformat(),

        "download_started_utc":
            started.isoformat(),

        "download_completed_utc":
            completed.isoformat(),

        "proxy_price":
            price,

        "ohlcv":
            values,

        "verified_fill":
            False

    }


def get_price(scheduled_time):

    data, started, completed = (
        download_bars()
    )

    return extract_price(
        data,
        scheduled_time,
        started,
        completed
    )


# ==================================================
# 6. Recover frozen risk volatility
# ==================================================

def frozen_volatility(prediction):

    snapshot_id = prediction["snapshot_id"]

    directory = (
        ROOT
        / "data/forward/snapshots"
        / snapshot_id
    )

    market_path = directory / "MNQ_daily.csv"

    macro_path = directory / "macro_daily.csv"

    hashes = json.loads(
        prediction["snapshot_hashes_json"]
    )

    if digest(market_path) != hashes["market"]:

        raise RuntimeError(
            "Frozen market snapshot changed."
        )

    if digest(macro_path) != hashes["macro"]:

        raise RuntimeError(
            "Frozen macro snapshot changed."
        )

    market = read_history(market_path)

    feature_date = pd.Timestamp(
        prediction["feature_date"]
    )

    close = market.loc[
        market.index <= feature_date,
        "Close"
    ].astype(float)

    if (
        close.empty
        or close.index[-1] != feature_date
    ):

        raise RuntimeError(
            "Feature observation missing."
        )

    returns = close.pct_change(
        fill_method=None
    ).tail(20)

    if (
        len(returns) != 20
        or not np.isfinite(returns).all()
    ):

        raise RuntimeError(
            "Invalid frozen volatility sample."
        )

    return float(returns.std())


# ==================================================
# 7. Check prospective execution eligibility
# ==================================================

def eligible_prediction(row, protocol, now):

    entry = pd.Timestamp(
        row["entry_time_utc"]
    )

    exit_time = pd.Timestamp(
        row["exit_time_utc"]
    )

    registered = pd.Timestamp(
        row["registered_at_utc"]
    )

    locked = pd.Timestamp(
        protocol["created_at_utc"]
    )

    deadline = entry - pd.Timedelta(
        seconds=MIN_LEAD_SECONDS
    )

    if registered >= deadline:

        return False

    if locked >= deadline:

        return False

    if exit_time <= entry:

        return False

    if row["exit_date"] >= CONTRACT_EXPIRY:

        return False

    if row["status"] != "SHADOW_PENDING_VALIDATION":

        return False

    if now < entry + pd.Timedelta(minutes=1):

        return False

    if now > entry + pd.Timedelta(
        minutes=ENTRY_WINDOW_MINUTES
    ):

        return False

    return True


# ==================================================
# 8. Record shadow entry
# ==================================================

def process_entry():

    with closing(connect()) as conn:

        with conn:

            conn.execute("BEGIN IMMEDIATE")

            protocol = verify_execution(conn)

            if pending_entry(
                conn,
                EXPERIMENT_ID
            ) is not None:

                print(
                    "Entry skipped: previous interval "
                    "is unsettled."
                )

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

            now = now_utc()

            candidates = [

                row for row in rows

                if eligible_prediction(
                    row,
                    protocol,
                    now
                )

            ]

            if not candidates:

                print(
                    "No eligible shadow entry "
                    "at the current time."
                )

                return False

            row = candidates[0]

            evidence = get_price(
                row["entry_time_utc"]
            )

            volatility = frozen_volatility(row)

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

            if not eligible_prediction(
                row,
                protocol,
                now_utc()
            ):

                raise RuntimeError(
                    "Entry capture window expired."
                )

            payload = {

                "evidence_type":
                    EVIDENCE_TYPE,

                "execution_protocol_hash":
                    protocol["protocol_hash"],

                "contract":
                    CONTRACT,

                "entry_price":
                    evidence["proxy_price"],

                "daily_vol":
                    volatility,

                "price_evidence":
                    evidence,

                "official_scoring_eligible":
                    False,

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

    print("=" * 60)
    print("SHADOW ENTRY RECORDED")
    print("=" * 60)

    print("Contract:", CONTRACT)

    print(
        "Prediction ID:",
        row["prediction_id"]
    )

    print(
        "Entry proxy:",
        evidence["proxy_price"]
    )

    for name, plan in plans.items():

        print(
            name,
            "| Contracts:", plan.contracts,
            "| Risk decision:", plan.reason
        )

    print("No broker fills or live orders.")

    return True


# ==================================================
# 9. Record shadow settlement
# ==================================================

def process_exit():

    with closing(connect()) as conn:

        with conn:

            conn.execute("BEGIN IMMEDIATE")

            protocol = verify_execution(conn)

            entry = pending_entry(
                conn,
                EXPERIMENT_ID
            )

            if entry is None:

                print("No unsettled shadow interval.")

                return False

            row = get_prediction(
                conn,
                EXPERIMENT_ID,
                entry["prediction_id"]
            )

            payload = json.loads(
                entry["payload_json"]
            )

            if (
                payload["contract"] != CONTRACT
                or payload["evidence_type"]
                != EVIDENCE_TYPE
                or payload["execution_protocol_hash"]
                != protocol["protocol_hash"]
            ):

                raise RuntimeError(
                    "Entry evidence mismatch."
                )

            exit_time = pd.Timestamp(
                row["exit_time_utc"]
            )

            entry_recorded = pd.Timestamp(
                entry["recorded_at_utc"]
            )

            if entry_recorded >= exit_time:

                raise RuntimeError(
                    "Entry was recorded too late."
                )

            now = now_utc()

            available_at = (
                exit_time
                + pd.Timedelta(minutes=1)
            )

            deadline = (
                exit_time
                + pd.Timedelta(
                    hours=EXIT_WINDOW_HOURS
                )
            )

            if now < available_at:

                print(
                    "Exit observation is not available yet."
                )

                return False

            if now > deadline:

                raise RuntimeError(
                    "Settlement capture deadline missed. "
                    "Manual evidence review required."
                )

            evidence = get_price(exit_time)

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

                    "evidence_type":
                        EVIDENCE_TYPE,

                    "execution_protocol_hash":
                        protocol["protocol_hash"],

                    "contract":
                        CONTRACT,

                    "exit_price":
                        evidence["proxy_price"],

                    "price_evidence":
                        evidence,

                    "official_scoring_eligible":
                        False,

                    "accounts":
                        results

                }
            )

    print("=" * 60)
    print("SHADOW SETTLEMENT RECORDED")
    print("=" * 60)

    print(
        "Prediction ID:",
        row["prediction_id"]
    )

    print(
        "Exit proxy:",
        evidence["proxy_price"]
    )

    for name, result in results.items():

        state = result["state"]

        settlement = result["settlement"]

        print(
            name,
            "| Net PnL:",
            round(settlement["Net_PnL"], 2),
            "| Equity:",
            round(state["equity"], 2)
        )

    print(
        "Research proxy results only. "
        "Not verified broker performance."
    )

    return True


# ==================================================
# 10. Run one execution cycle
# ==================================================

def run():

    print("=" * 60)
    print("FORWARD SHADOW EXECUTION")
    print("=" * 60)

    print("UTC:", utc_now())

    print("Contract:", CONTRACT)

    # Settle the previous interval first.
    process_exit()

    # Only then consider a new interval.
    process_entry()

    print("\nExecution cycle completed.")

    print("No live orders submitted.")


# ==================================================
# 11. Market connectivity test
# ==================================================

def probe():

    data, started, completed = (
        download_bars()
    )

    print("=" * 60)
    print("INTRADAY MARKET DATA PROBE")
    print("=" * 60)

    print("Contract:", CONTRACT)

    print("Observations:", len(data))

    print("First timestamp:", data.index.min())

    print("Latest timestamp:", data.index.max())

    print("Download UTC:", completed)

    print("\nLatest observations:")

    print(data.tail().to_string())

    print("\nTimezone validation: PASS")

    print("Market data connection: PASS")

    print("No ledger events created.")


# ==================================================
# 12. Synthetic price validation tests
# ==================================================

def self_test():

    timestamp = pd.Timestamp(
        "2026-12-10T23:00:00Z"
    )

    data = pd.DataFrame(

        {
            "Open": [27000.0],
            "High": [27010.0],
            "Low": [26990.0],
            "Close": [27005.0],
            "Volume": [100]
        },

        index=pd.DatetimeIndex([timestamp])

    )

    started = timestamp + pd.Timedelta(
        minutes=2
    )

    completed = started + pd.Timedelta(
        seconds=1
    )

    result = extract_price(
        data,
        timestamp,
        started,
        completed
    )

    assert result["proxy_price"] == 27000.0

    assert not result["verified_fill"]

    print("PASS: Exact timestamp price extraction")

    try:

        extract_price(
            data,
            timestamp - pd.Timedelta(minutes=1),
            started,
            completed
        )

    except RuntimeError:

        print("PASS: Missing exact timestamp rejected")

    else:

        raise AssertionError(
            "Missing timestamp was accepted."
        )

    try:

        extract_price(
            data,
            timestamp,
            timestamp,
            completed
        )

    except RuntimeError:

        print("PASS: Incomplete bar rejected")

    else:

        raise AssertionError(
            "Incomplete bar was accepted."
        )

    print("\nAll synthetic price checks passed.")

    print("Original database untouched.")


# ==================================================
# 13. Command-line interface
# ==================================================

if __name__ == "__main__":

    command = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "run"
    )

    commands = {

        "initialize":
            initialize,

        "probe":
            probe,

        "run":
            run,

        "test":
            self_test

    }

    if command not in commands:

        raise SystemExit(
            "Commands: initialize, probe, run, test"
        )

    commands[command]()
