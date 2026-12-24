
import sys
import json
import hashlib
import sqlite3
import tempfile

from pathlib import Path
from dataclasses import asdict
from contextlib import closing

import pandas as pd

import forward_portfolio as portfolio

from forward_portfolio import (
    Account,
    EntryPlan,
    direction,
    plan_entry,
    settle_interval
)

from forward_registry import (
    ROOT,
    DB_PATH,
    connect,
    digest,
    utc_now,
    canonical_json
)

from forward_v2 import (
    EXPERIMENT_ID,
    verify
)


# ==================================================
# 1. Account configuration
# ==================================================

STRATEGIES = [
    "Buy_and_Hold",
    "Expanding_Mean",
    "Expanding_Single",
    "Expanding_Single_Auto_Recovery",
    "Cash"
]


# ==================================================
# 2. Database schema
# ==================================================

def create_schema(conn):

    conn.executescript("""

        CREATE TABLE IF NOT EXISTS paper_protocols (

            experiment_id TEXT PRIMARY KEY,

            created_at_utc TEXT NOT NULL,

            protocol_json TEXT NOT NULL,

            protocol_hash TEXT NOT NULL,

            FOREIGN KEY (experiment_id)
                REFERENCES experiments(experiment_id)

        );

        CREATE TABLE IF NOT EXISTS paper_events (

            event_id INTEGER PRIMARY KEY AUTOINCREMENT,

            experiment_id TEXT NOT NULL,

            prediction_id INTEGER NOT NULL,

            event_type TEXT NOT NULL
                CHECK (
                    event_type IN (
                        'ENTRY',
                        'SETTLEMENT'
                    )
                ),

            recorded_at_utc TEXT NOT NULL,

            payload_json TEXT NOT NULL,

            FOREIGN KEY (experiment_id)
                REFERENCES paper_protocols(experiment_id),

            FOREIGN KEY (prediction_id)
                REFERENCES predictions(prediction_id),

            UNIQUE (
                experiment_id,
                prediction_id,
                event_type
            )

        );

    """)

    # Prevent ordinary application-level edits
    for table in (
        "paper_protocols",
        "paper_events"
    ):

        for operation in ("UPDATE", "DELETE"):

            trigger = (
                f"prevent_{table}_{operation.lower()}"
            )

            conn.execute(f"""

                CREATE TRIGGER IF NOT EXISTS {trigger}

                BEFORE {operation} ON {table}

                BEGIN

                    SELECT RAISE(
                        ABORT,
                        'Paper ledger is append-only'
                    );

                END;

            """)

    conn.commit()


# ==================================================
# 3. Accounting protocol
# ==================================================

def accounting_protocol(experiment):

    locked = json.loads(
        experiment["protocol_json"]
    )

    config = locked["configuration"]

    checks = {

        "initial_capital":
            portfolio.INITIAL_CAPITAL,

        "contract_multiplier":
            portfolio.MULTIPLIER,

        "cost_per_side":
            portfolio.COST_PER_SIDE,

        "min_equity":
            portfolio.MIN_EQUITY,

        "max_leverage":
            portfolio.MAX_LEVERAGE,

        "daily_risk_budget":
            portfolio.RISK_BUDGET,

        "drawdown_limit":
            portfolio.DRAWDOWN_LIMIT,

        "cooldown_days":
            portfolio.COOLDOWN

    }

    for name, value in checks.items():

        if config[name] != value:

            raise RuntimeError(
                f"Configuration mismatch: {name}"
            )

    if config["strategies"] != STRATEGIES:

        raise RuntimeError(
            "Strategy configuration mismatch."
        )

    if config["max_contracts"] != 1:

        raise RuntimeError(
            "Maximum contract configuration mismatch."
        )

    protocol = {

        "experiment_id":
            EXPERIMENT_ID,

        "prediction_protocol_hash":
            experiment["protocol_hash"],

        "strategies":
            STRATEGIES,

        "accounting_parameters":
            checks,

        "position_policy":
            "Independent round-trip per interval",

        "cost_policy":
            "Charge entry and exit costs per contract",

        "cooldown_policy":
            "Count settled eligible intervals",

        "risk_volatility_policy":
            "20-day daily return volatility "
            "from frozen feature-date data",

        "execution_mode":
            "Shadow accounting only",

        "execution_evidence":
            "Separate validation protocol required "
            "before production event admission",

        "live_trading":
            False,

        "source_code": {

            "forward_portfolio.py":
                digest(
                    ROOT / "forward_portfolio.py"
                ),

            "forward_ledger.py":
                digest(
                    ROOT / "forward_ledger.py"
                )

        }

    }

    payload = canonical_json(protocol)

    signature = hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

    return payload, signature


# ==================================================
# 4. Initialize persistent accounts
# ==================================================

def initialize():

    with closing(connect()) as conn:

        create_schema(conn)

        with conn:

            conn.execute("BEGIN IMMEDIATE")

            experiment = verify(conn)

            payload, signature = (
                accounting_protocol(experiment)
            )

            existing = conn.execute(
                """
                SELECT *
                FROM paper_protocols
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
                        "Accounting protocol changed. "
                        "A new experiment version is required."
                    )

                print(
                    "Paper accounts already initialized."
                )

                return

            conn.execute(
                """
                INSERT INTO paper_protocols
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
    print("PERSISTENT PAPER ACCOUNTS INITIALIZED")
    print("=" * 60)

    print("Experiment:", EXPERIMENT_ID)

    print("Accounts:", len(STRATEGIES))

    print(
        "Initial capital per account:",
        portfolio.INITIAL_CAPITAL
    )

    print("Accounting protocol hash:", signature)

    print("Database:", DB_PATH)

    print("Accounting protocol locked: PASS")

    print("Original predictions preserved.")

    print("No entry or settlement events created.")


# ==================================================
# 5. Verify accounting integrity
# ==================================================

def verify_accounting(conn):

    experiment = verify(conn)

    payload, signature = (
        accounting_protocol(experiment)
    )

    row = conn.execute(
        """
        SELECT *
        FROM paper_protocols
        WHERE experiment_id = ?
        """,
        (EXPERIMENT_ID,)
    ).fetchone()

    if row is None:

        raise RuntimeError(
            "Initialize paper accounts first."
        )

    if (
        row["protocol_hash"] != signature
        or row["protocol_json"] != payload
    ):

        raise RuntimeError(
            "Accounting integrity check failed."
        )

    return row


# ==================================================
# 6. Recover account state from settlement history
# ==================================================

def load_accounts(conn, experiment_id):

    row = conn.execute(
        """
        SELECT payload_json
        FROM paper_events
        WHERE experiment_id = ?
        AND event_type = 'SETTLEMENT'
        ORDER BY event_id DESC
        LIMIT 1
        """,
        (experiment_id,)
    ).fetchone()

    if row is None:

        return {
            name: Account()
            for name in STRATEGIES
        }

    payload = json.loads(
        row["payload_json"]
    )

    return {

        name: Account(
            **payload["accounts"][name]["state"]
        )

        for name in STRATEGIES

    }


# ==================================================
# 7. Identify unsettled entry
# ==================================================

def pending_entry(conn, experiment_id):

    return conn.execute(
        """
        SELECT entry.*
        FROM paper_events AS entry

        WHERE entry.experiment_id = ?
        AND entry.event_type = 'ENTRY'

        AND NOT EXISTS (

            SELECT 1
            FROM paper_events AS settlement

            WHERE settlement.experiment_id =
                  entry.experiment_id

            AND settlement.prediction_id =
                entry.prediction_id

            AND settlement.event_type =
                'SETTLEMENT'

        )

        ORDER BY entry.event_id

        LIMIT 1
        """,
        (experiment_id,)
    ).fetchone()


# ==================================================
# 8. Load original prediction
# ==================================================

def get_prediction(
    conn,
    experiment_id,
    prediction_id
):

    row = conn.execute(
        """
        SELECT *
        FROM predictions
        WHERE experiment_id = ?
        AND prediction_id = ?
        """,
        (
            experiment_id,
            prediction_id
        )
    ).fetchone()

    if row is None:

        raise ValueError(
            "Prediction not found."
        )

    return row


# ==================================================
# 9. Create five synchronized entry plans
# ==================================================

def build_entry_plans(
    accounts,
    prediction,
    entry_price,
    daily_vol
):

    single = direction(
        prediction["Expanding_Single"]
    )

    mean = direction(
        prediction["Expanding_Mean"]
    )

    desired = {

        "Buy_and_Hold": 1,

        "Expanding_Mean": mean,

        "Expanding_Single": single,

        "Expanding_Single_Auto_Recovery":
            single,

        "Cash": 0

    }

    return {

        name: plan_entry(

            account=accounts[name],

            desired=desired[name],

            entry_price=entry_price,

            daily_vol=daily_vol,

            recovery=(
                name ==
                "Expanding_Single_Auto_Recovery"
            )

        )

        for name in STRATEGIES

    }


# ==================================================
# 10. Low-level event storage
# ==================================================

def append_event(
    conn,
    experiment_id,
    prediction_id,
    event_type,
    payload
):

    if not conn.in_transaction:

        raise RuntimeError(
            "An explicit database transaction is required."
        )

    conn.execute(
        """
        INSERT INTO paper_events (

            experiment_id,

            prediction_id,

            event_type,

            recorded_at_utc,

            payload_json

        )

        VALUES (?, ?, ?, ?, ?)
        """,
        (
            experiment_id,
            prediction_id,
            event_type,
            utc_now(),
            canonical_json(payload)
        )
    )


# ==================================================
# 11. Synthetic entry integration
# ==================================================

def record_test_entry(
    conn,
    prediction_id,
    entry_price,
    daily_vol
):

    # This function deliberately cannot write
    # to the production experiment.

    experiment_id = "SYNTHETIC_TEST"

    with conn:

        conn.execute("BEGIN IMMEDIATE")

        if pending_entry(
            conn,
            experiment_id
        ) is not None:

            raise RuntimeError(
                "Previous interval is unsettled."
            )

        row = get_prediction(
            conn,
            experiment_id,
            prediction_id
        )

        accounts = load_accounts(
            conn,
            experiment_id
        )

        prediction = json.loads(
            row["prediction_json"]
        )

        plans = build_entry_plans(
            accounts,
            prediction,
            entry_price,
            daily_vol
        )

        payload = {

            "evidence_type":
                "SYNTHETIC_TEST_ONLY",

            "entry_price":
                entry_price,

            "daily_vol":
                daily_vol,

            "accounts": {

                name: asdict(plan)

                for name, plan in plans.items()

            }

        }

        append_event(
            conn,
            experiment_id,
            prediction_id,
            "ENTRY",
            payload
        )


# ==================================================
# 12. Settlement calculation
# ==================================================

def calculate_settlement(
    entry_payload,
    exit_price
):

    results = {}

    for name in STRATEGIES:

        data = dict(
            entry_payload["accounts"][name]
        )

        data["account"] = Account(
            **data["account"]
        )

        plan = EntryPlan(**data)

        account, record = settle_interval(
            plan,
            exit_price
        )

        results[name] = {

            "state":
                asdict(account),

            "settlement":
                record

        }

    return results


# ==================================================
# 13. Synthetic settlement integration
# ==================================================

def record_test_settlement(
    conn,
    prediction_id,
    exit_price
):

    experiment_id = "SYNTHETIC_TEST"

    with conn:

        conn.execute("BEGIN IMMEDIATE")

        entry = pending_entry(
            conn,
            experiment_id
        )

        if entry is None:

            raise RuntimeError(
                "No unsettled entry."
            )

        if (
            entry["prediction_id"]
            != prediction_id
        ):

            raise RuntimeError(
                "Prediction ID mismatch."
            )

        payload = json.loads(
            entry["payload_json"]
        )

        results = calculate_settlement(
            payload,
            exit_price
        )

        append_event(
            conn,
            experiment_id,
            prediction_id,
            "SETTLEMENT",
            {

                "evidence_type":
                    "SYNTHETIC_TEST_ONLY",

                "exit_price":
                    exit_price,

                "accounts":
                    results

            }
        )


# ==================================================
# 14. Display persistent account status
# ==================================================

def status():

    with closing(connect()) as conn:

        create_schema(conn)

        verify_accounting(conn)

        accounts = load_accounts(
            conn,
            EXPERIMENT_ID
        )

        events = pd.read_sql_query(
            """
            SELECT
                event_id,
                prediction_id,
                event_type,
                recorded_at_utc
            FROM paper_events
            WHERE experiment_id = ?
            ORDER BY event_id
            """,
            conn,
            params=(EXPERIMENT_ID,)
        )

        pending = pending_entry(
            conn,
            EXPERIMENT_ID
        )

    rows = []

    for name, account in accounts.items():

        rows.append({

            "Strategy": name,

            "Settled Equity ($)":
                account.equity,

            "Net Return (%)":
                (
                    account.equity
                    / portfolio.INITIAL_CAPITAL
                    - 1
                ) * 100,

            "Drawdown (%)":
                (
                    account.equity
                    / account.peak
                    - 1
                ) * 100,

            "Paused":
                account.paused,

            "Cooldown":
                account.cooldown

        })

    print("=" * 60)
    print("FORWARD PAPER PORTFOLIO STATUS")
    print("=" * 60)

    print("Experiment:", EXPERIMENT_ID)

    print("Accounting integrity: PASS")

    print("Recorded events:", len(events))

    print(
        "Unsettled interval:",
        pending["prediction_id"]
        if pending is not None
        else "None"
    )

    print("\n===== ACCOUNT BALANCES =====")

    print(
        pd.DataFrame(rows)
        .round(4)
        .to_string(index=False)
    )

    if not events.empty:

        print("\n===== EVENT LEDGER =====")

        print(
            events.to_string(index=False)
        )

    print(
        "\nSHADOW RESEARCH ONLY. "
        "No live orders or verified fills."
    )


# ==================================================
# 15. Isolated integration tests
# ==================================================

def self_test():

    # All tests use a disposable database.
    # The original research database is untouched.

    with tempfile.TemporaryDirectory() as tmp:

        path = Path(tmp) / "test_ledger.db"

        def test_connect():

            conn = sqlite3.connect(path)

            conn.row_factory = sqlite3.Row

            conn.execute(
                "PRAGMA foreign_keys = ON"
            )

            return conn

        with closing(test_connect()) as conn:

            conn.executescript("""

                CREATE TABLE experiments (

                    experiment_id TEXT PRIMARY KEY

                );

                CREATE TABLE predictions (

                    prediction_id INTEGER PRIMARY KEY,

                    experiment_id TEXT NOT NULL,

                    prediction_json TEXT NOT NULL

                );

            """)

            create_schema(conn)

            with conn:

                conn.execute(
                    "INSERT INTO experiments VALUES (?)",
                    ("SYNTHETIC_TEST",)
                )

                conn.execute(
                    """
                    INSERT INTO paper_protocols
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        "SYNTHETIC_TEST",
                        utc_now(),
                        "{}",
                        "TEST_ONLY"
                    )
                )

                for prediction_id in (1, 2):

                    conn.execute(
                        """
                        INSERT INTO predictions
                        VALUES (?, ?, ?)
                        """,
                        (
                            prediction_id,
                            "SYNTHETIC_TEST",
                            canonical_json({

                                "Expanding_Mean": 0.001,

                                "Expanding_Single": -0.002

                            })
                        )
                    )

            accounts = load_accounts(
                conn,
                "SYNTHETIC_TEST"
            )

            assert len(accounts) == 5

            assert all(

                a.equity == 35000

                for a in accounts.values()

            )

            print(
                "PASS: Five independent initial accounts"
            )

            # Register first synthetic interval
            record_test_entry(
                conn,
                1,
                25000,
                0.01
            )

            assert pending_entry(
                conn,
                "SYNTHETIC_TEST"
            ) is not None

            print(
                "PASS: Entry plans persisted"
            )

            # Attempt overlapping entry
            try:

                record_test_entry(
                    conn,
                    2,
                    25000,
                    0.01
                )

            except RuntimeError:

                print(
                    "PASS: Overlapping interval rejected"
                )

            else:

                raise AssertionError(
                    "Overlapping entry was accepted."
                )

        # Reopen database to simulate restart
        with closing(test_connect()) as conn:

            assert pending_entry(
                conn,
                "SYNTHETIC_TEST"
            ) is not None

            print(
                "PASS: Pending entry survives restart"
            )

            record_test_settlement(
                conn,
                1,
                25100
            )

            accounts = load_accounts(
                conn,
                "SYNTHETIC_TEST"
            )

            assert (
                accounts["Buy_and_Hold"].equity
                == 35197.5
            )

            assert (
                accounts["Expanding_Mean"].equity
                == 35197.5
            )

            assert (
                accounts["Expanding_Single"].equity
                == 34797.5
            )

            assert (
                accounts[
                    "Expanding_Single_Auto_Recovery"
                ].equity
                == 34797.5
            )

            assert (
                accounts["Cash"].equity
                == 35000
            )

            print(
                "PASS: Synchronized account settlement"
            )

            # Attempt duplicate settlement
            try:

                record_test_settlement(
                    conn,
                    1,
                    25100
                )

            except RuntimeError:

                print(
                    "PASS: Duplicate settlement rejected"
                )

            else:

                raise AssertionError(
                    "Duplicate settlement was accepted."
                )

            # Attempt duplicate entry
            try:

                record_test_entry(
                    conn,
                    1,
                    25000,
                    0.01
                )

            except sqlite3.IntegrityError:

                print(
                    "PASS: Duplicate entry rejected"
                )

            else:

                raise AssertionError(
                    "Duplicate entry was accepted."
                )

            # Attempt modifying an existing event
            try:

                with conn:

                    conn.execute(
                        """
                        UPDATE paper_events
                        SET payload_json = '{}'
                        """
                    )

            except sqlite3.IntegrityError:

                print(
                    "PASS: Ledger modification rejected"
                )

            else:

                raise AssertionError(
                    "Ledger modification was accepted."
                )

        # Reopen again to verify settled balances
        with closing(test_connect()) as conn:

            accounts = load_accounts(
                conn,
                "SYNTHETIC_TEST"
            )

            assert (
                accounts["Buy_and_Hold"].equity
                == 35197.5
            )

            assert (
                accounts["Expanding_Single"].equity
                == 34797.5
            )

            assert pending_entry(
                conn,
                "SYNTHETIC_TEST"
            ) is None

            print(
                "PASS: Settled balances survive restart"
            )

    print("\nAll synthetic ledger tests passed.")

    print("Original forward database untouched.")


# ==================================================
# 16. Command-line interface
# ==================================================

if __name__ == "__main__":

    command = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "status"
    )

    commands = {

        "initialize": initialize,

        "status": status,

        "test": self_test

    }

    if command not in commands:

        raise SystemExit(
            "Commands: initialize, status, test"
        )

    commands[command]()
