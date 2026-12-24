
import sys
import json
import hashlib
import sqlite3
import tempfile

from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]

DB_PATH = ROOT / "data" / "broker" / "paper_ledger.db"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def canonical_json(data):
    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False
    )


def digest(data):
    return hashlib.sha256(
        canonical_json(data).encode("utf-8")
    ).hexdigest()


@contextmanager
def connect(db_path=DB_PATH):

    db_path = Path(db_path)
    db_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    conn = sqlite3.connect(
        db_path,
        timeout=10
    )

    conn.row_factory = sqlite3.Row

    try:

        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = FULL")

        yield conn

        conn.commit()

    except Exception:

        conn.rollback()
        raise

    finally:

        conn.close()


def initialize(db_path=DB_PATH):

    with connect(db_path) as conn:

        conn.executescript("""
        CREATE TABLE IF NOT EXISTS order_intents (

            intent_id INTEGER PRIMARY KEY AUTOINCREMENT,
            intent_key TEXT NOT NULL UNIQUE,
            account_ref TEXT NOT NULL,
            strategy TEXT NOT NULL,
            con_id INTEGER NOT NULL CHECK(con_id > 0),
            symbol TEXT NOT NULL CHECK(symbol = 'MNQ'),
            action TEXT NOT NULL
                CHECK(action IN ('BUY', 'SELL')),
            quantity INTEGER NOT NULL
                CHECK(quantity = 1),
            payload_json TEXT NOT NULL,
            payload_hash TEXT NOT NULL,
            created_at_utc TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS order_events (

            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            intent_id INTEGER NOT NULL,
            event_type TEXT NOT NULL,
            recorded_at_utc TEXT NOT NULL,
            payload_json TEXT NOT NULL,

            FOREIGN KEY(intent_id)
                REFERENCES order_intents(intent_id)
        );

        CREATE TABLE IF NOT EXISTS executions (

            execution_id TEXT PRIMARY KEY,
            intent_id INTEGER NOT NULL,
            broker_order_id INTEGER NOT NULL,
            permanent_id INTEGER,
            quantity TEXT NOT NULL,
            price TEXT NOT NULL,
            execution_time TEXT NOT NULL,
            recorded_at_utc TEXT NOT NULL,
            payload_json TEXT NOT NULL,

            FOREIGN KEY(intent_id)
                REFERENCES order_intents(intent_id)
        );

        CREATE TABLE IF NOT EXISTS account_snapshots (

            snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
            account_ref TEXT NOT NULL,
            recorded_at_utc TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            payload_hash TEXT NOT NULL
        );
        """)

        # Make the ledger append-only.
        for table in (
            "order_intents",
            "order_events",
            "executions",
            "account_snapshots"
        ):

            for operation in ("UPDATE", "DELETE"):

                trigger = (
                    f"protect_{table}_{operation.lower()}"
                )

                conn.execute(f"""
                CREATE TRIGGER IF NOT EXISTS {trigger}
                BEFORE {operation} ON {table}
                BEGIN
                    SELECT RAISE(
                        ABORT,
                        'Broker ledger is append-only'
                    );
                END;
                """)


def create_intent(
    intent_key,
    account_ref,
    strategy,
    con_id,
    action,
    quantity=1,
    db_path=DB_PATH
):

    if not all(
        isinstance(x, str) and x.strip()
        for x in (
            intent_key,
            account_ref,
            strategy
        )
    ):
        raise ValueError("Invalid intent identifiers.")

    if type(con_id) is not int or con_id <= 0:
        raise ValueError("Invalid contract ID.")

    if action not in ("BUY", "SELL"):
        raise ValueError("Invalid order action.")

    if type(quantity) is not int or quantity != 1:
        raise ValueError("Only one contract is permitted.")

    payload = {
        "intent_key": intent_key,
        "account_ref": account_ref,
        "strategy": strategy,
        "con_id": con_id,
        "symbol": "MNQ",
        "action": action,
        "quantity": quantity
    }

    payload_hash = digest(payload)

    with connect(db_path) as conn:

        conn.execute("BEGIN IMMEDIATE")

        existing = conn.execute("""
            SELECT intent_id, payload_hash
            FROM order_intents
            WHERE intent_key = ?
        """, (intent_key,)).fetchone()

        if existing:

            if existing["payload_hash"] != payload_hash:
                raise RuntimeError(
                    "Intent key collision: payload differs."
                )

            return {
                "intent_id": existing["intent_id"],
                "created": False,
                "duplicate_prevented": True
            }

        cursor = conn.execute("""
            INSERT INTO order_intents (
                intent_key,
                account_ref,
                strategy,
                con_id,
                symbol,
                action,
                quantity,
                payload_json,
                payload_hash,
                created_at_utc
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            intent_key,
            account_ref,
            strategy,
            con_id,
            "MNQ",
            action,
            quantity,
            canonical_json(payload),
            payload_hash,
            utc_now()
        ))

        intent_id = cursor.lastrowid

        conn.execute("""
            INSERT INTO order_events (
                intent_id,
                event_type,
                recorded_at_utc,
                payload_json
            )
            VALUES (?, ?, ?, ?)
        """, (
            intent_id,
            "INTENT_CREATED",
            utc_now(),
            canonical_json(payload)
        ))

        return {
            "intent_id": intent_id,
            "created": True,
            "duplicate_prevented": False
        }


def record_snapshot(
    account_ref,
    snapshot,
    db_path=DB_PATH
):

    if not account_ref:
        raise ValueError("Missing account reference.")

    if snapshot.get("connected") is not True:
        raise RuntimeError("Disconnected snapshot rejected.")

    if snapshot.get("order_submission_enabled") is not False:
        raise RuntimeError("Read-only snapshot required.")

    with connect(db_path) as conn:

        cursor = conn.execute("""
            INSERT INTO account_snapshots (
                account_ref,
                recorded_at_utc,
                payload_json,
                payload_hash
            )
            VALUES (?, ?, ?, ?)
        """, (
            account_ref,
            utc_now(),
            canonical_json(snapshot),
            digest(snapshot)
        ))

        return cursor.lastrowid


def report(db_path=DB_PATH):

    tables = (
        "order_intents",
        "order_events",
        "executions",
        "account_snapshots"
    )

    with connect(db_path) as conn:

        result = {}

        for table in tables:

            row = conn.execute(
                f"SELECT COUNT(*) AS n FROM {table}"
            ).fetchone()

            result[table] = row["n"]

        result["integrity"] = conn.execute(
            "PRAGMA integrity_check"
        ).fetchone()[0]

        result["foreign_key_violations"] = len(
            conn.execute(
                "PRAGMA foreign_key_check"
            ).fetchall()
        )

    return result


def self_test():

    # Never write synthetic orders to production.
    with tempfile.TemporaryDirectory() as directory:

        path = Path(directory) / "test_ledger.db"

        initialize(path)

        arguments = {
            "intent_key": "TEST_SIGNAL_001",
            "account_ref": "TEST_ACCOUNT",
            "strategy": "Expanding_Single",
            "con_id": 840227399,
            "action": "BUY",
            "quantity": 1,
            "db_path": path
        }

        first = create_intent(**arguments)

        assert first["created"] is True

        print("Intent creation: PASS")

        second = create_intent(**arguments)

        assert second["created"] is False
        assert second["duplicate_prevented"] is True

        assert (
            first["intent_id"]
            == second["intent_id"]
        )

        print("Duplicate protection: PASS")

        try:

            create_intent(**{
                **arguments,
                "action": "SELL"
            })

        except RuntimeError:

            print("Conflicting intent rejection: PASS")

        else:

            raise AssertionError(
                "Conflicting intent was accepted."
            )

        try:

            create_intent(**{
                **arguments,
                "quantity": 2
            })

        except ValueError:

            print("Quantity validation: PASS")

        else:

            raise AssertionError(
                "Invalid quantity accepted."
            )

        snapshot = {
            "timestamp_utc": utc_now(),
            "connected": True,
            "positions_verified": True,
            "positions": [],
            "open_orders_verified": True,
            "open_orders": [],
            "order_submission_enabled": False
        }

        record_snapshot(
            "TEST_ACCOUNT",
            snapshot,
            path
        )

        print("Snapshot storage: PASS")

        for statement in (
            "UPDATE order_intents SET quantity = 1",
            "DELETE FROM order_intents"
        ):

            try:

                with connect(path) as conn:
                    conn.execute(statement)

            except sqlite3.IntegrityError:

                pass

            else:

                raise AssertionError(
                    "Append-only protection failed."
                )

        print("Append-only protection: PASS")

        result = report(path)

        assert result["order_intents"] == 1
        assert result["order_events"] == 1
        assert result["executions"] == 0
        assert result["account_snapshots"] == 1
        assert result["integrity"] == "ok"
        assert result["foreign_key_violations"] == 0

        print("Database integrity: PASS")
        print("Foreign key integrity: PASS")

        print(json.dumps(result, indent=4))

        print("\nALL BROKER LEDGER TESTS PASSED")
        print("Production database untouched.")


def capture_snapshot():

    from broker.ibkr_state import StateBroker

    broker = StateBroker()

    try:

        broker.connect()

        account = broker.get_accounts()[0]

        # Avoid storing the raw account number.
        account_ref = digest({
            "broker": "IBKR",
            "account": account
        })

        snapshot = broker.get_snapshot()

        snapshot_id = record_snapshot(
            account_ref,
            snapshot
        )

        print("Snapshot ID:", snapshot_id)
        print("Snapshot storage: PASS")

        print(json.dumps(snapshot, indent=4))

    finally:

        broker.disconnect()


def main():

    command = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "report"
    )

    if command == "test":

        self_test()

    elif command == "init":

        initialize()

        print("Broker database initialized.")
        print("Path:", DB_PATH)

    elif command == "snapshot":

        initialize()
        capture_snapshot()

    elif command == "report":

        if not DB_PATH.exists():
            raise FileNotFoundError(
                "Run the init command first."
            )

        print(json.dumps(
            report(),
            indent=4
        ))

    else:

        raise ValueError("Unknown command.")


if __name__ == "__main__":
    main()
