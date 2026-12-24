
import sys
import json
import math
import tempfile

from pathlib import Path
from getpass import getpass
from datetime import datetime, timezone, timedelta

from broker.broker_ledger import (
    ROOT,
    connect,
    digest,
    utc_now
)


SAFETY_DB = ROOT / "data/broker/paper_safety.db"

INITIAL_CAPITAL = 35000.0
MIN_EQUITY = 5000.0
MAX_CONTRACTS = 1
MULTIPLIER = 2.0
MAX_LEVERAGE = 3.0
DAILY_RISK_BUDGET = 0.03
MAX_DRAWDOWN = 0.15
MAX_SNAPSHOT_AGE = 30


def account_reference(account):

    return digest({
        "broker": "IBKR",
        "account": account
    })


class SafetyError(RuntimeError):
    pass


class SafetyStore:

    def __init__(self, db_path=SAFETY_DB):

        self.db_path = Path(db_path)

        with connect(self.db_path) as conn:

            conn.execute("""
                CREATE TABLE IF NOT EXISTS safety_state (
                    id INTEGER PRIMARY KEY CHECK(id = 1),
                    account_ref TEXT,
                    halted INTEGER NOT NULL
                        CHECK(halted IN (0, 1)),
                    reason TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
            """)

            conn.execute("""
                INSERT OR IGNORE INTO safety_state
                VALUES (1, NULL, 1, ?, ?)
            """, (
                "Default safety lock",
                utc_now()
            ))

    def status(self):

        with connect(self.db_path) as conn:

            row = conn.execute("""
                SELECT *
                FROM safety_state
                WHERE id = 1
            """).fetchone()

            return dict(row)

    def enroll(self, account_ref):

        if not account_ref:
            raise SafetyError("Invalid account reference.")

        with connect(self.db_path) as conn:

            conn.execute("BEGIN IMMEDIATE")

            row = conn.execute("""
                SELECT account_ref
                FROM safety_state
                WHERE id = 1
            """).fetchone()

            existing = row["account_ref"]

            if existing and existing != account_ref:
                raise SafetyError(
                    "A different account is already enrolled."
                )

            conn.execute("""
                UPDATE safety_state
                SET account_ref = ?,
                    halted = 1,
                    reason = ?,
                    updated_at_utc = ?
                WHERE id = 1
            """, (
                account_ref,
                "Account enrolled; safety lock active",
                utc_now()
            ))

    def halt(self, reason="Manual emergency stop"):

        with connect(self.db_path) as conn:

            conn.execute("""
                UPDATE safety_state
                SET halted = 1,
                    reason = ?,
                    updated_at_utc = ?
                WHERE id = 1
            """, (
                reason,
                utc_now()
            ))

    def arm_preview(self):

        with connect(self.db_path) as conn:

            conn.execute("BEGIN IMMEDIATE")

            row = conn.execute("""
                SELECT account_ref
                FROM safety_state
                WHERE id = 1
            """).fetchone()

            if not row["account_ref"]:
                raise SafetyError(
                    "No enrolled account."
                )

            conn.execute("""
                UPDATE safety_state
                SET halted = 0,
                    reason = ?,
                    updated_at_utc = ?
                WHERE id = 1
            """, (
                "Risk preview enabled; orders disabled",
                utc_now()
            ))

    def verify_account(self, account_ref):

        expected = self.status()["account_ref"]

        if not expected or expected != account_ref:

            raise SafetyError(
                "Account whitelist verification failed."
            )

        return True


def validate_snapshot(snapshot):

    if snapshot.get("connected") is not True:
        raise SafetyError("Broker disconnected.")

    if snapshot.get("requested_mode") != "PAPER":
        raise SafetyError("Unexpected requested mode.")

    if snapshot.get("order_submission_enabled") is not False:
        raise SafetyError("Read-only mode required.")

    if snapshot.get("positions_verified") is not True:
        raise SafetyError("Positions not verified.")

    if snapshot.get("open_orders_verified") is not True:
        raise SafetyError("Open orders not verified.")

    timestamp = datetime.fromisoformat(
        snapshot["timestamp_utc"]
    )

    if timestamp.tzinfo is None:
        raise SafetyError("Invalid snapshot timezone.")

    age = (
        datetime.now(timezone.utc) - timestamp
    ).total_seconds()

    if age < 0 or age > MAX_SNAPSHOT_AGE:
        raise SafetyError("Stale account snapshot.")

    positions = snapshot.get("positions")
    orders = snapshot.get("open_orders")

    if not isinstance(positions, list):
        raise SafetyError("Invalid position data.")

    if not isinstance(orders, list):
        raise SafetyError("Invalid order data.")

    # This stage only supports entry from a flat account.

    if positions:
        raise SafetyError(
            "Existing positions require reconciliation."
        )

    if orders:
        raise SafetyError(
            "Existing open orders require reconciliation."
        )

    return True


class RiskEngine:

    def __init__(self, store):
        self.store = store

    def preview(
        self,
        account_ref,
        snapshot,
        action,
        quantity,
        price,
        daily_volatility,
        equity,
        peak_equity,
        pending_local_orders=False
    ):

        self.store.verify_account(account_ref)

        if self.store.status()["halted"]:
            raise SafetyError("Kill switch is active.")

        validate_snapshot(snapshot)

        if pending_local_orders:
            raise SafetyError(
                "Unresolved local orders."
            )

        if action not in ("BUY", "SELL"):
            raise SafetyError("Invalid order direction.")

        if type(quantity) is not int:
            raise SafetyError("Invalid quantity type.")

        if not 1 <= quantity <= MAX_CONTRACTS:
            raise SafetyError("Position limit exceeded.")

        values = [
            price,
            daily_volatility,
            equity,
            peak_equity
        ]

        if not all(
            isinstance(x, (int, float))
            and not isinstance(x, bool)
            and math.isfinite(x)
            and x > 0
            for x in values
        ):
            raise SafetyError("Invalid risk inputs.")

        if equity < MIN_EQUITY:
            self.store.halt("Minimum equity breached")
            raise SafetyError("Insufficient strategy equity.")

        if peak_equity < equity:
            raise SafetyError("Invalid equity peak.")

        drawdown = 1 - equity / peak_equity

        if drawdown >= MAX_DRAWDOWN:
            self.store.halt("Drawdown threshold breached")
            raise SafetyError("Maximum drawdown exceeded.")

        notional = price * MULTIPLIER * quantity

        leverage = notional / equity

        daily_risk = notional * daily_volatility

        risk_budget = equity * DAILY_RISK_BUDGET

        if leverage > MAX_LEVERAGE:
            raise SafetyError("Leverage limit exceeded.")

        if daily_risk > risk_budget:
            raise SafetyError("Daily risk budget exceeded.")

        return {
            "risk_preview_passed": True,
            "symbol": "MNQ",
            "action": action,
            "quantity": quantity,
            "strategy_equity": equity,
            "notional": round(notional, 2),
            "leverage": round(leverage, 4),
            "estimated_daily_risk": round(daily_risk, 2),
            "daily_risk_budget": round(risk_budget, 2),
            "drawdown_pct": round(drawdown * 100, 4),
            "order_submission_enabled": False
        }


def audit_live_account(store, enroll=False):

    from broker.ibkr_state import StateBroker
    from broker.order_manager import OrderManager

    broker = StateBroker()

    try:

        broker.connect()

        account = broker.get_accounts()[0]

        ref = account_reference(account)

        # DU is an additional check, not proof of paper mode.
        if not account.upper().startswith("DU"):
            raise SafetyError(
                "Unexpected simulated account prefix."
            )

        snapshot = broker.get_snapshot()

        validate_snapshot(snapshot)

        oms = OrderManager()

        local_orders = oms.list_orders()

        if any(
            not row["terminal"]
            for row in local_orders
        ):
            raise SafetyError(
                "Unresolved local orders exist."
            )

        if enroll:

            print(
                "\nVerify the simulated trading banner "
                "in TWS before continuing."
            )

            confirmation = input(
                "Type PAPER to confirm: "
            ).strip()

            if confirmation != "PAPER":
                raise SafetyError(
                    "Paper account confirmation missing."
                )

            entered = getpass(
                "Enter the full account ID shown in TWS: "
            ).strip()

            if entered != account:
                raise SafetyError(
                    "Account confirmation mismatch."
                )

            store.enroll(ref)

        store.verify_account(ref)

        # Check again because enrollment may take time.
        validate_snapshot(broker.get_snapshot())

        print("Account whitelist: PASS")
        print("Position reconciliation: PASS")
        print("Open order reconciliation: PASS")
        print("Local order check: PASS")
        print("Order submission: DISABLED")

    finally:

        broker.disconnect()


def self_test():

    with tempfile.TemporaryDirectory() as directory:

        path = Path(directory) / "safety_test.db"

        store = SafetyStore(path)

        assert store.status()["halted"] == 1

        print("Default kill switch: PASS")

        ref = account_reference("TEST_ACCOUNT")

        store.enroll(ref)

        assert store.verify_account(ref)

        print("Account enrollment: PASS")

        def expect_block(label, callback):

            try:
                callback()

            except SafetyError:
                print(label + ": PASS")

            else:
                raise AssertionError(
                    label + " failed."
                )

        expect_block(
            "Account mismatch rejection",
            lambda: store.verify_account("WRONG_ACCOUNT")
        )

        store.arm_preview()

        engine = RiskEngine(store)

        snapshot = {
            "timestamp_utc": utc_now(),
            "requested_mode": "PAPER",
            "connected": True,
            "positions_verified": True,
            "positions": [],
            "open_orders_verified": True,
            "open_orders": [],
            "order_submission_enabled": False
        }

        arguments = {
            "account_ref": ref,
            "snapshot": snapshot,
            "action": "BUY",
            "quantity": 1,
            "price": 25000.0,
            "daily_volatility": 0.015,
            "equity": 35000.0,
            "peak_equity": 35000.0
        }

        def preview(**changes):

            return engine.preview(**{
                **arguments,
                **changes
            })

        result = preview()

        assert result["risk_preview_passed"]

        print("Normal risk preview: PASS")

        expect_block(
            "Position size limit",
            lambda: preview(quantity=2)
        )

        expect_block(
            "Leverage limit",
            lambda: preview(price=60000.0)
        )

        expect_block(
            "Daily risk limit",
            lambda: preview(daily_volatility=0.05)
        )

        expect_block(
            "Unresolved order protection",
            lambda: preview(pending_local_orders=True)
        )

        expect_block(
            "Existing position protection",
            lambda: preview(snapshot={
                **snapshot,
                "positions": [{"quantity": "1"}]
            })
        )

        expect_block(
            "Existing open order protection",
            lambda: preview(snapshot={
                **snapshot,
                "open_orders": [{"order_id": 100}]
            })
        )

        expect_block(
            "Unverified order protection",
            lambda: preview(snapshot={
                **snapshot,
                "open_orders_verified": False
            })
        )

        stale = (
            datetime.now(timezone.utc)
            - timedelta(seconds=60)
        ).isoformat()

        expect_block(
            "Stale snapshot protection",
            lambda: preview(snapshot={
                **snapshot,
                "timestamp_utc": stale
            })
        )

        expect_block(
            "Maximum drawdown protection",
            lambda: preview(equity=29000.0)
        )

        assert store.status()["halted"] == 1

        print("Automatic drawdown halt: PASS")

        restarted = SafetyStore(path)

        assert restarted.status()["halted"] == 1

        print("Persistent kill switch: PASS")

        expect_block(
            "Halted order preview rejection",
            lambda: preview()
        )

        store.arm_preview()

        expect_block(
            "Minimum equity protection",
            lambda: preview(equity=4000.0)
        )

        assert store.status()["halted"] == 1

        print("Automatic equity halt: PASS")

        print("\nSynthetic risk calculation:")

        print(json.dumps(result, indent=4))

        print("\nALL SAFETY AND RISK TESTS PASSED")
        print("Production safety database untouched.")
        print("No broker orders submitted.")


def main():

    command = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "status"
    )

    if command == "test":

        self_test()
        return

    store = SafetyStore()

    if command == "enroll":

        audit_live_account(store, enroll=True)

        print("Paper account enrolled.")
        print("Kill switch remains active.")

    elif command == "audit":

        audit_live_account(store)

    elif command == "halt":

        store.halt()

        print("KILL SWITCH: ACTIVE")

    elif command == "arm-preview":

        audit_live_account(store)
        store.arm_preview()

        print("Risk preview enabled.")
        print("Broker orders remain disabled.")

    elif command != "status":

        raise ValueError("Unknown command.")

    state = store.status()

    print(json.dumps({
        "account_enrolled": bool(state["account_ref"]),
        "kill_switch_active": bool(state["halted"]),
        "reason": state["reason"],
        "updated_at_utc": state["updated_at_utc"],
        "broker_submission_enabled": False
    }, indent=4))


if __name__ == "__main__":
    main()
