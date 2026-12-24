
import sys
import json
import tempfile

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from broker.broker_ledger import (
    DB_PATH,
    connect,
    initialize,
    create_intent,
    canonical_json,
    utc_now
)


TRANSITIONS = {
    "CREATED": {
        "VALIDATED",
        "REJECTED",
        "CANCELLED"
    },
    "VALIDATED": {
        "SUBMITTING",
        "REJECTED",
        "CANCELLED"
    },
    "SUBMITTING": {
        "SUBMITTED",
        "PARTIALLY_FILLED",
        "FILLED",
        "REJECTED",
        "SUBMISSION_UNKNOWN"
    },
    "SUBMITTED": {
        "PARTIALLY_FILLED",
        "FILLED",
        "CANCELLED",
        "REJECTED",
        "SUBMISSION_UNKNOWN"
    },
    "PARTIALLY_FILLED": {
        "FILLED",
        "CANCELLED",
        "SUBMISSION_UNKNOWN"
    },
    "FILLED": set(),
    "CANCELLED": set(),
    "REJECTED": set(),
    "SUBMISSION_UNKNOWN": set()
}


TERMINAL_STATES = {
    "FILLED",
    "CANCELLED",
    "REJECTED"
}


class OrderManager:

    def __init__(self, db_path=DB_PATH):

        self.db_path = Path(db_path)
        initialize(self.db_path)

    @staticmethod
    def _state(conn, intent_id):

        row = conn.execute("""
            SELECT event_type
            FROM order_events
            WHERE intent_id = ?
            ORDER BY event_id DESC
            LIMIT 1
        """, (intent_id,)).fetchone()

        if row is None:
            raise KeyError("Order intent not found.")

        state = row["event_type"]

        if state == "INTENT_CREATED":
            state = "CREATED"

        if state not in TRANSITIONS:
            raise RuntimeError(
                f"Unknown order state: {state}"
            )

        return state

    @staticmethod
    def _append(
        conn,
        intent_id,
        previous,
        target,
        evidence
    ):

        payload = {
            "previous_state": previous,
            "new_state": target,
            "evidence": evidence
        }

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
            target,
            utc_now(),
            canonical_json(payload)
        ))

    def get_state(self, intent_id):

        with connect(self.db_path) as conn:

            return self._state(
                conn, intent_id
            )

    def transition(
        self,
        intent_id,
        target,
        evidence=None
    ):

        if target == "SUBMITTING":
            raise PermissionError(
                "Use claim_submission instead."
            )

        with connect(self.db_path) as conn:

            conn.execute("BEGIN IMMEDIATE")

            current = self._state(
                conn, intent_id
            )

            if target not in TRANSITIONS[current]:

                raise RuntimeError(
                    f"Illegal transition: "
                    f"{current} -> {target}"
                )

            self._append(
                conn,
                intent_id,
                current,
                target,
                evidence or {}
            )

            return target

    def claim_submission(self, intent_id):

        # Atomic reservation. Only one caller wins.
        # This function does not send a broker order.

        with connect(self.db_path) as conn:

            conn.execute("BEGIN IMMEDIATE")

            current = self._state(
                conn, intent_id
            )

            if current != "VALIDATED":
                return False

            self._append(
                conn,
                intent_id,
                current,
                "SUBMITTING",
                {
                    "submission_claimed": True,
                    "broker_order_sent": False
                }
            )

            return True

    def history(self, intent_id):

        with connect(self.db_path) as conn:

            rows = conn.execute("""
                SELECT
                    event_id,
                    event_type,
                    recorded_at_utc,
                    payload_json
                FROM order_events
                WHERE intent_id = ?
                ORDER BY event_id
            """, (intent_id,)).fetchall()

            return [
                {
                    "event_id": row["event_id"],
                    "event_type": row["event_type"],
                    "timestamp": row["recorded_at_utc"],
                    "payload": json.loads(
                        row["payload_json"]
                    )
                }
                for row in rows
            ]

    def list_orders(self):

        with connect(self.db_path) as conn:

            conn.execute("BEGIN")

            rows = conn.execute("""
                SELECT
                    intent_id,
                    strategy,
                    symbol,
                    con_id,
                    action,
                    quantity,
                    created_at_utc
                FROM order_intents
                ORDER BY intent_id
            """).fetchall()

            result = []

            for row in rows:

                item = dict(row)

                state = self._state(
                    conn,
                    item["intent_id"]
                )

                item["state"] = state

                item["terminal"] = (
                    state in TERMINAL_STATES
                )

                item["reconciliation_required"] = (
                    state not in TERMINAL_STATES
                    and state not in {
                        "CREATED",
                        "VALIDATED"
                    }
                )

                result.append(item)

            return result

    def recovery_report(self):

        orders = self.list_orders()

        unresolved = [
            row for row in orders
            if row["reconciliation_required"]
        ]

        return {
            "total_orders": len(orders),
            "terminal_orders": sum(
                row["terminal"]
                for row in orders
            ),
            "unresolved_orders": unresolved,
            "reconciliation_required": bool(
                unresolved
            ),
            "automatic_resubmission": False,
            "broker_submission_enabled": False
        }


def self_test():

    with tempfile.TemporaryDirectory() as directory:

        path = Path(directory) / "oms_test.db"

        oms = OrderManager(path)

        def new_intent(key):

            result = create_intent(
                intent_key=key,
                account_ref="TEST_ACCOUNT",
                strategy="Expanding_Single",
                con_id=840227399,
                action="BUY",
                quantity=1,
                db_path=path
            )

            return result["intent_id"]

        # Test 1: Normal order lifecycle

        first = new_intent("TEST_001")

        assert oms.get_state(first) == "CREATED"

        oms.transition(first, "VALIDATED")

        assert oms.claim_submission(first)

        oms.transition(
            first,
            "SUBMITTED",
            {"synthetic_broker_order_id": 100}
        )

        oms.transition(
            first,
            "FILLED",
            {"synthetic_fill": True}
        )

        assert oms.get_state(first) == "FILLED"

        print("Normal order lifecycle: PASS")

        # Test 2: Illegal state transition

        try:

            oms.transition(first, "VALIDATED")

        except RuntimeError:

            print("Illegal transition rejection: PASS")

        else:

            raise AssertionError(
                "Illegal transition accepted."
            )

        # Test 3: Concurrent submission protection

        second = new_intent("TEST_002")

        oms.transition(second, "VALIDATED")

        with ThreadPoolExecutor(max_workers=8) as pool:

            results = list(pool.map(
                lambda _: oms.claim_submission(second),
                range(8)
            ))

        assert results.count(True) == 1
        assert results.count(False) == 7

        print("Concurrent submission claim: PASS")
        print("Duplicate submission claims blocked: 7")

        # Test 4: Simulated process restart

        restarted = OrderManager(path)

        assert (
            restarted.get_state(second)
            == "SUBMITTING"
        )

        assert (
            restarted.claim_submission(second)
            is False
        )

        print("Restart duplicate protection: PASS")

        recovery = restarted.recovery_report()

        assert recovery["reconciliation_required"]

        print("Crash recovery detection: PASS")

        # Test 5: Uncertain submission

        restarted.transition(
            second,
            "SUBMISSION_UNKNOWN",
            {"reason": "Simulated network failure"}
        )

        assert (
            restarted.claim_submission(second)
            is False
        )

        print("Uncertain submission protection: PASS")

        # Test 6: Rejected order

        third = new_intent("TEST_003")

        restarted.transition(
            third,
            "REJECTED",
            {"reason": "Synthetic risk rejection"}
        )

        assert (
            restarted.claim_submission(third)
            is False
        )

        print("Rejected order protection: PASS")

        # Test 7: Cancelled order

        fourth = new_intent("TEST_004")

        restarted.transition(
            fourth,
            "CANCELLED"
        )

        assert (
            restarted.claim_submission(fourth)
            is False
        )

        print("Cancelled order protection: PASS")

        # Test 8: Audit history

        history = restarted.history(first)

        assert [
            row["event_type"]
            for row in history
        ] == [
            "INTENT_CREATED",
            "VALIDATED",
            "SUBMITTING",
            "SUBMITTED",
            "FILLED"
        ]

        print("Order audit history: PASS")

        print(json.dumps(
            restarted.recovery_report(),
            indent=4
        ))

        print("\nALL OMS TESTS PASSED")
        print("Production database untouched.")
        print("No broker orders submitted.")


def main():

    command = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "report"
    )

    if command == "test":

        self_test()

    elif command in ("report", "orders"):

        if not DB_PATH.exists():

            raise FileNotFoundError(
                "Initialize broker ledger first."
            )

        oms = OrderManager()

        result = (
            oms.recovery_report()
            if command == "report"
            else oms.list_orders()
        )

        print(json.dumps(result, indent=4))

    else:

        raise ValueError("Unknown command.")


if __name__ == "__main__":
    main()
