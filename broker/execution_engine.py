
import json
import tempfile

from pathlib import Path
from decimal import Decimal

from broker.broker_ledger import (
    DB_PATH,
    connect,
    create_intent,
    canonical_json,
    digest,
    utc_now
)

from broker.order_manager import OrderManager

from broker.risk_engine import (
    SAFETY_DB,
    SafetyStore,
    SafetyError,
    RiskEngine,
    account_reference
)


class AcknowledgementLost(ConnectionError):
    pass


class MockBroker:

    def __init__(self):
        self.fills = {}
        self.submission_count = 0

    def submit(self, intent, price, lose_ack=False):

        ref = intent["order_ref"]

        if ref in self.fills:
            raise RuntimeError("Duplicate broker submission.")

        if self.fills:
            raise RuntimeError("Mock position limit reached.")

        self.submission_count += 1

        fill = {
            "source": "MOCK",
            "order_ref": ref,
            "account_ref": intent["account_ref"],
            "con_id": intent["con_id"],
            "action": intent["action"],
            "quantity": intent["quantity"],
            "price": str(price),
            "broker_order_id": self.submission_count,
            "permanent_id": 1000 + self.submission_count,
            "execution_id": "MOCK-" + ref,
            "execution_time": utc_now()
        }

        self.fills[ref] = fill

        # Broker accepted and filled the order,
        # but the client never received the reply.

        if lose_ack:
            raise AcknowledgementLost(
                "Simulated connection loss after fill."
            )

        return dict(fill)

    def lookup(self, order_ref):

        fill = self.fills.get(order_ref)

        return dict(fill) if fill else None


class ExecutionEngine:

    def __init__(self, oms, safety, broker):

        # This implementation is strictly mock-only.

        if type(broker) is not MockBroker:
            raise PermissionError(
                "Only MockBroker is supported."
            )

        if oms.db_path.resolve() == DB_PATH.resolve():
            raise PermissionError(
                "Production ledger cannot be used."
            )

        if safety.db_path.resolve() == SAFETY_DB.resolve():
            raise PermissionError(
                "Production safety database cannot be used."
            )

        self.oms = oms
        self.safety = safety
        self.risk = RiskEngine(safety)
        self.broker = broker

    def get_intent(self, intent_id):

        with connect(self.oms.db_path) as conn:

            row = conn.execute("""
                SELECT *
                FROM order_intents
                WHERE intent_id = ?
            """, (intent_id,)).fetchone()

            if row is None:
                raise KeyError("Order intent not found.")

            intent = dict(row)

        payload = json.loads(intent["payload_json"])

        if digest(payload) != intent["payload_hash"]:
            raise RuntimeError("Intent hash mismatch.")

        for key, value in payload.items():

            if intent.get(key) != value:
                raise RuntimeError("Intent data mismatch.")

        intent["order_ref"] = digest({
            "account": intent["account_ref"],
            "intent_key": intent["intent_key"]
        })

        return intent

    def execute(
        self,
        intent_id,
        snapshot,
        price,
        daily_volatility,
        equity,
        peak_equity,
        lose_ack=False
    ):

        intent = self.get_intent(intent_id)

        if self.oms.get_state(intent_id) != "CREATED":
            raise RuntimeError(
                "Order is not eligible for submission."
            )

        pending = any(
            row["intent_id"] != intent_id
            and not row["terminal"]
            for row in self.oms.list_orders()
        )

        self.risk.preview(
            account_ref=intent["account_ref"],
            snapshot=snapshot,
            action=intent["action"],
            quantity=intent["quantity"],
            price=price,
            daily_volatility=daily_volatility,
            equity=equity,
            peak_equity=peak_equity,
            pending_local_orders=pending
        )

        if Decimal(str(price)) % Decimal("0.25") != 0:
            raise SafetyError("Invalid MNQ tick price.")

        self.oms.transition(
            intent_id,
            "VALIDATED",
            {"mock_risk_check": True}
        )

        if not self.oms.claim_submission(intent_id):
            raise RuntimeError("Submission already claimed.")

        try:

            fill = self.broker.submit(
                intent,
                price,
                lose_ack=lose_ack
            )

        except Exception as exc:

            self.oms.transition(
                intent_id,
                "SUBMISSION_UNKNOWN",
                {"reason": str(exc)}
            )

            return "SUBMISSION_UNKNOWN"

        self._record_fill(intent, fill)

        return "FILLED"

    def _record_fill(self, intent, fill):

        if fill.get("source") != "MOCK":
            raise RuntimeError("Invalid execution source.")

        for key in (
            "order_ref",
            "account_ref",
            "con_id",
            "action",
            "quantity"
        ):

            if intent[key] != fill.get(key):
                raise RuntimeError(
                    f"Execution mismatch: {key}"
                )

        if type(fill["quantity"]) is not int:
            raise RuntimeError("Invalid execution quantity.")

        price = Decimal(fill["price"])

        if (
            not price.is_finite()
            or price <= 0
            or price % Decimal("0.25") != 0
        ):
            raise RuntimeError("Invalid execution price.")

        intent_id = intent["intent_id"]

        with connect(self.oms.db_path) as conn:

            conn.execute("BEGIN IMMEDIATE")

            existing = conn.execute("""
                SELECT intent_id, payload_json
                FROM executions
                WHERE execution_id = ?
            """, (fill["execution_id"],)).fetchone()

            if existing:

                if (
                    existing["intent_id"] != intent_id
                    or existing["payload_json"]
                    != canonical_json(fill)
                ):
                    raise RuntimeError(
                        "Conflicting execution ID."
                    )

                return False

            current = self.oms._state(
                conn, intent_id
            )

            if current not in {
                "SUBMITTING",
                "SUBMITTED",
                "SUBMISSION_UNKNOWN"
            }:
                raise RuntimeError(
                    f"Cannot record fill in {current}."
                )

            conn.execute("""
                INSERT INTO executions (
                    execution_id,
                    intent_id,
                    broker_order_id,
                    permanent_id,
                    quantity,
                    price,
                    execution_time,
                    recorded_at_utc,
                    payload_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                fill["execution_id"],
                intent_id,
                fill["broker_order_id"],
                fill["permanent_id"],
                str(fill["quantity"]),
                fill["price"],
                fill["execution_time"],
                utc_now(),
                canonical_json(fill)
            ))

            # Execution and order status are committed
            # in the same database transaction.

            self.oms._append(
                conn,
                intent_id,
                current,
                "FILLED",
                {
                    "source": "MOCK",
                    "execution_id": fill["execution_id"],
                    "broker_order_id": fill["broker_order_id"],
                    "reconciled": (
                        current == "SUBMISSION_UNKNOWN"
                    )
                }
            )

            return True

    def reconcile(self, intent_id):

        intent = self.get_intent(intent_id)

        self.safety.verify_account(
            intent["account_ref"]
        )

        fill = self.broker.lookup(
            intent["order_ref"]
        )

        if fill is None:

            if self.oms.get_state(intent_id) == "SUBMITTING":

                self.oms.transition(
                    intent_id,
                    "SUBMISSION_UNKNOWN",
                    {"reason": "No execution evidence"}
                )

            # Never assume that missing evidence
            # means the order was not submitted.

            return False

        return self._record_fill(intent, fill)


def self_test():

    with tempfile.TemporaryDirectory() as directory:

        root = Path(directory)

        def new_case(name):

            path = root / name / "ledger.db"

            oms = OrderManager(path)

            safety = SafetyStore(
                root / name / "safety.db"
            )

            ref = account_reference("TEST_ACCOUNT")

            safety.enroll(ref)
            safety.arm_preview()

            broker = MockBroker()

            engine = ExecutionEngine(
                oms, safety, broker
            )

            intent = create_intent(
                intent_key=name,
                account_ref=ref,
                strategy="Expanding_Single",
                con_id=840227399,
                action="BUY",
                quantity=1,
                db_path=path
            )

            return (
                oms,
                safety,
                broker,
                engine,
                intent["intent_id"]
            )

        def inputs():

            return {
                "snapshot": {
                    "timestamp_utc": utc_now(),
                    "requested_mode": "PAPER",
                    "connected": True,
                    "positions_verified": True,
                    "positions": [],
                    "open_orders_verified": True,
                    "open_orders": [],
                    "order_submission_enabled": False
                },
                "price": 25000.0,
                "daily_volatility": 0.015,
                "equity": 35000.0,
                "peak_equity": 35000.0
            }

        def execution_count(oms):

            with connect(oms.db_path) as conn:

                return conn.execute(
                    "SELECT COUNT(*) FROM executions"
                ).fetchone()[0]

        # Test 1: Normal execution

        oms, safety, broker, engine, i = new_case("NORMAL")

        assert engine.execute(i, **inputs()) == "FILLED"
        assert oms.get_state(i) == "FILLED"
        assert execution_count(oms) == 1
        assert broker.submission_count == 1

        print("End-to-end mock execution: PASS")

        # Test 2: Duplicate fill

        assert engine.reconcile(i) is False
        assert execution_count(oms) == 1

        print("Duplicate execution protection: PASS")

        # Test 3: Duplicate order submission

        try:
            engine.execute(i, **inputs())

        except RuntimeError:
            pass

        else:
            raise AssertionError("Duplicate order accepted.")

        assert broker.submission_count == 1

        print("Duplicate order submission: PASS")

        # Test 4: Kill switch

        oms, safety, broker, engine, i = new_case("HALT")

        safety.halt("Test emergency stop")

        try:
            engine.execute(i, **inputs())

        except SafetyError:
            pass

        else:
            raise AssertionError("Kill switch failed.")

        assert broker.submission_count == 0

        print("Kill switch integration: PASS")

        # Test 5: Lost acknowledgement

        oms, safety, broker, engine, i = new_case("LOST_ACK")

        assert engine.execute(
            i,
            **inputs(),
            lose_ack=True
        ) == "SUBMISSION_UNKNOWN"

        assert broker.submission_count == 1
        assert execution_count(oms) == 0

        print("Lost acknowledgement handling: PASS")

        # Test 6: Restart local execution engine.
        # The mock broker represents the external service
        # and retains its records.

        restarted_oms = OrderManager(oms.db_path)

        restarted_safety = SafetyStore(
            safety.db_path
        )

        restarted = ExecutionEngine(
            restarted_oms,
            restarted_safety,
            broker
        )

        try:
            restarted.execute(i, **inputs())

        except RuntimeError:
            pass

        else:
            raise AssertionError("Unsafe retry accepted.")

        assert broker.submission_count == 1

        print("Restart resubmission protection: PASS")

        assert restarted.reconcile(i) is True

        assert restarted_oms.get_state(i) == "FILLED"
        assert execution_count(restarted_oms) == 1
        assert broker.submission_count == 1

        print("Execution reconciliation: PASS")

        # Test 7: No broker evidence

        oms, safety, broker, engine, i = new_case("UNKNOWN")

        oms.transition(i, "VALIDATED")
        assert oms.claim_submission(i)

        assert engine.reconcile(i) is False

        assert (
            oms.get_state(i)
            == "SUBMISSION_UNKNOWN"
        )

        assert broker.submission_count == 0
        assert execution_count(oms) == 0

        print("Missing evidence protection: PASS")

        # Test 8: Incorrect execution evidence

        oms, safety, broker, engine, i = new_case("MISMATCH")

        assert engine.execute(
            i,
            **inputs(),
            lose_ack=True
        ) == "SUBMISSION_UNKNOWN"

        ref = engine.get_intent(i)["order_ref"]

        broker.fills[ref]["con_id"] = 999

        try:
            engine.reconcile(i)

        except RuntimeError:
            pass

        else:
            raise AssertionError("Wrong contract accepted.")

        assert execution_count(oms) == 0

        print("Execution mismatch protection: PASS")

        print("\nALL EXECUTION ENGINE TESTS PASSED")
        print("Production databases untouched.")
        print("No IBKR orders submitted.")


if __name__ == "__main__":
    self_test()
