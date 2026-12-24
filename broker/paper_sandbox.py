
import argparse
import json
import uuid

from decimal import Decimal
from datetime import datetime, timezone

from ibapi.client import EClient

from broker.paper_preflight import build_limit_order
from broker.ibkr_execution import ExecutionBroker

from broker.broker_ledger import (
    ROOT,
    connect,
    canonical_json,
    utc_now
)

from broker.risk_engine import account_reference
from broker.order_manager import OrderManager


SANDBOX_DB = ROOT / "data/broker/sandbox.db"
CONTRACT_MONTH = "202703"


def initialize():

    with connect(SANDBOX_DB) as conn:

        conn.executescript("""
        CREATE TABLE IF NOT EXISTS tickets (
            leg TEXT PRIMARY KEY
                CHECK(leg IN ('ENTRY', 'EXIT')),
            order_ref TEXT NOT NULL UNIQUE,
            account_ref TEXT NOT NULL,
            con_id INTEGER NOT NULL,
            client_id INTEGER NOT NULL,
            order_id INTEGER NOT NULL,
            action TEXT NOT NULL,
            price TEXT NOT NULL,
            created_at_utc TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS audits (
            audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
            recorded_at_utc TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );
        """)


def get_tickets():

    with connect(SANDBOX_DB) as conn:

        return {
            row["leg"]: dict(row)
            for row in conn.execute(
                "SELECT * FROM tickets"
            )
        }


def reserve_ticket(ticket):

    with connect(SANDBOX_DB) as conn:

        conn.execute("BEGIN IMMEDIATE")

        conn.execute("""
            INSERT INTO tickets VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
        """, (
            ticket["leg"],
            ticket["order_ref"],
            ticket["account_ref"],
            ticket["con_id"],
            ticket["client_id"],
            ticket["order_id"],
            ticket["action"],
            ticket["price"],
            utc_now()
        ))


def verified_snapshot(broker):

    snapshot = broker.get_snapshot()

    for key in (
        "connected",
        "positions_verified",
        "open_orders_verified"
    ):

        if snapshot.get(key) is not True:
            raise RuntimeError(
                f"Unverified account state: {key}"
            )

    if snapshot["requested_mode"] != "PAPER":
        raise PermissionError("Unexpected mode.")

    if snapshot["order_submission_enabled"] is not False:
        raise PermissionError("Unexpected adapter state.")

    timestamp = datetime.fromisoformat(
        snapshot["timestamp_utc"]
    )

    age = (
        datetime.now(timezone.utc) - timestamp
    ).total_seconds()

    if not 0 <= age <= 30:
        raise RuntimeError("Stale account snapshot.")

    return snapshot


def find_fill(ticket, executions):

    matches = [
        row for row in executions
        if row["order_ref"] == ticket["order_ref"]
    ]

    if not matches:
        return None

    unique = {}

    for row in matches:

        execution_id = row["execution_id"]

        evidence = {
            key: value
            for key, value in row.items()
            if key != "received_at_utc"
        }

        if execution_id in unique:

            if unique[execution_id] != evidence:
                raise RuntimeError(
                    "Conflicting execution evidence."
                )

        unique[execution_id] = evidence

    if len(unique) != 1:
        raise RuntimeError(
            "Multiple executions require manual review."
        )

    row = next(iter(unique.values()))

    expected_side = (
        "BOT"
        if ticket["action"] == "BUY"
        else "SLD"
    )

    if (
        row["account_ref"] != ticket["account_ref"]
        or row["con_id"] != ticket["con_id"]
        or row["client_id"] != ticket["client_id"]
        or row["order_id"] != ticket["order_id"]
        or row["side"] != expected_side
        or Decimal(row["quantity"]) != Decimal("1")
    ):
        raise RuntimeError("Execution mismatch.")

    price = Decimal(row["price"])

    if not price.is_finite() or price <= 0:
        raise RuntimeError("Invalid fill price.")

    return row


def stage_order(broker, leg, price):

    account = broker.verify_account()
    ref = account_reference(account)

    tickets = get_tickets()

    if leg in tickets:
        raise RuntimeError(
            "Ticket already reserved. "
            "Run audit; never resubmit blindly."
        )

    oms = OrderManager()

    if any(
        not row["terminal"]
        for row in oms.list_orders()
    ):
        raise RuntimeError("Unresolved OMS orders.")

    details = broker.resolve_mnq(CONTRACT_MONTH)

    con_id = details["ConId"]

    action = "BUY" if leg == "ENTRY" else "SELL"

    contract, order = build_limit_order(
        account,
        con_id,
        action,
        price
    )

    order.orderRef = (
        "MNQSB-" + uuid.uuid4().hex[:20]
    )

    order.transmit = False
    order.whatIf = False

    print("\n===== SANDBOX ORDER TICKET =====")
    print("Contract:", details["LocalSymbol"])
    print("Leg:", leg)
    print("Action:", action)
    print("Quantity: 1")
    print("Limit price:", price)
    print("Automatic transmission: DISABLED")

    confirmation = input(
        "Verify paper mode in TWS. "
        "Type STAGE to continue: "
    ).strip()

    if confirmation != "STAGE":
        raise PermissionError("Not confirmed.")

    # Recheck account state after user confirmation.

    executions = broker.get_execution_history()
    snapshot = verified_snapshot(broker)

    if snapshot["open_orders"]:
        raise RuntimeError(
            "Existing open orders must be reviewed."
        )

    positions = snapshot["positions"]

    if leg == "ENTRY":

        if positions or tickets:
            raise RuntimeError(
                "Sandbox entry requires a flat account "
                "and unused sandbox ledger."
            )

    else:

        entry = tickets.get("ENTRY")

        if entry is None:
            raise RuntimeError("No sandbox entry.")

        if entry["account_ref"] != ref:
            raise RuntimeError("Account mismatch.")

        if entry["con_id"] != con_id:
            raise RuntimeError("Contract mismatch.")

        if find_fill(entry, executions) is None:
            raise RuntimeError(
                "Entry execution not verified."
            )

        if len(positions) != 1:
            raise RuntimeError(
                "Unexpected account positions."
            )

        position = positions[0]

        if (
            position["con_id"] != con_id
            or Decimal(position["quantity"])
                != Decimal("1")
        ):
            raise RuntimeError(
                "Expected exactly one long MNQ contract."
            )

    client = broker._client

    if client.next_order_id is None:
        raise RuntimeError("Order ID unavailable.")

    if broker.verify_account() != account:
        raise PermissionError("Account changed.")

    if (
        order.transmit is not False
        or order.whatIf is not False
        or order.totalQuantity != Decimal("1")
        or order.account != account
    ):
        raise PermissionError("Unsafe ticket.")

    ticket = {
        "leg": leg,
        "order_ref": order.orderRef,
        "account_ref": ref,
        "con_id": con_id,
        "client_id": broker.client_id,
        "order_id": client.next_order_id,
        "action": action,
        "price": str(price)
    }

    # Persist before contacting TWS.
    # Each leg can only be reserved once.

    reserve_ticket(ticket)

    EClient.placeOrder(
        client,
        ticket["order_id"],
        contract,
        order
    )

    print("\nTicket staging request sent.")
    print("Order reference:", order.orderRef)
    print("Check TWS manually.")
    print("No automatic transmission requested.")
    print("Do not rerun this leg if uncertain.")


def audit(broker):

    account = broker.verify_account()

    ref = account_reference(account)

    tickets = get_tickets()

    executions = broker.get_execution_history()
    completed = broker.get_completed_orders()

    snapshot = verified_snapshot(broker)

    results = {}

    for leg, ticket in tickets.items():

        if ticket["account_ref"] != ref:
            raise RuntimeError("Account mismatch.")

        fill = find_fill(ticket, executions)

        results[leg] = {
            "order_ref": ticket["order_ref"],
            "fill_verified": fill is not None,
            "execution": fill
        }

    entry = results.get("ENTRY", {})
    exit_ = results.get("EXIT", {})

    gross_pnl = None

    if (
        entry.get("fill_verified")
        and exit_.get("fill_verified")
        and not snapshot["positions"]
        and not snapshot["open_orders"]
    ):

        entry_price = Decimal(
            entry["execution"]["price"]
        )

        exit_price = Decimal(
            exit_["execution"]["price"]
        )

        gross_pnl = str(
            (exit_price - entry_price) * 2
        )

    result = {
        "timestamp_utc": utc_now(),
        "mode": "PAPER_SANDBOX",
        "official_strategy_performance": False,
        "tickets": results,
        "positions": snapshot["positions"],
        "open_orders": snapshot["open_orders"],
        "completed_order_count": len(completed),
        "gross_pnl_usd_before_fees": gross_pnl,
        "automatic_resubmission": False
    }

    with connect(SANDBOX_DB) as conn:

        conn.execute("""
            INSERT INTO audits (
                recorded_at_utc,
                payload_json
            )
            VALUES (?, ?)
        """, (
            utc_now(),
            canonical_json(result)
        ))

    print(json.dumps(result, indent=4))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "command",
        choices=["entry", "exit", "audit"]
    )

    parser.add_argument("--price")

    args = parser.parse_args()

    if args.command != "audit" and not args.price:
        parser.error("A limit price is required.")

    initialize()

    broker = ExecutionBroker()
    broker.client_id = 55

    try:

        broker.connect()
        broker.verify_account()

        if args.command == "audit":

            audit(broker)

        else:

            stage_order(
                broker,
                args.command.upper(),
                args.price
            )

    finally:

        broker.disconnect()
        print("Broker disconnected.")


if __name__ == "__main__":
    main()
