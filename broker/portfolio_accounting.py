
import sys
import json
import time
import sqlite3

from contextlib import closing
from decimal import Decimal
from datetime import datetime
from zoneinfo import ZoneInfo

from broker.broker_ledger import (
    ROOT,
    connect,
    canonical_json,
    digest,
    utc_now
)

from broker.paper_sandbox import (
    SANDBOX_DB,
    find_fill
)

from broker.risk_engine import account_reference

from broker.ibkr_execution import (
    ExecutionClient,
    ExecutionBroker
)


ACCOUNTING_DB = (
    ROOT / "data/broker/sandbox_accounting.db"
)

INITIAL_CAPITAL = Decimal("35000")
MULTIPLIER = Decimal("2")
ESTIMATED_FEE = Decimal("0.61")


def initialize():

    with connect(ACCOUNTING_DB) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS records (
                trade_id TEXT NOT NULL,
                record_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                recorded_at_utc TEXT NOT NULL,
                PRIMARY KEY(trade_id, record_type)
            )
        """)

        for operation in ("UPDATE", "DELETE"):

            conn.execute(f"""
                CREATE TRIGGER IF NOT EXISTS
                    protect_records_{operation.lower()}
                BEFORE {operation} ON records
                BEGIN
                    SELECT RAISE(
                        ABORT, 'Append-only accounting'
                    );
                END
            """)


def record_once(trade_id, record_type, payload):

    encoded = canonical_json(payload)

    with connect(ACCOUNTING_DB) as conn:

        conn.execute("BEGIN IMMEDIATE")

        existing = conn.execute("""
            SELECT payload_json
            FROM records
            WHERE trade_id = ?
              AND record_type = ?
        """, (trade_id, record_type)).fetchone()

        if existing:

            if existing["payload_json"] != encoded:

                raise RuntimeError(
                    "Conflicting accounting evidence."
                )

            return False

        conn.execute("""
            INSERT INTO records
            VALUES (?, ?, ?, ?)
        """, (
            trade_id,
            record_type,
            encoded,
            utc_now()
        ))

        return True


def read_record(trade_id, record_type):

    with connect(ACCOUNTING_DB) as conn:

        row = conn.execute("""
            SELECT payload_json
            FROM records
            WHERE trade_id = ?
              AND record_type = ?
        """, (trade_id, record_type)).fetchone()

    return json.loads(row[0]) if row else None


def execution_time(value):

    date, clock, zone = value.split()

    return datetime.strptime(
        date + " " + clock,
        "%Y%m%d %H:%M:%S"
    ).replace(tzinfo=ZoneInfo(zone))


def load_sandbox_trade():

    uri = SANDBOX_DB.resolve().as_uri() + "?mode=ro"

    with closing(sqlite3.connect(uri, uri=True)) as conn:

        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        conn.execute("BEGIN")

        tickets = {
            row["leg"]: dict(row)
            for row in conn.execute(
                "SELECT * FROM tickets"
            )
        }

        audits = conn.execute("""
            SELECT payload_json
            FROM audits
            ORDER BY audit_id DESC
        """).fetchall()

    if set(tickets) != {"ENTRY", "EXIT"}:

        raise RuntimeError("Incomplete sandbox tickets.")

    candidates = []

    for row in audits:

        audit = json.loads(row["payload_json"])

        if audit.get("mode") != "PAPER_SANDBOX":
            continue

        if audit.get("official_strategy_performance") is not False:
            continue

        if audit.get("positions") != []:
            continue

        if audit.get("open_orders") != []:
            continue

        fills = audit.get("tickets", {})

        if not all(
            fills.get(leg, {}).get("fill_verified") is True
            for leg in ("ENTRY", "EXIT")
        ):
            continue

        entry = find_fill(
            tickets["ENTRY"],
            [fills["ENTRY"]["execution"]]
        )

        exit_ = find_fill(
            tickets["EXIT"],
            [fills["EXIT"]["execution"]]
        )

        if entry is None or exit_ is None:
            raise RuntimeError("Missing execution evidence.")

        if entry["account_ref"] != exit_["account_ref"]:
            raise RuntimeError("Account mismatch.")

        if entry["con_id"] != exit_["con_id"]:
            raise RuntimeError("Contract mismatch.")

        if entry["execution_id"] == exit_["execution_id"]:
            raise RuntimeError("Duplicate execution IDs.")

        for fill in (entry, exit_):

            if fill["source"] != "IBKR_API":
                raise RuntimeError("Invalid source.")

            if fill["symbol"] != "MNQ":
                raise RuntimeError("Unexpected symbol.")

            if Decimal(fill["cumulative_quantity"]) != 1:
                raise RuntimeError("Unexpected quantity.")

            if Decimal(fill["price"]) % Decimal("0.25"):
                raise RuntimeError("Invalid tick price.")

        entry_price = Decimal(entry["price"])
        exit_price = Decimal(exit_["price"])

        if entry_price > Decimal(tickets["ENTRY"]["price"]):
            raise RuntimeError("Entry limit violation.")

        if exit_price < Decimal(tickets["EXIT"]["price"]):
            raise RuntimeError("Exit limit violation.")

        duration = (
            execution_time(exit_["execution_time"])
            - execution_time(entry["execution_time"])
        ).total_seconds()

        if duration <= 0:
            raise RuntimeError("Invalid execution chronology.")

        gross = (
            exit_price - entry_price
        ) * MULTIPLIER

        if gross != Decimal(audit["gross_pnl_usd_before_fees"]):
            raise RuntimeError("Gross PnL mismatch.")

        trade = {
            "mode": "PAPER_SANDBOX",
            "official_strategy_performance": False,
            "entry": entry,
            "exit": exit_,
            "holding_seconds": duration,
            "gross_pnl_usd": str(gross)
        }

        candidates.append(trade)

    if not candidates:
        raise RuntimeError("No verified closed trade.")

    trade = candidates[0]

    if any(
        candidate != trade
        for candidate in candidates
    ):
        raise RuntimeError("Conflicting audit history.")

    trade_id = digest({
        "entry": trade["entry"]["execution_id"],
        "exit": trade["exit"]["execution_id"]
    })

    return trade_id, trade


class FeeClient(ExecutionClient):

    def __init__(self):

        super().__init__()

        self.fees = {}
        self.fee_conflicts = set()

    def _receive_fee(self, report, amount):

        row = {
            "amount": str(amount),
            "currency": report.currency
        }

        with self.state_lock:

            previous = self.fees.get(report.execId)

            if previous is not None and previous != row:

                self.fee_conflicts.add(report.execId)

            self.fees[report.execId] = row

    def commissionAndFeesReport(self, report):

        self._receive_fee(
            report,
            report.commissionAndFees
        )

    def commissionReport(self, report):

        self._receive_fee(
            report,
            report.commission
        )


def fetch_actual_fees(trade):

    broker = ExecutionBroker()

    # Reuse the sandbox client ID for trade visibility.
    broker.client_id = 55
    broker._client = FeeClient()

    expected = {
        trade["entry"]["execution_id"]: trade["entry"],
        trade["exit"]["execution_id"]: trade["exit"]
    }

    try:

        broker.connect()

        account = broker.verify_account()

        if account_reference(account) != trade["entry"]["account_ref"]:
            raise RuntimeError("Account mismatch.")

        executions = broker.get_execution_history()

        actual = {}

        for row in executions:

            execution_id = row["execution_id"]

            if execution_id not in expected:
                continue

            evidence = {
                key: value
                for key, value in row.items()
                if key != "received_at_utc"
            }

            if evidence != expected[execution_id]:
                raise RuntimeError("Execution evidence mismatch.")

            actual[execution_id] = evidence

        if set(actual) != set(expected):
            raise RuntimeError(
                "Historical executions unavailable."
            )

        deadline = time.monotonic() + 15

        while time.monotonic() < deadline:

            with broker._client.state_lock:

                if set(expected).issubset(broker._client.fees):
                    break

            time.sleep(0.2)

        with broker._client.state_lock:

            fees = {
                key: broker._client.fees[key]
                for key in expected
                if key in broker._client.fees
            }

            conflicts = set(broker._client.fee_conflicts)

        if conflicts.intersection(expected):
            raise RuntimeError("Conflicting fee reports.")

        if set(fees) != set(expected):
            raise RuntimeError(
                "Actual commissions not available."
            )

        for row in fees.values():

            amount = Decimal(row["amount"])

            if (
                row["currency"] != "USD"
                or not amount.is_finite()
                or abs(amount) >= Decimal("1e100")
            ):
                raise RuntimeError("Invalid commission report.")

        return {
            "source": "IBKR_COMMISSION_REPORT",
            "fees": fees
        }

    finally:

        broker.disconnect()


def report(trade_id, trade):

    fee_record = read_record(trade_id, "FEES")

    gross = Decimal(trade["gross_pnl_usd"])

    if fee_record:

        fees = sum(
            Decimal(row["amount"])
            for row in fee_record["fees"].values()
        )

        fee_status = "VERIFIED"

    else:

        fees = ESTIMATED_FEE * 2
        fee_status = "ESTIMATED_ONLY"

    net = gross - fees

    result = {
        "mode": "PAPER_SANDBOX",
        "official_strategy_performance": False,
        "closed_trades": 1,
        "entry_price": trade["entry"]["price"],
        "exit_price": trade["exit"]["price"],
        "holding_seconds": trade["holding_seconds"],
        "initial_capital_usd": str(INITIAL_CAPITAL),
        "gross_realized_pnl_usd": str(gross),
        "commission_usd": str(fees),
        "commission_status": fee_status,
        "net_realized_pnl_usd": (
            str(net) if fee_record else None
        ),
        "estimated_net_pnl_usd": (
            None if fee_record else str(net)
        ),
        "sandbox_equity_usd": (
            str(INITIAL_CAPITAL + net)
            if fee_record else None
        ),
        "estimated_sandbox_equity_usd": (
            None if fee_record
            else str(INITIAL_CAPITAL + net)
        ),
        "return_pct": str(
            (net / INITIAL_CAPITAL * 100)
            .quantize(Decimal("0.000001"))
        ),
        "return_status": fee_status,
        "unrealized_pnl_at_closure_usd": "0",
        "order_submission_enabled": False
    }

    print(json.dumps(result, indent=4))


def main():

    command = sys.argv[1] if len(sys.argv) > 1 else "report"

    if command not in ("import", "fees", "report"):
        raise ValueError("Unknown command.")

    initialize()

    trade_id, trade = load_sandbox_trade()

    created = record_once(
        trade_id, "TRADE", trade
    )

    print(
        "Trade archived."
        if created else
        "Existing trade verified; duplicate prevented."
    )

    if command == "fees":

        try:

            fees = fetch_actual_fees(trade)

            record_once(trade_id, "FEES", fees)

            print("Actual commission verification: PASS")

        except Exception as exc:

            print("Commission verification unavailable:", exc)
            print("No estimated fees recorded as actual fees.")

    report(trade_id, trade)

    print("No orders submitted.")


if __name__ == "__main__":
    main()
