
import json
import sqlite3

from pathlib import Path
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal

from broker.dashboard import get_broker_summary

import agent
import agent_tools

from agent_broker import BROKER_FUNCTIONS


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/broker"

checks = []


def check(name, condition):

    passed = bool(condition)

    checks.append({
        "check": name,
        "passed": passed
    })

    print(f"{name}: {'PASS' if passed else 'FAIL'}")


def audit_database(filename):

    path = DATA / filename

    if not path.is_file():
        check(filename + " exists", False)
        return

    uri = path.resolve().as_uri() + "?mode=ro"

    with closing(sqlite3.connect(uri, uri=True)) as conn:

        conn.execute("PRAGMA query_only = ON")

        integrity = conn.execute(
            "PRAGMA integrity_check"
        ).fetchall()

        violations = conn.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()

        check(
            filename + " integrity",
            integrity == [("ok",)]
        )

        check(
            filename + " foreign keys",
            len(violations) == 0
        )


def main():

    print("=" * 60)
    print("MNQ-QUANT-AI SYSTEM ACCEPTANCE")
    print("=" * 60)

    print("\n===== DATABASE AUDIT =====")

    for filename in (
        "paper_ledger.db",
        "paper_safety.db",
        "sandbox.db",
        "sandbox_accounting.db",
        "signal_bridge.db"
    ):
        audit_database(filename)

    print("\n===== PORTFOLIO ACCOUNTING =====")

    summary = get_broker_summary()

    portfolio = summary["sandbox_accounting"]
    safety = summary["safety"]
    ledger = summary["production_ledger"]
    signals = summary["signals"]

    check(
        "Sandbox round trip",
        portfolio["closed_trades"] == 1
    )

    check(
        "Actual commission verified",
        portfolio["commission_verified"] is True
    )

    gross = Decimal(str(portfolio["gross_pnl"]))
    fees = Decimal(str(portfolio["commission"]))
    net = Decimal(str(portfolio["net_pnl"]))
    capital = Decimal(str(portfolio["initial_capital"]))
    equity = Decimal(str(portfolio["equity"]))

    check(
        "Net PnL reconciliation",
        gross - fees == net
    )

    check(
        "Equity reconciliation",
        capital + net == equity
    )

    check(
        "Sandbox performance isolation",
        portfolio["official_strategy_performance"] is False
    )

    print("\n===== SAFETY AUDIT =====")

    check(
        "Account whitelist",
        safety["account_enrolled"] is True
    )

    check(
        "Local kill switch active",
        safety["kill_switch_active"] is True
    )

    check(
        "Order submission disabled",
        summary["order_submission_enabled"] is False
    )

    check(
        "Production execution ledger isolated",
        ledger["executions"] == 0
        and ledger["order_intents"] == 0
    )

    print("\n===== SIGNAL AUDIT =====")

    ids = [
        row["Prediction ID"]
        for row in signals
    ]

    check(
        "Persistent signal archive",
        len(signals) >= 2
    )

    check(
        "Unique prediction identities",
        len(ids) == len(set(ids))
    )

    check(
        "Signal authorization locked",
        all(
            row["Execution Authorized"] is False
            for row in signals
        )
    )

    print("\n===== AI AGENT AUDIT =====")

    registered = [
        tool["name"]
        for tool in agent.TOOLS
    ]

    check(
        "20 registered tools",
        len(registered) == 20
    )

    check(
        "Unique Agent tool names",
        len(registered) == len(set(registered))
    )

    check(
        "Agent dispatcher consistency",
        set(registered) == set(agent_tools.TOOLS)
    )

    for name in BROKER_FUNCTIONS:

        result = agent_tools.execute_tool(name, {})

        check(
            name + " read-only access",
            "error" not in result
            and result.get("access") == "READ_ONLY"
            and result.get("order_submission_enabled") is False
        )

        json.dumps(result, allow_nan=False)

    check(
        "Unauthorized execution rejected",
        "error" in agent_tools.execute_tool(
            "place_order", {}
        )
    )

    check(
        "Unexpected arguments rejected",
        "error" in agent_tools.execute_tool(
            "broker_overview",
            {"action": "BUY"}
        )
    )

    passed = sum(row["passed"] for row in checks)
    failed = len(checks) - passed

    result = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "project": "MNQ-Quant-AI",
        "release_candidate": "v1.0.0-rc1",
        "mode": "RESEARCH_AND_PAPER_SANDBOX",
        "tests": len(checks),
        "passed": passed,
        "failed": failed,
        "status": "PASS" if failed == 0 else "FAIL",
        "registered_agent_tools": len(registered),
        "sandbox_net_pnl_usd": str(net),
        "sandbox_equity_usd": str(equity),
        "official_strategy_performance": False,
        "automated_order_submission": False,
        "limitations": [
            "Forward settlement not yet validated",
            "Real-time broker data not verified",
            "No automated broker execution",
            "No live account reconciliation in this test",
            "Single manually transmitted sandbox round trip"
        ],
        "checks": checks
    }

    output = ROOT / "reports/system_acceptance"
    output.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    filename = output / f"acceptance_{timestamp}.json"

    filename.write_text(
        json.dumps(result, indent=4, allow_nan=False),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("SYSTEM ACCEPTANCE SUMMARY")
    print("=" * 60)
    print("Total checks:", len(checks))
    print("Passed:", passed)
    print("Failed:", failed)
    print("Status:", result["status"])
    print("Report:", filename)
    print("No broker orders submitted.")

    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
