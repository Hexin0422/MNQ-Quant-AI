
import json
import sqlite3
import hashlib

from pathlib import Path
from decimal import Decimal
from contextlib import closing
from datetime import datetime, timezone
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/broker"

CENTRAL = ZoneInfo("America/Chicago")
INITIAL_CAPITAL = Decimal("35000")


def read_rows(filename, query, params=()):

    path = DATA / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Missing database: {filename}"
        )

    uri = path.resolve().as_uri() + "?mode=ro"

    with closing(
        sqlite3.connect(uri, uri=True)
    ) as conn:

        conn.row_factory = sqlite3.Row

        conn.execute("PRAGMA query_only = ON")

        return [
            dict(row)
            for row in conn.execute(query, params)
        ]


def checksum(payload):

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False
    )

    return hashlib.sha256(
        encoded.encode("utf-8")
    ).hexdigest()


def central_time(value):

    timestamp = datetime.fromisoformat(value)

    if timestamp.tzinfo is None:
        raise ValueError("Timezone missing.")

    return timestamp.astimezone(
        CENTRAL
    ).strftime("%Y-%m-%d %H:%M:%S %Z")


def get_sandbox_accounting():

    rows = read_rows(
        "sandbox_accounting.db",
        """
        SELECT trade_id, record_type, payload_json
        FROM records
        """
    )

    trades = {}
    fees = {}

    for row in rows:

        payload = json.loads(
            row["payload_json"]
        )

        if row["record_type"] == "TRADE":

            trades[row["trade_id"]] = payload

        elif row["record_type"] == "FEES":

            fees[row["trade_id"]] = payload

    if len(trades) != 1:
        raise RuntimeError(
            "Expected one sandbox round trip."
        )

    trade_id, trade = next(
        iter(trades.items())
    )

    if trade["mode"] != "PAPER_SANDBOX":
        raise RuntimeError("Unexpected accounting mode.")

    if trade["official_strategy_performance"] is not False:
        raise RuntimeError("Unexpected performance classification.")

    entry = Decimal(trade["entry"]["price"])
    exit_ = Decimal(trade["exit"]["price"])

    gross = (exit_ - entry) * 2

    if gross != Decimal(trade["gross_pnl_usd"]):
        raise RuntimeError("Gross PnL mismatch.")

    verified = trade_id in fees

    if verified:

        fee_rows = fees[trade_id]["fees"]

        expected = {
            trade["entry"]["execution_id"],
            trade["exit"]["execution_id"]
        }

        if set(fee_rows) != expected:
            raise RuntimeError("Fee evidence mismatch.")

        if any(
            row["currency"] != "USD"
            for row in fee_rows.values()
        ):
            raise RuntimeError("Unexpected fee currency.")

        commission = sum(
            Decimal(row["amount"])
            for row in fee_rows.values()
        )

        if not commission.is_finite():
            raise RuntimeError("Invalid commission.")

    else:

        commission = Decimal("1.22")

    net = gross - commission

    return {
        "mode": "PAPER_SANDBOX",
        "closed_trades": 1,
        "entry_price": float(entry),
        "exit_price": float(exit_),
        "holding_seconds": trade["holding_seconds"],
        "initial_capital": float(INITIAL_CAPITAL),
        "gross_pnl": float(gross),
        "commission": float(commission),
        "commission_verified": verified,
        "net_pnl": float(net) if verified else None,
        "estimated_net_pnl": (
            None if verified else float(net)
        ),
        "equity": (
            float(INITIAL_CAPITAL + net)
            if verified else None
        ),
        "return_pct": (
            float(net / INITIAL_CAPITAL * 100)
            if verified else None
        ),
        "official_strategy_performance": False
    }


def get_signals():

    rows = read_rows(
        "signal_bridge.db",
        """
        SELECT prediction_id,
               payload_json,
               payload_hash
        FROM signals
        ORDER BY prediction_id
        """
    )

    now = datetime.now(timezone.utc)

    signals = []

    for row in rows:

        signal = json.loads(
            row["payload_json"]
        )

        if checksum(signal) != row["payload_hash"]:
            raise RuntimeError("Signal checksum mismatch.")

        if signal["prediction_id"] != row["prediction_id"]:
            raise RuntimeError("Signal identity mismatch.")

        entry = datetime.fromisoformat(
            signal["entry_time_utc"]
        )

        exit_ = datetime.fromisoformat(
            signal["exit_time_utc"]
        )

        status = (
            "FUTURE" if now < entry
            else "INTERVAL_STARTED" if now < exit_
            else "EXPIRED"
        )

        signals.append({
            "Prediction ID": signal["prediction_id"],
            "Strategy": signal["strategy"],
            "Feature Date": signal["feature_date"],
            "Direction": signal["direction"],
            "Forecast (%)": float(
                signal["reported_prediction_pct"]
            ),
            "Entry (Chicago)": central_time(
                signal["entry_time_utc"]
            ),
            "Exit (Chicago)": central_time(
                signal["exit_time_utc"]
            ),
            "Schedule Status": status,
            "Execution Authorized": False
        })

    return signals


def get_safety_status():

    rows = read_rows(
        "paper_safety.db",
        """
        SELECT account_ref, halted,
               reason, updated_at_utc
        FROM safety_state
        WHERE id = 1
        """
    )

    if len(rows) != 1:
        raise RuntimeError("Safety state unavailable.")

    row = rows[0]

    return {
        "account_enrolled": bool(row["account_ref"]),
        "kill_switch_active": bool(row["halted"]),
        "reason": row["reason"],
        "updated_at_utc": row["updated_at_utc"]
    }


def get_ledger_status():

    result = {}

    for table in (
        "order_intents",
        "order_events",
        "executions",
        "account_snapshots"
    ):

        rows = read_rows(
            "paper_ledger.db",
            f"SELECT COUNT(*) AS n FROM {table}"
        )

        result[table] = rows[0]["n"]

    return result


def get_broker_summary():

    # Shared read-only interface for Dashboard
    # and future AI Agent tools.

    signals = get_signals()

    return {
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source": "LOCAL_BROKER_DATABASES",
        "live_broker_connection": False,
        "sandbox_accounting": get_sandbox_accounting(),
        "safety": get_safety_status(),
        "production_ledger": get_ledger_status(),
        "registered_signals": len(signals),
        "future_signals": sum(
            row["Schedule Status"] == "FUTURE"
            for row in signals
        ),
        "signals": signals,
        "order_submission_enabled": False,
        "official_strategy_performance": False
    }


def dashboard():

    import streamlit as st
    import pandas as pd

    st.set_page_config(
        page_title="MNQ-Quant-AI | Paper Trading",
        page_icon="📊",
        layout="wide"
    )

    st.title("MNQ-Quant-AI")
    st.subheader("Paper Trading Terminal")

    st.caption(
        "Read-only local dashboard | "
        "Sandbox execution and registered model signals"
    )

    st.button("Refresh")

    try:

        data = get_broker_summary()

    except Exception as exc:

        st.error(str(exc))
        st.stop()

    safety = data["safety"]
    accounting = data["sandbox_accounting"]

    if safety["kill_switch_active"]:

        st.warning(
            "Local Kill Switch: ACTIVE"
        )

    else:

        st.warning(
            "Local risk preview enabled. "
            "Dashboard cannot submit orders."
        )

    st.info(
        "Real-time automated execution is disabled. "
        "Sandbox profits are excluded from "
        "official strategy performance."
    )

    c1, c2, c3, c4 = st.columns(4)

    equity = accounting["equity"]
    net = accounting["net_pnl"]

    c1.metric(
        "Sandbox Equity",
        f"${equity:,.2f}"
        if equity is not None else "Unverified"
    )

    c2.metric(
        "Verified Net PnL",
        f"${net:,.2f}"
        if net is not None else "Unverified"
    )

    c3.metric(
        "Closed Sandbox Trades",
        accounting["closed_trades"]
    )

    c4.metric(
        "Future Model Signals",
        data["future_signals"]
    )

    overview, signals, execution, audit = st.tabs([
        "Portfolio",
        "Model Signals",
        "Execution History",
        "System Audit"
    ])

    with overview:

        st.subheader("Sandbox Portfolio")

        a, b, c = st.columns(3)

        a.metric(
            "Gross PnL",
            f"${accounting['gross_pnl']:,.2f}"
        )

        b.metric(
            "Commission",
            f"${accounting['commission']:,.2f}"
        )

        r = accounting["return_pct"]

        c.metric(
            "Sandbox Return",
            f"{r:.6f}%"
            if r is not None else "Unverified"
        )

        if equity is not None:

            curve = pd.DataFrame({
                "Equity": [
                    accounting["initial_capital"],
                    equity
                ]
            }, index=[
                "Initial Capital",
                "Sandbox Trade 1"
            ])

            st.line_chart(curve)

        st.caption(
            "Closed-trade equity only. "
            "Not an intraday mark-to-market curve."
        )

    with signals:

        st.subheader("Registered Model Signals")

        if data["signals"]:

            st.dataframe(
                pd.DataFrame(data["signals"]),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No archived signals.")

    with execution:

        st.subheader("Verified Sandbox Round Trip")

        trades = pd.DataFrame([
            {
                "Action": "BUY",
                "Contract": "MNQ",
                "Quantity": 1,
                "Price": accounting["entry_price"]
            },
            {
                "Action": "SELL",
                "Contract": "MNQ",
                "Quantity": 1,
                "Price": accounting["exit_price"]
            }
        ])

        st.dataframe(
            trades,
            use_container_width=True,
            hide_index=True
        )

        st.metric(
            "Holding Duration",
            f"{accounting['holding_seconds']:.0f} seconds"
        )

        st.write(
            "Commission verified:",
            accounting["commission_verified"]
        )

    with audit:

        st.subheader("Local Safety State")

        st.json(data["safety"])

        st.subheader("Production Ledger")

        st.json(data["production_ledger"])

        st.caption(
            "Local database counts, not a live "
            "IBKR account reconciliation."
        )

    st.divider()

    st.caption(
        "Generated at: " + data["generated_at_utc"]
    )


if __name__ == "__main__":

    dashboard()
