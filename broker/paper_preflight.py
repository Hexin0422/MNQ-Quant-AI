
import argparse
import json

from decimal import Decimal
from datetime import datetime, timezone

from ibapi.contract import Contract
from ibapi.order import Order

from broker.ibkr_execution import (
    ExecutionClient,
    ExecutionBroker,
    MARKET_DATA_REQ_ID,
    PRICE_TYPES
)

from broker.broker_ledger import DB_PATH, utc_now

from broker.order_manager import OrderManager

from broker.risk_engine import validate_snapshot


class PreflightClient(ExecutionClient):

    def _check_quote_ready(self):

        if self.market_data_type == 1:

            required = {"bid", "ask"}

        elif self.market_data_type in (3, 4):

            required = {
                "delayed_bid",
                "delayed_ask"
            }

        else:
            return

        if required.issubset(self.quote_prices):
            self.quote_ready.set()

    def marketDataType(self, reqId, marketDataType):

        if reqId != MARKET_DATA_REQ_ID:
            return

        with self.state_lock:

            self.market_data_type = marketDataType

            self._check_quote_ready()

    def tickPrice(self, reqId, tickType, price, attrib):

        if reqId != MARKET_DATA_REQ_ID:
            return

        if tickType not in PRICE_TYPES:
            return

        value = Decimal(str(price))

        if not value.is_finite() or value <= 0:
            return

        with self.state_lock:

            self.quote_prices[
                PRICE_TYPES[tickType]
            ] = {
                "price": float(value),
                "received_at_utc": utc_now()
            }

            self._check_quote_ready()


class PreflightBroker(ExecutionBroker):

    def __init__(self):

        super().__init__()

        self._client = PreflightClient()


def validate_quote(quote):

    if quote.get("connected") is not True:
        raise RuntimeError("Broker disconnected.")

    if quote.get("market_data_type") != "LIVE":
        raise RuntimeError("Live market data unavailable.")

    if quote.get("api_errors"):
        raise RuntimeError("Market data API errors.")

    prices = quote.get("prices", {})

    if "bid" not in prices or "ask" not in prices:
        raise RuntimeError("Incomplete bid/ask quote.")

    bid = Decimal(str(prices["bid"]["price"]))
    ask = Decimal(str(prices["ask"]["price"]))

    if not bid.is_finite() or not ask.is_finite():
        raise RuntimeError("Invalid quote.")

    if bid <= 0 or ask <= 0 or ask < bid:
        raise RuntimeError("Invalid bid/ask prices.")

    for name in ("bid", "ask"):

        timestamp = datetime.fromisoformat(
            prices[name]["received_at_utc"]
        )

        if timestamp.tzinfo is None:
            raise RuntimeError("Invalid quote timestamp.")

        age = (
            datetime.now(timezone.utc) - timestamp
        ).total_seconds()

        if age < 0 or age > 10:
            raise RuntimeError("Stale quote callback.")

    return {
        "bid": float(bid),
        "ask": float(ask),
        "midpoint": float((bid + ask) / 2),
        "spread_points": float(ask - bid),
        "spread_ticks": float(
            (ask - bid) / Decimal("0.25")
        ),
        "spread_dollars": float((ask - bid) * 2)
    }


def build_limit_order(
    account,
    con_id,
    action,
    limit_price
):

    if not account.startswith("DU"):
        raise PermissionError(
            "Unexpected account prefix."
        )

    if type(con_id) is not int or con_id <= 0:
        raise ValueError("Invalid contract ID.")

    if action not in ("BUY", "SELL"):
        raise ValueError("Invalid action.")

    price = Decimal(str(limit_price))

    if not price.is_finite() or price <= 0:
        raise ValueError("Invalid limit price.")

    if price % Decimal("0.25") != 0:
        raise ValueError("Invalid MNQ tick increment.")

    contract = Contract()

    contract.conId = con_id
    contract.symbol = "MNQ"
    contract.secType = "FUT"
    contract.exchange = "CME"
    contract.currency = "USD"

    order = Order()

    order.account = account
    order.action = action
    order.orderType = "LMT"
    order.totalQuantity = Decimal("1")
    order.lmtPrice = float(price)
    order.tif = "DAY"

    # This is only a local order object.
    # Never send it to TWS in this module.

    order.transmit = False
    order.whatIf = False

    return contract, order


def self_test():

    timestamp = utc_now()

    quote = {
        "connected": True,
        "market_data_type": "LIVE",
        "api_errors": [],
        "prices": {
            "bid": {
                "price": 25000.00,
                "received_at_utc": timestamp
            },
            "ask": {
                "price": 25000.25,
                "received_at_utc": timestamp
            }
        }
    }

    result = validate_quote(quote)

    assert result["spread_ticks"] == 1
    assert result["spread_dollars"] == 0.5

    print("Quote validation: PASS")

    try:

        validate_quote({
            **quote,
            "market_data_type": "DELAYED"
        })

    except RuntimeError:

        print("Delayed quote rejection: PASS")

    else:

        raise AssertionError("Delayed quote accepted.")

    try:

        validate_quote({
            **quote,
            "prices": {
                "bid": quote["prices"]["bid"]
            }
        })

    except RuntimeError:

        print("Incomplete quote rejection: PASS")

    else:

        raise AssertionError("Incomplete quote accepted.")

    contract, order = build_limit_order(
        account="DU_TEST",
        con_id=840227399,
        action="BUY",
        limit_price="25000.25"
    )

    assert contract.symbol == "MNQ"
    assert order.totalQuantity == Decimal("1")
    assert order.orderType == "LMT"
    assert order.transmit is False

    print("Order construction: PASS")

    try:

        build_limit_order(
            "DU_TEST",
            840227399,
            "BUY",
            "25000.13"
        )

    except ValueError:

        print("Invalid tick rejection: PASS")

    else:

        raise AssertionError("Invalid price accepted.")

    try:

        build_limit_order(
            "U_TEST",
            840227399,
            "BUY",
            "25000.25"
        )

    except PermissionError:

        print("Account prefix protection: PASS")

    else:

        raise AssertionError("Unexpected account accepted.")

    print("\nALL PREFLIGHT TESTS PASSED")
    print("No broker connections or orders.")


def run_preflight():

    broker = PreflightBroker()

    result = {
        "timestamp_utc": utc_now(),
        "account_whitelist": False,
        "position_check": False,
        "local_order_check": False,
        "account_funds_check": False,
        "execution_history_check": False,
        "completed_order_check": False,
        "live_quote_check": False,
        "quote": None,
        "blockers": [],
        "margin_precheck_verified": False,
        "order_submission_enabled": False,
        "ready_for_submission": False
    }

    try:

        broker.connect()

        broker.verify_account()

        result["account_whitelist"] = True

        snapshot = broker.get_snapshot()

        validate_snapshot(snapshot)

        result["position_check"] = True

        if not DB_PATH.exists():
            raise RuntimeError(
                "Broker ledger is missing."
            )

        oms = OrderManager()

        if any(
            not row["terminal"]
            for row in oms.list_orders()
        ):
            raise RuntimeError(
                "Unresolved local orders exist."
            )

        result["local_order_check"] = True

        summary = broker.get_account_summary()

        funds = {
            row["metric"]: Decimal(row["value"])
            for row in summary
            if row["currency"] == "USD"
        }

        for name in (
            "NetLiquidation",
            "AvailableFunds",
            "ExcessLiquidity"
        ):

            value = funds.get(name)

            if (
                value is None
                or not value.is_finite()
                or value <= 0
            ):

                raise RuntimeError(
                    f"Invalid account metric: {name}"
                )

        result["account_funds_check"] = True

        executions = broker.get_execution_history()

        result["execution_history_check"] = True
        result["execution_records"] = len(executions)

        completed = broker.get_completed_orders()

        result["completed_order_check"] = True
        result["completed_orders"] = len(completed)

        # This is a dedicated clean-account preflight.
        # Existing broker history requires review.

        if executions or completed:

            result["blockers"].append(
                "Existing broker history requires reconciliation."
            )

        quote = broker.get_mnq_quote("202703")

        result["market_data_type"] = (
            quote["market_data_type"]
        )

        result["quote"] = quote

        try:

            result["validated_quote"] = (
                validate_quote(quote)
            )

            result["live_quote_check"] = True

        except RuntimeError as exc:

            result["blockers"].append(str(exc))

    except Exception as exc:

        result["blockers"].append(str(exc))

    finally:

        broker.disconnect()

    checks = (
        "account_whitelist",
        "position_check",
        "local_order_check",
        "account_funds_check",
        "execution_history_check",
        "completed_order_check",
        "live_quote_check"
    )

    result["readonly_preflight_passed"] = (
        all(result[key] for key in checks)
        and not result["blockers"]
    )

    print("\n===== PAPER TRADING PREFLIGHT =====")

    print(json.dumps(result, indent=4))

    if result["readonly_preflight_passed"]:

        print("\nREAD-ONLY PREFLIGHT: PASS")

    else:

        print("\nREAD-ONLY PREFLIGHT: BLOCKED")

    print("Margin verification: NOT IMPLEMENTED")
    print("Order submission: DISABLED")
    print("No orders submitted.")

    return result["readonly_preflight_passed"]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "command",
        choices=["test", "probe"]
    )

    args = parser.parse_args()

    if args.command == "test":

        self_test()

    else:

        if not run_preflight():
            raise SystemExit(1)


if __name__ == "__main__":
    main()
