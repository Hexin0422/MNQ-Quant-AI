
import argparse
import json

from decimal import Decimal, InvalidOperation
from threading import Event
from types import SimpleNamespace

from ibapi.client import EClient

from broker.paper_preflight import (
    PreflightClient,
    PreflightBroker,
    build_limit_order
)

from broker.risk_engine import (
    validate_snapshot,
    INITIAL_CAPITAL
)

from broker.order_manager import OrderManager
from broker.broker_ledger import DB_PATH, utc_now


def parse_number(value):

    try:
        number = Decimal(str(value))

    except (InvalidOperation, ValueError):
        return None

    # Reject missing values and IBKR unset sentinels.
    if not number.is_finite():
        return None

    if abs(number) >= Decimal("1e100"):
        return None

    return float(number)


def parse_state(state):

    fields = (
        "initMarginBefore",
        "initMarginChange",
        "initMarginAfter",
        "maintMarginBefore",
        "maintMarginChange",
        "maintMarginAfter",
        "equityWithLoanAfter",
        "initMarginAfterOutsideRTH",
        "maintMarginAfterOutsideRTH"
    )

    result = {
        field: parse_number(
            getattr(state, field, None)
        )
        for field in fields
    }

    commission = getattr(
        state, "commissionAndFees", None
    )

    if parse_number(commission) is None:

        commission = getattr(
            state, "commission", None
        )

    result["estimated_commission"] = parse_number(
        commission
    )

    result["commission_currency"] = (
        getattr(
            state, "commissionAndFeesCurrency", ""
        )
        or getattr(
            state, "commissionCurrency", ""
        )
    )

    result["status"] = getattr(
        state, "status", ""
    )

    result["warning"] = getattr(
        state, "warningText", ""
    )

    return result


def make_whatif_order(
    account,
    con_id,
    action,
    price
):

    contract, order = build_limit_order(
        account,
        con_id,
        action,
        price
    )

    order.whatIf = True

    # IBKR requires transmit=True for What-If.
    # whatIf=True prevents actual order execution.
    order.transmit = True

    return contract, order


def verify_whatif(contract, order, account):

    if order.whatIf is not True:
        raise PermissionError(
            "Non-What-If order blocked."
        )

    if order.transmit is not True:
        raise PermissionError(
            "Invalid What-If configuration."
        )

    if order.account != account:
        raise PermissionError(
            "Account mismatch."
        )

    if not account.startswith("DU"):
        raise PermissionError(
            "Unexpected account prefix."
        )

    if (
        contract.symbol != "MNQ"
        or contract.secType != "FUT"
        or contract.exchange != "CME"
        or contract.currency != "USD"
        or contract.conId <= 0
    ):
        raise PermissionError(
            "Unexpected contract."
        )

    if order.totalQuantity != Decimal("1"):
        raise PermissionError(
            "Quantity limit exceeded."
        )

    if order.orderType != "LMT":
        raise PermissionError(
            "Only limit previews supported."
        )

    if order.action not in ("BUY", "SELL"):
        raise PermissionError(
            "Invalid direction."
        )

    price = Decimal(str(order.lmtPrice))

    if (
        not price.is_finite()
        or price <= 0
        or price % Decimal("0.25") != 0
    ):
        raise PermissionError(
            "Invalid preview price."
        )


class MarginClient(PreflightClient):

    def __init__(self):

        super().__init__()

        self.margin_ready = Event()

        self.margin_order_id = None
        self.margin_expected = None
        self.margin_result = None
        self.margin_error = None

    def openOrder(
        self, orderId, contract, order, orderState
    ):

        if orderId != self.margin_order_id:

            super().openOrder(
                orderId,
                contract,
                order,
                orderState
            )

            return

        try:

            expected = self.margin_expected

            if (
                order.whatIf is not True
                or contract.conId != expected["con_id"]
                or order.account != expected["account"]
                or order.action != expected["action"]
                or order.totalQuantity != Decimal("1")
            ):

                raise RuntimeError(
                    "What-If response mismatch."
                )

            self.margin_result = parse_state(
                orderState
            )

        except Exception as exc:

            self.margin_error = str(exc)

        finally:

            self.margin_ready.set()


class MarginBroker(PreflightBroker):

    def __init__(self):

        super().__init__()

        self.client_id = 54
        self._client = MarginClient()

    def preview_margin(self, action, price):

        account = self.verify_account()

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

        validate_snapshot(
            self.get_snapshot()
        )

        details = self.resolve_mnq("202703")

        contract, order = make_whatif_order(
            account=account,
            con_id=details["ConId"],
            action=action,
            price=price
        )

        verify_whatif(contract, order, account)

        client = self._client

        if not self.is_connected():
            raise ConnectionError(
                "Broker disconnected."
            )

        if client.next_order_id is None:
            raise RuntimeError(
                "Order ID unavailable."
            )

        if client.margin_order_id is not None:
            raise RuntimeError(
                "One preview per connection."
            )

        client.margin_order_id = (
            client.next_order_id
        )

        client.margin_expected = {
            "account": account,
            "con_id": contract.conId,
            "action": action
        }

        client.margin_ready.clear()

        with client.state_lock:
            start = len(client.api_errors)

        # Recheck account and safety immediately
        # before transmitting a What-If request.

        if self.verify_account() != account:
            raise PermissionError(
                "Account changed."
            )

        verify_whatif(contract, order, account)

        # Only this dedicated path permits a
        # verified What-If request.
        # Normal placeOrder remains blocked.

        EClient.placeOrder(
            client,
            client.margin_order_id,
            contract,
            order
        )

        finished = client.margin_ready.wait(20)

        with client.state_lock:

            errors = list(
                client.api_errors[start:]
            )

        if errors:

            raise RuntimeError(
                f"What-If API errors: {errors}"
            )

        if not finished:
            raise TimeoutError(
                "Margin preview unavailable."
            )

        if client.margin_error:
            raise RuntimeError(
                client.margin_error
            )

        if not self.is_connected():
            raise ConnectionError(
                "Broker disconnected."
            )

        margin = client.margin_result

        required = (
            "initMarginAfter",
            "maintMarginAfter"
        )

        if any(
            margin.get(key) is None
            or margin[key] <= 0
            for key in required
        ):
            raise RuntimeError(
                "Incomplete margin estimates."
            )

        # Check that the hypothetical preview
        # did not create positions or open orders.

        validate_snapshot(
            self.get_snapshot()
        )

        self.verify_account()

        return {
            "timestamp_utc": utc_now(),
            "source": "IBKR_WHAT_IF",
            "contract": details["LocalSymbol"],
            "con_id": details["ConId"],
            "action": action,
            "quantity": 1,
            "hypothetical_limit_price": str(price),
            "strategy_initial_capital":
                INITIAL_CAPITAL,
            "margin": margin,
            "margin_currency_verified": False,
            "execution_authorized": False,
            "order_submission_enabled": False
        }


def self_test():

    state = SimpleNamespace(
        initMarginBefore="0",
        initMarginChange="4000",
        initMarginAfter="4000",
        maintMarginBefore="0",
        maintMarginChange="3500",
        maintMarginAfter="3500",
        commissionAndFees=1.25,
        commissionAndFeesCurrency="USD",
        warningText=""
    )

    result = parse_state(state)

    assert result["initMarginAfter"] == 4000
    assert result["maintMarginAfter"] == 3500
    assert result["estimated_commission"] == 1.25

    print("Margin field parsing: PASS")
    print("Commission field compatibility: PASS")

    assert parse_number("NaN") is None
    assert parse_number("1.7976931348623157e308") is None
    assert parse_number("") is None

    print("Invalid margin value rejection: PASS")

    contract, order = make_whatif_order(
        "DU_TEST",
        840227399,
        "BUY",
        "25000.25"
    )

    verify_whatif(
        contract, order, "DU_TEST"
    )

    print("What-If order construction: PASS")

    order.whatIf = False

    try:

        verify_whatif(
            contract, order, "DU_TEST"
        )

    except PermissionError:

        print("Actual order rejection: PASS")

    else:

        raise AssertionError(
            "Actual order was accepted."
        )

    print("\nALL MARGIN PREVIEW TESTS PASSED")
    print("No broker requests sent.")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "command",
        choices=["test", "probe"]
    )

    parser.add_argument(
        "--action",
        choices=["BUY", "SELL"]
    )

    parser.add_argument("--price")

    args = parser.parse_args()

    if args.command == "test":

        self_test()
        return

    if not args.action or not args.price:

        parser.error(
            "Preview requires --action and --price."
        )

    confirmation = input(
        "Verify TWS paper account. "
        "Type WHATIF to continue: "
    ).strip()

    if confirmation != "WHATIF":

        raise PermissionError(
            "Preview not confirmed."
        )

    broker = MarginBroker()

    try:

        broker.connect()

        result = broker.preview_margin(
            args.action,
            args.price
        )

        print(json.dumps(
            result,
            indent=4
        ))

        print("\nMARGIN PREVIEW COMPLETED")
        print("No executable order submitted.")

    finally:

        broker.disconnect()


if __name__ == "__main__":
    main()
