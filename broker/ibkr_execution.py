
import json
import math

from threading import Event
from decimal import Decimal

from ibapi.contract import Contract
from ibapi.execution import ExecutionFilter

from broker.ibkr_state import StateClient, StateBroker

from broker.risk_engine import (
    SafetyStore,
    account_reference,
    SafetyError
)

from broker.broker_ledger import utc_now


EXECUTION_REQ_ID = 3001
MARKET_DATA_REQ_ID = 4001

INFO_CODES = {
    2104, 2106, 2107, 2108, 2158
}

MARKET_DATA_TYPES = {
    1: "LIVE",
    2: "FROZEN",
    3: "DELAYED",
    4: "DELAYED_FROZEN"
}

PRICE_TYPES = {
    1: "bid",
    2: "ask",
    4: "last",
    66: "delayed_bid",
    67: "delayed_ask",
    68: "delayed_last"
}


class ExecutionClient(StateClient):

    def __init__(self):

        super().__init__()

        self.next_order_id = None

        self.executions_ready = Event()
        self.completed_ready = Event()
        self.quote_ready = Event()

        self.execution_rows = []
        self.completed_rows = []
        self.order_status_rows = {}
        self.api_errors = []

        self.quote_prices = {}
        self.market_data_type = None

    def nextValidId(self, orderId):

        self.next_order_id = orderId
        super().nextValidId(orderId)

    def error(
        self, reqId, errorTime,
        errorCode, errorString,
        advancedOrderRejectJson=""
    ):

        if errorCode in INFO_CODES:
            return

        with self.state_lock:

            self.api_errors.append({
                "request_id": reqId,
                "code": errorCode
            })

        print(
            f"IBKR message: "
            f"request={reqId}, code={errorCode}"
        )

    def orderStatus(
        self, orderId, status, filled,
        remaining, avgFillPrice, permId,
        parentId, lastFillPrice, clientId,
        whyHeld, mktCapPrice
    ):

        with self.state_lock:

            self.order_status_rows[
                (clientId, orderId)
            ] = {
                "order_id": orderId,
                "client_id": clientId,
                "permanent_id": permId,
                "status": status,
                "filled": str(filled),
                "remaining": str(remaining),
                "average_fill_price": str(avgFillPrice),
                "last_fill_price": str(lastFillPrice),
                "received_at_utc": utc_now()
            }

    def execDetails(
        self, reqId, contract, execution
    ):

        if reqId != EXECUTION_REQ_ID:
            return

        row = {
            "source": "IBKR_API",
            "execution_id": execution.execId,
            "order_id": execution.orderId,
            "permanent_id": execution.permId,
            "client_id": execution.clientId,
            "order_ref": execution.orderRef,

            "account_ref": account_reference(
                execution.acctNumber
            ),

            "con_id": contract.conId,
            "symbol": contract.symbol,
            "local_symbol": contract.localSymbol,
            "side": execution.side,
            "quantity": str(execution.shares),
            "price": str(execution.price),
            "cumulative_quantity": str(execution.cumQty),
            "execution_time": execution.time,
            "received_at_utc": utc_now()
        }

        with self.state_lock:
            self.execution_rows.append(row)

    def execDetailsEnd(self, reqId):

        if reqId == EXECUTION_REQ_ID:
            self.executions_ready.set()

    def completedOrder(self, *args):

        # Support callback signature variations.

        if len(args) == 3:

            contract, order, state = args

            order_id = getattr(
                order, "orderId", None
            )

        elif len(args) == 4:

            order_id, contract, order, state = args

        else:

            raise RuntimeError(
                "Unexpected completedOrder signature."
            )

        row = {
            "order_id": order_id,
            "permanent_id": order.permId,
            "client_id": order.clientId,
            "order_ref": order.orderRef,

            "account_ref": account_reference(
                order.account
            ),

            "con_id": contract.conId,
            "symbol": contract.symbol,
            "action": order.action,
            "quantity": str(order.totalQuantity),
            "status": state.status,
            "completed_status": getattr(
                state, "completedStatus", ""
            ),
            "received_at_utc": utc_now()
        }

        with self.state_lock:
            self.completed_rows.append(row)

    def completedOrdersEnd(self):

        self.completed_ready.set()

    def marketDataType(self, reqId, marketDataType):

        if reqId != MARKET_DATA_REQ_ID:
            return

        with self.state_lock:

            self.market_data_type = marketDataType

            if self.quote_prices:
                self.quote_ready.set()

    def tickPrice(
        self, reqId, tickType, price, attrib
    ):

        if reqId != MARKET_DATA_REQ_ID:
            return

        if tickType not in PRICE_TYPES:
            return

        if not math.isfinite(price) or price <= 0:
            return

        with self.state_lock:

            self.quote_prices[
                PRICE_TYPES[tickType]
            ] = {
                "price": price,
                "received_at_utc": utc_now()
            }

            if self.market_data_type is not None:
                self.quote_ready.set()

    def placeOrder(self, *args, **kwargs):

        raise PermissionError(
            "Broker order submission is disabled."
        )

    def cancelOrder(self, *args, **kwargs):

        raise PermissionError(
            "Broker order cancellation is disabled."
        )


class ExecutionBroker(StateBroker):

    def __init__(self):

        super().__init__()

        self._client = ExecutionClient()

    def verify_account(self):

        accounts = self.get_accounts()

        if len(accounts) != 1:
            raise SafetyError(
                "Unexpected number of accounts."
            )

        account = accounts[0]

        if not account.upper().startswith("DU"):
            raise SafetyError(
                "Unexpected account prefix."
            )

        store = SafetyStore()

        store.verify_account(
            account_reference(account)
        )

        if not store.status()["halted"]:
            raise SafetyError(
                "Enable the kill switch before probing."
            )

        return account

    def check_request(self, event, start, label):

        finished = event.wait(20)

        with self._client.state_lock:

            errors = list(
                self._client.api_errors[start:]
            )

        if (
            not finished
            or errors
            or not self.is_connected()
        ):

            raise RuntimeError(
                f"{label} unverified. "
                f"End callback: {finished}. "
                f"API errors: {errors}"
            )

    def get_execution_history(self):

        account = self.verify_account()

        client = self._client

        with client.state_lock:

            client.execution_rows.clear()
            start = len(client.api_errors)

        client.executions_ready.clear()

        execution_filter = ExecutionFilter()

        execution_filter.acctCode = account

        client.reqExecutions(
            EXECUTION_REQ_ID,
            execution_filter
        )

        self.check_request(
            client.executions_ready,
            start,
            "Execution history"
        )

        with client.state_lock:

            rows = list(client.execution_rows)

        expected = account_reference(account)

        if any(
            row["account_ref"] != expected
            for row in rows
        ):
            raise SafetyError(
                "Unexpected execution account."
            )

        return rows

    def get_completed_orders(self):

        account = self.verify_account()

        client = self._client

        with client.state_lock:

            client.completed_rows.clear()
            start = len(client.api_errors)

        client.completed_ready.clear()

        client.reqCompletedOrders(False)

        self.check_request(
            client.completed_ready,
            start,
            "Completed orders"
        )

        with client.state_lock:

            rows = list(client.completed_rows)

        expected = account_reference(account)

        if any(
            row["account_ref"] != expected
            for row in rows
        ):
            raise SafetyError(
                "Unexpected completed order account."
            )

        return rows

    def get_mnq_quote(self, month="202703"):

        self.verify_account()

        details = self.resolve_mnq(month)

        contract = Contract()

        contract.conId = details["ConId"]
        contract.symbol = "MNQ"
        contract.secType = "FUT"
        contract.exchange = "CME"
        contract.currency = "USD"

        client = self._client

        with client.state_lock:

            client.quote_prices.clear()
            client.market_data_type = None
            start = len(client.api_errors)

        client.quote_ready.clear()

        # Request delayed data if live data
        # permission is unavailable.

        client.reqMarketDataType(3)

        client.reqMktData(
            MARKET_DATA_REQ_ID,
            contract,
            "",
            False,
            False,
            []
        )

        try:

            client.quote_ready.wait(20)

            with client.state_lock:

                prices = dict(client.quote_prices)

                data_type = client.market_data_type

                errors = list(
                    client.api_errors[start:]
                )

            return {
                "contract": details["LocalSymbol"],
                "con_id": details["ConId"],

                "market_data_type":
                    MARKET_DATA_TYPES.get(
                        data_type, "UNKNOWN"
                    ),

                "quotes_received": bool(prices),
                "prices": prices,
                "api_errors": errors,

                "connected": self.is_connected(),

                "verified_for_execution": False
            }

        finally:

            if self.is_connected():

                client.cancelMktData(
                    MARKET_DATA_REQ_ID
                )


def main():

    broker = ExecutionBroker()

    print("=" * 55)
    print("MNQ-QUANT-AI IBKR EXECUTION PROBE")
    print("=" * 55)

    try:

        broker.connect()
        broker.verify_account()

        print("Account whitelist: PASS")

        print(
            "Next valid order ID:",
            broker._client.next_order_id
        )

        print("\n===== EXECUTION HISTORY =====")

        executions = broker.get_execution_history()

        print(
            "Execution records:",
            len(executions)
        )

        print("Execution history query: PASS")

        print("\n===== COMPLETED ORDERS =====")

        completed = broker.get_completed_orders()

        print(
            "Completed orders:",
            len(completed)
        )

        print("Completed order query: PASS")

        print("\n===== MNQ MARKET DATA =====")

        quote = broker.get_mnq_quote()

        print(json.dumps(
            quote,
            indent=4
        ))

        if quote["quotes_received"]:

            print("Market data received.")

        else:

            print("Market data unavailable.")

        try:

            broker.submit_order(None)

        except PermissionError:

            print("Adapter order lock: PASS")

        else:

            raise AssertionError(
                "Adapter order lock failed."
            )

        try:

            broker._client.placeOrder(
                0, None, None
            )

        except PermissionError:

            print("API order lock: PASS")

        else:

            raise AssertionError(
                "API order lock failed."
            )

        print("\nEXECUTION PROBE COMPLETED")
        print("No orders submitted.")

    finally:

        broker.disconnect()

        print("Broker disconnected.")


if __name__ == "__main__":
    main()
