
import json

from datetime import datetime, timezone
from decimal import Decimal
from threading import Event, Lock

from broker.ibkr_adapter import (
    IBKRClient,
    IBKRPaperBroker
)


class StateClient(IBKRClient):

    def __init__(self):
        super().__init__()

        self.positions_ready = Event()
        self.orders_ready = Event()

        self.positions = {}
        self.open_orders = {}

        self.state_lock = Lock()

    def position(
        self, account, contract, position, avgCost
    ):

        with self.state_lock:

            key = (account, contract.conId)

            self.positions[key] = {
                "con_id": contract.conId,
                "symbol": contract.symbol,
                "local_symbol": contract.localSymbol,
                "security_type": contract.secType,
                "currency": contract.currency,
                "quantity": str(position),
                "average_cost": float(avgCost)
            }

    def positionEnd(self):
        self.positions_ready.set()

    def openOrder(
        self, orderId, contract, order, orderState
    ):

        with self.state_lock:

            key = (order.clientId, orderId)

            self.open_orders[key] = {
                "order_id": orderId,
                "permanent_id": order.permId,
                "client_id": order.clientId,
                "con_id": contract.conId,
                "symbol": contract.symbol,
                "local_symbol": contract.localSymbol,
                "action": order.action,
                "quantity": str(order.totalQuantity),
                "order_type": order.orderType,
                "status": orderState.status
            }

    def openOrderEnd(self):
        self.orders_ready.set()


class StateBroker(IBKRPaperBroker):

    def __init__(self):
        super().__init__()

        self._client = StateClient()

    def get_positions(self):

        if not self.is_connected():
            raise ConnectionError("Broker disconnected.")

        client = self._client

        with client.state_lock:
            client.positions.clear()

        client.positions_ready.clear()

        client.reqPositions()

        try:

            if not client.positions_ready.wait(15):
                raise TimeoutError(
                    "Position synchronization timed out."
                )

            with client.state_lock:

                rows = [
                    dict(row)
                    for row in client.positions.values()
                    if Decimal(row["quantity"]) != 0
                ]

            return rows

        finally:
            client.cancelPositions()

    def get_open_orders(self):

        if not self.is_connected():
            raise ConnectionError("Broker disconnected.")

        client = self._client

        with client.state_lock:
            client.open_orders.clear()

        client.orders_ready.clear()

        client.reqAllOpenOrders()

        if not client.orders_ready.wait(15):
            raise TimeoutError(
                "Open order synchronization unavailable."
            )

        with client.state_lock:

            return [
                dict(row)
                for row in client.open_orders.values()
            ]

    def get_snapshot(self):

        positions = self.get_positions()

        try:

            orders = self.get_open_orders()

            orders_verified = True
            orders_error = None

        except TimeoutError as exc:

            orders = None

            orders_verified = False
            orders_error = str(exc)

        return {
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),

            "requested_mode": self.mode.value,

            "connected": self.is_connected(),

            "positions_verified": True,
            "positions": positions,

            "open_orders_verified": orders_verified,
            "open_orders": orders,
            "open_orders_error": orders_error,

            "order_submission_enabled": False
        }


def main():

    broker = StateBroker()

    print("=" * 55)
    print("MNQ-QUANT-AI BROKER STATE SYNC")
    print("=" * 55)

    try:

        broker.connect()

        snapshot = broker.get_snapshot()

        print(json.dumps(
            snapshot,
            indent=4,
            default=str
        ))

        print("\nPosition synchronization: PASS")

        print(
            "Existing positions:",
            len(snapshot["positions"])
        )

        if snapshot["open_orders_verified"]:

            print("Open order synchronization: PASS")

            print(
                "Existing open orders:",
                len(snapshot["open_orders"])
            )

        else:

            print("Open order synchronization: UNVERIFIED")

        flat = (
            len(snapshot["positions"]) == 0
        )

        no_orders = (
            snapshot["open_orders_verified"]
            and len(snapshot["open_orders"]) == 0
        )

        if flat and no_orders:

            print("Initial account state: CLEAN")

        else:

            print("Initial account state: REVIEW REQUIRED")

        print("Order submission: DISABLED")
        print("No orders submitted.")

    finally:

        broker.disconnect()

        print("Broker disconnected.")


if __name__ == "__main__":
    main()
