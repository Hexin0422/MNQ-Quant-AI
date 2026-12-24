
import sys

from threading import Event, Thread
from decimal import Decimal

from ibapi.client import EClient
from ibapi.wrapper import EWrapper
from ibapi.contract import Contract

from broker.broker_interface import (
    BrokerInterface,
    BrokerMode
)


class IBKRClient(EWrapper, EClient):

    def __init__(self):
        EWrapper.__init__(self)
        EClient.__init__(self, self)

        self.ready = Event()
        self.accounts_ready = Event()
        self.summary_ready = Event()
        self.contract_ready = Event()

        self.accounts = ()
        self.summary = []
        self.contracts = []

    def nextValidId(self, orderId):
        self.ready.set()

    def managedAccounts(self, accountsList):
        self.accounts = tuple(
            a.strip()
            for a in accountsList.split(",")
            if a.strip()
        )
        self.accounts_ready.set()

    def accountSummary(
        self, reqId, account, tag,
        value, currency
    ):
        if reqId == 1001:
            self.summary.append({
                "account": account,
                "metric": tag,
                "value": value,
                "currency": currency
            })

    def accountSummaryEnd(self, reqId):
        if reqId == 1001:
            self.summary_ready.set()

    def contractDetails(self, reqId, details):
        if reqId == 2001:
            self.contracts.append(details)

    def contractDetailsEnd(self, reqId):
        if reqId == 2001:
            self.contract_ready.set()

    def error(self, *args, **kwargs):
        print("IBKR message:", args, kwargs)


class IBKRPaperBroker(BrokerInterface):

    def __init__(self):
        self.host = "127.0.0.1"
        self.port = 7497
        self.client_id = 31

        self._client = IBKRClient()
        self._thread = None

    @property
    def mode(self):
        return BrokerMode.PAPER

    def connect(self):

        self._client.connect(
            self.host,
            self.port,
            self.client_id
        )

        if not self._client.isConnected():
            raise ConnectionError(
                "Unable to connect to TWS."
            )

        self._thread = Thread(
            target=self._client.run,
            daemon=True
        )

        self._thread.start()

        if not self._client.ready.wait(20):
            raise TimeoutError(
                "API handshake timed out."
            )

        if not self._client.accounts_ready.wait(20):
            raise TimeoutError(
                "Account retrieval timed out."
            )

        if len(self._client.accounts) != 1:
            raise RuntimeError(
                "Expected exactly one account."
            )

        print("IBKR connection: PASS")

    def disconnect(self):

        self._client.disconnect()

        if self._thread is not None:
            self._thread.join(timeout=3)

    def is_connected(self):
        return self._client.isConnected()

    def get_accounts(self):

        if not self.is_connected():
            raise ConnectionError("Disconnected.")

        return self._client.accounts

    def get_account_summary(self):

        account = self.get_accounts()[0]

        self._client.summary.clear()
        self._client.summary_ready.clear()

        tags = ",".join([
            "NetLiquidation",
            "TotalCashValue",
            "AvailableFunds",
            "BuyingPower",
            "InitMarginReq",
            "MaintMarginReq",
            "ExcessLiquidity"
        ])

        self._client.reqAccountSummary(
            1001, "All", tags
        )

        try:

            if not self._client.summary_ready.wait(20):
                raise TimeoutError(
                    "Account summary timed out."
                )

            rows = [
                {
                    "metric": r["metric"],
                    "value": r["value"],
                    "currency": r["currency"]
                }
                for r in self._client.summary
                if r["account"] == account
            ]

            if not any(
                r["metric"] == "NetLiquidation"
                for r in rows
            ):
                raise RuntimeError(
                    "Account equity unavailable."
                )

            return rows

        finally:
            self._client.cancelAccountSummary(1001)

    def resolve_mnq(self, month):

        if not self.is_connected():
            raise ConnectionError("Disconnected.")

        contract = Contract()

        contract.symbol = "MNQ"
        contract.secType = "FUT"
        contract.exchange = "CME"
        contract.currency = "USD"
        contract.multiplier = "2"
        contract.lastTradeDateOrContractMonth = month

        self._client.contracts.clear()
        self._client.contract_ready.clear()

        self._client.reqContractDetails(
            2001, contract
        )

        if not self._client.contract_ready.wait(20):
            raise TimeoutError(
                "Contract query timed out."
            )

        rows = self._client.contracts

        if len(rows) != 1:
            raise RuntimeError(
                f"Expected 1 contract, received {len(rows)}."
            )

        details = rows[0]
        c = details.contract

        if (
            c.symbol != "MNQ"
            or c.secType != "FUT"
            or c.currency != "USD"
            or Decimal(c.multiplier) != Decimal("2")
            or Decimal(str(details.minTick)) != Decimal("0.25")
            or not c.lastTradeDateOrContractMonth.startswith(month)
            or c.conId <= 0
        ):
            raise RuntimeError(
                "Contract specification mismatch."
            )

        return {
            "ConId": c.conId,
            "Symbol": c.symbol,
            "LocalSymbol": c.localSymbol,
            "Exchange": c.exchange,
            "Expiration": c.lastTradeDateOrContractMonth,
            "Currency": c.currency,
            "Multiplier": c.multiplier,
            "MinimumTick": details.minTick,
            "Timezone": details.timeZoneId
        }

    def submit_order(self, order):
        raise PermissionError(
            "Order submission is disabled."
        )

    def cancel_order(self, order_id):
        raise PermissionError(
            "Order cancellation is disabled."
        )


def main():

    broker = IBKRPaperBroker()

    print("=" * 55)
    print("MNQ-QUANT-AI IBKR CONNECTION TEST")
    print("=" * 55)

    print("Requested mode: PAPER")
    print("Order submission: DISABLED")

    try:

        broker.connect()

        print("Connected:", broker.is_connected())

        for account in broker.get_accounts():

            print(
                "Account:",
                account[:2] + "****" + account[-3:]
            )

        print("API handshake: PASS")
        print("Account retrieval: PASS")

        if "--probe" in sys.argv:

            print("\n===== ACCOUNT SUMMARY =====")

            for row in broker.get_account_summary():
                print(
                    row["metric"],
                    "|",
                    row["value"],
                    row["currency"]
                )

            print("Account summary: PASS")

            print("\n===== MNQ MARCH 2027 =====")

            contract = broker.resolve_mnq("202703")

            for key, value in contract.items():
                print(f"{key}: {value}")

            print("Contract resolution: PASS")

        try:
            broker.submit_order(None)

        except PermissionError:
            print("Order safety lock: PASS")

        else:
            raise AssertionError(
                "Order safety lock failed."
            )

        print("\nREAD-ONLY BROKER TEST PASSED")
        print("No orders submitted.")

    finally:

        broker.disconnect()
        print("Broker disconnected.")


if __name__ == "__main__":
    main()
