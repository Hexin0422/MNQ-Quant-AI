
from abc import ABC, abstractmethod
from enum import Enum


class BrokerMode(str, Enum):

    SHADOW = "SHADOW"
    PAPER = "PAPER"
    LIVE = "LIVE"


class BrokerInterface(ABC):

    @property
    @abstractmethod
    def mode(self):
        pass

    @abstractmethod
    def connect(self):
        pass

    @abstractmethod
    def disconnect(self):
        pass

    @abstractmethod
    def is_connected(self):
        pass

    @abstractmethod
    def get_accounts(self):
        pass

    def get_account_summary(self):
        raise NotImplementedError

    def get_positions(self):
        raise NotImplementedError

    def get_open_orders(self):
        raise NotImplementedError

    def get_executions(self):
        raise NotImplementedError

    def get_market_data(self, contract):
        raise NotImplementedError

    def submit_order(self, order):
        raise PermissionError(
            "Order submission is disabled."
        )

    def cancel_order(self, order_id):
        raise PermissionError(
            "Order cancellation is disabled."
        )
