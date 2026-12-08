"""Strategies: turn market data into target-weight signals.

A strategy sees the market only through the DataHandler (so only bars up to today) and only
says what it wants to hold. It never sizes orders, never sees cash, and never touches the
event queue: it returns signals and the main loop queues them. That keeps it testable on its
own and swappable without changing any other component.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from backtester.data import DataHandler
from backtester.events import MarketEvent, SignalEvent


class Strategy(ABC):
    """Interface for all strategies."""

    @abstractmethod
    def on_market(self, event: MarketEvent, data: DataHandler) -> list[SignalEvent]:
        """React to a new trading day; return zero or more signals."""


class BuyAndHold(Strategy):
    """Put 100% of equity into one symbol on the first day it has a bar, then never trade.

    It exists to test the engine: its result can be checked against a one-line pandas
    calculation in Phase 3. The signal is based on the day's close, so it fills at the
    NEXT trading day's open.
    """

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        self._invested = False

    def on_market(self, event: MarketEvent, data: DataHandler) -> list[SignalEvent]:
        if self._invested or not data.has_bar_today(self.symbol):
            return []
        self._invested = True
        return [SignalEvent(event.date, self.symbol, target_weight=1.0)]
