"""Strategies: turn market data into target-weight signals.

A strategy sees the market only through the DataHandler (so only bars up to today) and only
says what it wants to hold. It never sizes orders, never sees cash, and never touches the
event queue: it returns signals and the main loop queues them. That keeps it testable on its
own and swappable without changing any other component.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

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
        return [SignalEvent(event.date, {self.symbol: 1.0})]


class EqualWeight(Strategy):
    """Hold every active stock in the universe at the same weight, 1/N each.

    It is the "no skill" benchmark from docs/PROJECT.md and a test of the multi-stock engine:
    its result is easy to reason about, so mistakes stand out.

    "Active" means listed (has traded at least once up to today) and its data has not ended.
    A stock with a one-off gap today still counts; its order just waits for its next bar.

    It rebalances on the first trading day and then every ``rebalance_every`` trading days.
    With ``rebalance_every=None`` it buys once and holds (an equal-weight buy-and-hold).
    Month-end rebalancing from the trading calendar comes in Phase 6.
    """

    def __init__(self, symbols: Sequence[str], rebalance_every: int | None = None) -> None:
        if not symbols:
            raise ValueError("at least one symbol is required")
        if rebalance_every is not None and rebalance_every < 1:
            raise ValueError(f"rebalance_every must be at least 1, got {rebalance_every}")
        self.symbols = tuple(symbols)
        self.rebalance_every = rebalance_every
        self._days_since: int | None = None  # trading days since the last rebalance

    def on_market(self, event: MarketEvent, data: DataHandler) -> list[SignalEvent]:
        if self._days_since is not None:
            self._days_since += 1
            if self.rebalance_every is None or self._days_since < self.rebalance_every:
                return []
        active = [s for s in self.symbols if data.is_active(s)]
        if not active:
            return []  # nothing has listed yet: try again tomorrow
        self._days_since = 0
        return [SignalEvent(event.date, {s: 1.0 / len(active) for s in active})]
