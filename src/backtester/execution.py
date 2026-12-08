"""ExecutionHandler: a simulated broker.

Orders are created after a day's close, so they cannot trade at that close (we would be
using a price we only learned by waiting for it). They wait here and are filled at the open
of the next bar of their symbol. Phase 2 has no costs or slippage; Phase 4 adds them by
changing the fill price and the commission, not the interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from backtester.data import DataHandler
from backtester.events import FillEvent, MarketEvent, OrderEvent


class ExecutionHandler(ABC):
    """Interface for anything that turns orders into fills (simulated now, a broker later)."""

    @abstractmethod
    def on_order(self, order: OrderEvent) -> None:
        """Accept an order. It must not fill on the bar it was decided on."""

    @abstractmethod
    def on_market(self, event: MarketEvent) -> list[FillEvent]:
        """Fill whatever can be filled on this new bar; return the fills."""


class SimulatedExecutionHandler(ExecutionHandler):
    """Fills market orders at the next available open, in full, with no costs.

    If a symbol has no bar on the next trading day (a gap in its data), its order keeps
    waiting until the symbol trades again. Orders still waiting when the data ends are left
    unfilled and can be inspected through ``pending_orders``.

    Fractional shares are allowed in Phase 2; whole-share rounding comes in Phase 4.
    """

    def __init__(self, data: DataHandler) -> None:
        self._data = data
        self._pending: list[OrderEvent] = []

    @property
    def pending_orders(self) -> list[OrderEvent]:
        return list(self._pending)

    def on_order(self, order: OrderEvent) -> None:
        self._pending.append(order)

    def on_market(self, event: MarketEvent) -> list[FillEvent]:
        fills: list[FillEvent] = []
        still_waiting: list[OrderEvent] = []
        for order in self._pending:
            bar = self._data.get_latest_bar(order.symbol)
            # Fill only on a bar dated strictly after the order: never on the decision bar.
            if bar is None or bar.date != event.date or bar.date <= order.date:
                still_waiting.append(order)
                continue
            price = bar.open
            if order.notional is not None:
                quantity = order.notional / price
            else:
                assert order.quantity is not None  # guaranteed by OrderEvent validation
                quantity = order.quantity
            fills.append(FillEvent(event.date, order.symbol, order.side, quantity, price))
        self._pending = still_waiting
        return fills
