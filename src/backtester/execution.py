"""ExecutionHandler: a simulated broker.

Orders are created after a day's close, so they cannot trade at that close (we would be
using a price we only learned by waiting for it). They wait here and are filled at the open
of the next bar of their symbol.

Phase 4 realism, all set in config/backtest.yaml (``execution`` section):

* Slippage: a fixed number of basis points (1 bp = 0.01%) worse than the open. Buys fill
  higher, sells fill lower. It stands in for the bid-ask spread and the price moving while
  a market order executes; real market impact is not modelled.
* Fees: the CostModel in costs.py, charged as the fill's ``commission``.
* Whole shares: NSE trades whole shares only. A rupee-sized buy becomes the largest whole
  number of shares whose price plus fees fits in the rupee amount, so cash cannot go
  negative. Sells are rounded DOWN, so we never sell shares we do not have.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from backtester.costs import CostModel
from backtester.data import DataHandler
from backtester.events import FillEvent, MarketEvent, OrderEvent, Side


@dataclass(frozen=True)
class ExecutionSettings:
    """How realistic the simulated broker is. The default is the frictionless Phase 2 broker
    (no fees, no slippage, fractional shares), which the pandas cross-checks rely on."""

    costs: CostModel = CostModel()
    slippage_bps: float = 0.0
    whole_shares: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.slippage_bps < 10_000:
            raise ValueError(f"slippage_bps must be in [0, 10000), got {self.slippage_bps}")

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> ExecutionSettings:
        """Build from the ``execution`` section of config/backtest.yaml."""
        return cls(
            costs=CostModel.from_config(cfg["costs"]),
            slippage_bps=float(cfg["slippage_bps"]),
            whole_shares=bool(cfg["whole_shares"]),
        )

    def slipped_price(self, side: Side, open_price: float) -> float:
        """The price we actually get: worse than the open by ``slippage_bps``."""
        move = self.slippage_bps / 10_000
        return open_price * (1 + move) if side is Side.BUY else open_price * (1 - move)


class ExecutionHandler(ABC):
    """Interface for anything that turns orders into fills (simulated now, a broker later)."""

    @abstractmethod
    def on_order(self, order: OrderEvent) -> None:
        """Accept an order. It must not fill on the bar it was decided on."""

    @abstractmethod
    def on_market(self, event: MarketEvent) -> list[FillEvent]:
        """Fill whatever can be filled on this new bar; return the fills."""


class SimulatedExecutionHandler(ExecutionHandler):
    """Fills market orders at the next available open, with optional slippage and fees.

    If a symbol has no bar on the next trading day (a gap in its data), its order keeps
    waiting until the symbol trades again. Orders still waiting when the data ends are left
    unfilled and can be inspected through ``pending_orders``.

    An order that rounds down to zero whole shares (say, ₹500 for a ₹2,000 stock) does not
    trade; it is kept in ``unfilled_orders`` so it can be inspected.
    """

    def __init__(self, data: DataHandler, settings: ExecutionSettings | None = None) -> None:
        self._data = data
        self.settings = settings if settings is not None else ExecutionSettings()
        self._pending: list[OrderEvent] = []
        self._too_small: list[OrderEvent] = []

    @property
    def unfilled_orders(self) -> list[OrderEvent]:
        """Orders that reached their fill bar but were too small for one whole share."""
        return list(self._too_small)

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
            fill = self._fill(order, bar.open, event)
            if fill is None:
                self._too_small.append(order)
            else:
                fills.append(fill)
        self._pending = still_waiting
        return fills

    def _fill(self, order: OrderEvent, open_price: float, event: MarketEvent) -> FillEvent | None:
        """Price and size one order at this bar's open, or None if it is under one share."""
        s = self.settings
        price = s.slipped_price(order.side, open_price)
        quantity: float
        if order.notional is not None:  # a buy sized in rupees: fees come out of the budget
            if s.whole_shares:
                quantity = s.costs.max_buy_shares(order.notional, price)
            else:
                quantity = s.costs.max_buy_value(order.notional) / price
        else:
            assert order.quantity is not None  # guaranteed by OrderEvent validation
            quantity = math.floor(order.quantity + 1e-9) if s.whole_shares else order.quantity
        if quantity <= 0:
            return None
        commission = s.costs.cost(order.side, quantity * price)
        slippage = quantity * abs(price - open_price)
        return FillEvent(
            event.date, order.symbol, order.side, quantity, price, commission, slippage
        )
