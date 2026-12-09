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

Phase 5, many stocks at once:

* Sells before buys. On every bar the waiting sells are filled first and their proceeds
  are counted before any buy is filled, so a rebalance can pay for its buys with its sells.
* Buying power. A real broker will not let you spend money you do not have. Buys were
  sized from yesterday's close, but the sells fill at today's open, so the proceeds can
  come in lower than the Portfolio expected. If today's buys add up to more than the cash
  available (``buying_power`` plus today's sell proceeds after fees), every buy is scaled
  down by the same factor. Relative weights stay as intended and cash never goes negative.
* A stock whose data has ended (``DataHandler.has_ended``): a sell fills at its last
  available close (with the usual slippage and fees), because that is the last price it
  ever had (CLAUDE.md rule). A buy can never fill, so it is cancelled.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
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
    def on_market(self, event: MarketEvent, buying_power: float | None = None) -> list[FillEvent]:
        """Fill whatever can be filled on this new bar; return the fills, sells first.

        ``buying_power`` is the cash in the account before today's fills. Buys may spend at
        most that plus today's sell proceeds. None means no limit (used in unit tests).
        """


class SimulatedExecutionHandler(ExecutionHandler):
    """Fills market orders at the next available open, with optional slippage and fees.

    If a symbol has no bar on the next trading day (a gap in its data), its order keeps
    waiting until the symbol trades again. Orders still waiting when the data ends are left
    unfilled and can be inspected through ``pending_orders``.

    An order that rounds down to zero whole shares (say, ₹500 for a ₹2,000 stock) does not
    trade; it is kept in ``unfilled_orders`` so it can be inspected. A buy for a stock whose
    data has ended is kept in ``cancelled_orders``.
    """

    def __init__(self, data: DataHandler, settings: ExecutionSettings | None = None) -> None:
        self._data = data
        self.settings = settings if settings is not None else ExecutionSettings()
        self._pending: list[OrderEvent] = []
        self._too_small: list[OrderEvent] = []
        self._cancelled: list[OrderEvent] = []

    @property
    def unfilled_orders(self) -> list[OrderEvent]:
        """Orders that reached their fill bar but were too small for one whole share."""
        return list(self._too_small)

    @property
    def cancelled_orders(self) -> list[OrderEvent]:
        """Buys that could never fill because the stock's data ended first."""
        return list(self._cancelled)

    @property
    def pending_orders(self) -> list[OrderEvent]:
        """Orders received but not yet filled (they fill at the next bar's open)."""
        return list(self._pending)

    def on_order(self, order: OrderEvent) -> None:
        """Queue an order. It fills on a later bar, never on the bar that produced it."""
        self._pending.append(order)

    def on_market(self, event: MarketEvent, buying_power: float | None = None) -> list[FillEvent]:
        """Fill queued orders at today's open (sells first, then buys within ``buying_power``)."""
        still_waiting: list[OrderEvent] = []
        sells: list[tuple[OrderEvent, float]] = []  # (order, price before slippage)
        buys: list[tuple[OrderEvent, float]] = []
        for order in self._pending:
            if order.date >= event.date:  # never fill on the bar the order was decided on
                still_waiting.append(order)
                continue
            if self._data.has_ended(order.symbol):
                last = self._data.get_latest_bar(order.symbol)
                if order.side is Side.SELL and last is not None:
                    sells.append((order, last.close))  # exit at the last price it ever had
                else:
                    self._cancelled.append(order)
                continue
            bar = self._data.get_latest_bar(order.symbol)
            if bar is None or bar.date != event.date:  # no bar today: wait for the next one
                still_waiting.append(order)
                continue
            (sells if order.side is Side.SELL else buys).append((order, bar.open))
        self._pending = still_waiting

        fills: list[FillEvent] = []
        proceeds = 0.0
        for order, price in sells:
            fill = self._fill(order, price, event)
            if fill is None:
                self._too_small.append(order)
                continue
            fills.append(fill)
            proceeds += fill.gross_value - fill.commission

        scale = 1.0
        if buying_power is not None and buys:
            available = max(buying_power + proceeds, 0.0)
            wanted = sum(self._spend(order, price) for order, price in buys)
            if wanted > available:
                # The tiny haircut keeps float rounding in the sum from overshooting the cash.
                scale = available / wanted * (1 - 1e-12)
        for order, price in buys:
            if scale < 1.0:
                notional = self._spend(order, price) * scale
                if notional <= 0.0:  # no cash at all for this buy
                    self._too_small.append(order)
                    continue
                order = replace(order, notional=notional, quantity=None)
            fill = self._fill(order, price, event)
            if fill is None:
                self._too_small.append(order)
                continue
            fills.append(fill)
        return fills

    def _spend(self, order: OrderEvent, open_price: float) -> float:
        """Rupees a buy will use, fees included. Rupee-sized buys use exactly their notional."""
        if order.notional is not None:
            return order.notional
        assert order.quantity is not None
        value = order.quantity * self.settings.slipped_price(Side.BUY, open_price)
        return value + self.settings.costs.cost(Side.BUY, value)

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
