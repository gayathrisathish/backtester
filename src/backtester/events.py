"""Event types passed between engine components through the event queue.

The flow of one trading day:

    DataHandler --MarketEvent--> Strategy --SignalEvent--> Portfolio --OrderEvent-->
    ExecutionHandler --FillEvent--> Portfolio

Events are frozen dataclasses: once created they cannot be changed, so no component can
quietly rewrite what another one decided. Dates are plain ``datetime.date`` values (not pandas
types) because the event loop runs without pandas.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum


class Side(Enum):
    """Direction of an order or fill."""

    BUY = "BUY"
    SELL = "SELL"


@dataclass(frozen=True)
class MarketEvent:
    """New bars for ``date`` are available from the DataHandler.

    It carries only the date, not the prices: components ask the DataHandler for bars, which
    is the single place that enforces "nothing after the current date".
    """

    date: date


@dataclass(frozen=True)
class SignalEvent:
    """A strategy's wish for how much of the portfolio should be in ``symbol``.

    ``target_weight`` is a fraction of total equity: 1.0 means fully invested, 0.0 means no
    position. Signals say WHAT the strategy wants, not how many shares to trade; turning that
    into orders is the Portfolio's job. Phase 5 extends this to many symbols at once.
    """

    date: date
    symbol: str
    target_weight: float

    def __post_init__(self) -> None:
        # Long-only, no leverage (docs/PROJECT.md).
        if not 0.0 <= self.target_weight <= 1.0:
            raise ValueError(f"target_weight must be in [0, 1], got {self.target_weight}")


@dataclass(frozen=True)
class OrderEvent:
    """A market order, sized either in rupees (``notional``) or in shares (``quantity``).

    Exactly one of the two is set. Buys are sized in rupees because the decision is made on
    today's close but filled at tomorrow's open, an unknown price; the ExecutionHandler turns
    the rupee amount into shares at the actual fill price, so the portfolio invests exactly
    what it meant to and cash never goes negative. Closing a position is sized in shares, so
    the whole holding is sold regardless of the fill price.

    ``date`` is the day the order was created. It may only fill on a LATER bar.
    """

    date: date
    symbol: str
    side: Side
    notional: float | None = None
    quantity: float | None = None

    def __post_init__(self) -> None:
        if (self.notional is None) == (self.quantity is None):
            raise ValueError("set exactly one of notional or quantity")
        size = self.notional if self.notional is not None else self.quantity
        if size is None or size <= 0:
            raise ValueError(f"order size must be positive, got {size}")


@dataclass(frozen=True)
class FillEvent:
    """An executed order: what actually traded, at what price, and what it cost.

    ``fill_price`` already includes slippage. ``commission`` is every fee and tax charged on
    top (costs.py). ``slippage`` is, for reporting only, how many rupees the slippage cost
    compared with filling exactly at the open; it is already inside ``fill_price``, so it is
    never charged a second time. ``quantity`` is always positive; ``side`` gives direction.
    """

    date: date
    symbol: str
    side: Side
    quantity: float
    fill_price: float
    commission: float = 0.0
    slippage: float = 0.0

    def __post_init__(self) -> None:
        if self.quantity <= 0:
            raise ValueError(f"fill quantity must be positive, got {self.quantity}")
        if self.fill_price <= 0:
            raise ValueError(f"fill price must be positive, got {self.fill_price}")
        if self.commission < 0:
            raise ValueError(f"commission cannot be negative, got {self.commission}")
        if self.slippage < 0:
            raise ValueError(f"slippage cannot be negative, got {self.slippage}")

    @property
    def gross_value(self) -> float:
        """Rupee value of the shares traded, before costs."""
        return self.quantity * self.fill_price


Event = MarketEvent | SignalEvent | OrderEvent | FillEvent
