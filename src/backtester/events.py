"""Event types passed between engine components through the event queue.

The flow of one trading day:

    DataHandler --MarketEvent--> Strategy --SignalEvent--> Portfolio --OrderEvent-->
    ExecutionHandler --FillEvent--> Portfolio

Events are frozen dataclasses: once created they cannot be changed, so no component can
quietly rewrite what another one decided. Dates are plain ``datetime.date`` values (not pandas
types) because the event loop runs without pandas.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from enum import Enum
from types import MappingProxyType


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


# Weights may sum to slightly more than 1 through float rounding (10 x 0.1 = 1.0000000000000002).
_WEIGHT_SUM_TOLERANCE = 1e-9


@dataclass(frozen=True)
class SignalEvent:
    """A strategy's complete target portfolio for ``date``: ``weights = {symbol: weight}``.

    Each weight is a fraction of total equity: 0.1 means "10% of the portfolio in this stock".
    Weights must be in [0, 1] and sum to at most 1 (long-only, no leverage); whatever is left
    is held as cash. Signals say WHAT the strategy wants to hold, not how many shares to
    trade; turning that into orders is the Portfolio's job.

    The mapping is the WHOLE target: any symbol not listed has a target weight of 0, so a
    stock that is held but missing from ``weights`` gets sold. A strategy can never leave an
    old position behind by forgetting to mention it.

    Phase 5 extended the Phase 2 single-symbol ``target_weight`` to this mapping: the
    Portfolio has to see every target at once to sell first and then buy with the proceeds.
    """

    date: date
    weights: Mapping[str, float]

    def __post_init__(self) -> None:
        # Copy into a read-only view, so neither the strategy nor the portfolio can change the
        # signal after it was emitted (the dataclass being frozen only protects the field).
        weights = MappingProxyType(dict(self.weights))
        for symbol, weight in weights.items():
            if not 0.0 <= weight <= 1.0:
                raise ValueError(f"weight for {symbol} must be in [0, 1], got {weight}")
        total = sum(weights.values())
        if total > 1.0 + _WEIGHT_SUM_TOLERANCE:
            raise ValueError(f"weights sum to {total}, more than 1 would need leverage")
        object.__setattr__(self, "weights", weights)

    def weight(self, symbol: str) -> float:
        """Target weight for ``symbol`` (0.0 if it is not in the target portfolio)."""
        return self.weights.get(symbol, 0.0)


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
