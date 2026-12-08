"""Portfolio: the books. Tracks cash and positions, records daily equity, sizes orders.

Sizing rule: buys are sized in rupees and sells in shares. A buy can then never spend more
cash than exists, and a sell can never sell more shares than are held, whatever the next
open turns out to be.

Valuation: positions are marked at the latest available close (today's, or the last one
before a gap). Equity is recorded once per day, after that day's fills.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from backtester.data import DataHandler
from backtester.events import FillEvent, OrderEvent, Side, SignalEvent

# Floating-point tolerance in rupees for the accounting checks below.
# 1e-6 rupees on a ₹10 lakh book is far below anything meaningful.
_RUPEE_TOLERANCE = 1e-6

# Relative tolerance for the negative-cash check, as a fraction of the fill's value.
# A buy sized as quantity = notional / price and booked as quantity * price can miss the
# notional by a few ulps (~1e-16 relative). A fixed rupee tolerance fails once the book is
# large: a ₹5e10 buy can overshoot by ~1e-5 rupees. 1e-12 is far above float noise and far
# below any real overdraft (on a ₹10 lakh fill it is 1e-6 rupees, same as the fixed floor).
_RELATIVE_TOLERANCE = 1e-12


@dataclass(frozen=True)
class EquityPoint:
    """The portfolio's value at the close of one trading day."""

    date: date
    cash: float
    holdings_value: float
    total: float


class Portfolio:
    """Turns target-weight signals into orders and books fills.

    It reads prices only through the DataHandler, so it can never value anything at a price
    from the future.
    """

    def __init__(self, data: DataHandler, initial_capital: float) -> None:
        if initial_capital <= 0:
            raise ValueError(f"initial_capital must be positive, got {initial_capital}")
        self._data = data
        self.initial_capital = float(initial_capital)
        self._cash = float(initial_capital)
        self._positions: dict[str, float] = {}
        self._equity_curve: list[EquityPoint] = []
        self._fills: list[FillEvent] = []

    # ----- read-only views -------------------------------------------------------------

    @property
    def cash(self) -> float:
        return self._cash

    @property
    def positions(self) -> dict[str, float]:
        """Shares held per symbol (a copy; changing it does not change the portfolio)."""
        return dict(self._positions)

    @property
    def equity_curve(self) -> list[EquityPoint]:
        return list(self._equity_curve)

    @property
    def fills(self) -> list[FillEvent]:
        """Every fill booked so far, in order: the trade log."""
        return list(self._fills)

    @property
    def total_commission(self) -> float:
        """Every fee and tax paid so far, in rupees."""
        return sum(f.commission for f in self._fills)

    @property
    def total_slippage(self) -> float:
        """Rupees lost to slippage so far (already inside fill prices; reporting only)."""
        return sum(f.slippage for f in self._fills)

    def holdings_value(self) -> float:
        """Market value of all positions at the latest available closes."""
        total = 0.0
        for symbol, qty in self._positions.items():
            bar = self._data.get_latest_bar(symbol)
            if bar is None:  # cannot happen: we only hold symbols that have traded
                raise RuntimeError(f"no price to value position in {symbol}")
            total += qty * bar.close
        return total

    def total_equity(self) -> float:
        return self._cash + self.holdings_value()

    # ----- event handlers --------------------------------------------------------------

    def on_signal(self, signal: SignalEvent) -> list[OrderEvent]:
        """Turn a target weight into the order that moves the position towards it.

        The trade size is worked out at today's close (the latest price we are allowed to
        see) and the order fills at the next open, so the realised weight will differ
        slightly from the target. That gap is real and is not "corrected" with future data.
        """
        bar = self._data.get_latest_bar(signal.symbol)
        if bar is None:
            raise ValueError(f"signal for {signal.symbol} before it has any price")
        price = bar.close
        held = self._positions.get(signal.symbol, 0.0)
        equity = self.total_equity()
        delta_value = signal.target_weight * equity - held * price

        if signal.target_weight == 0.0 and held > 0:
            # Close out: sell every share, so nothing is left over whatever the open is.
            return [OrderEvent(signal.date, signal.symbol, Side.SELL, quantity=held)]
        if delta_value > _RUPEE_TOLERANCE:
            # Never ask to spend more than the cash we have now (no leverage).
            notional = min(delta_value, self._cash)
            if notional <= _RUPEE_TOLERANCE:
                return []
            return [OrderEvent(signal.date, signal.symbol, Side.BUY, notional=notional)]
        if delta_value < -_RUPEE_TOLERANCE:
            quantity = min(held, -delta_value / price)
            return [OrderEvent(signal.date, signal.symbol, Side.SELL, quantity=quantity)]
        return []

    def on_fill(self, fill: FillEvent) -> None:
        """Book a fill: move cash and shares. Raises if the books would go wrong."""
        held = self._positions.get(fill.symbol, 0.0)
        if fill.side is Side.BUY:
            self._cash -= fill.gross_value + fill.commission
            held += fill.quantity
        else:
            if fill.quantity > held + 1e-9:
                raise RuntimeError(
                    f"sell of {fill.quantity} {fill.symbol} exceeds holding of {held}"
                )
            self._cash += fill.gross_value - fill.commission
            held -= fill.quantity

        # Tolerance scales with the trade, so float noise on a huge fill is not an overdraft,
        # while a real overdraft (any meaningful fraction of the fill) still raises.
        tolerance = max(
            _RUPEE_TOLERANCE, _RELATIVE_TOLERANCE * (fill.gross_value + fill.commission)
        )
        if self._cash < -tolerance:
            raise RuntimeError(f"cash went negative ({self._cash:.6f}) after {fill}")
        if fill.side is Side.BUY and self._cash < 0.0:
            # Spending the full notional can leave a tiny negative residual from float
            # rounding (within tolerance, checked above); that is zero cash, not debt.
            self._cash = 0.0

        # Drop positions that are zero up to float noise, so a closed position is really gone.
        if abs(held) <= 1e-9:
            self._positions.pop(fill.symbol, None)
        else:
            self._positions[fill.symbol] = held
        self._fills.append(fill)

    def mark_to_market(self, today: date) -> EquityPoint:
        """Record end-of-day equity. Called once per trading day, after the day's fills."""
        holdings = self.holdings_value()
        point = EquityPoint(today, self._cash, holdings, self._cash + holdings)
        self._equity_curve.append(point)
        return point

    # ----- after the backtest ----------------------------------------------------------

    def equity_frame(self) -> pd.DataFrame:
        """Equity curve as a DataFrame indexed by date, for metrics and plots after the run."""
        frame = pd.DataFrame(
            [(p.date, p.cash, p.holdings_value, p.total) for p in self._equity_curve],
            columns=["date", "cash", "holdings_value", "total"],
        )
        frame["date"] = pd.to_datetime(frame["date"])
        return frame.set_index("date")
