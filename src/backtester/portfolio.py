"""Portfolio: the books. Tracks cash and positions, records daily equity, sizes orders.

Sizing rule: buys are sized in rupees and sells in shares. A buy can then never spend more
cash than exists, and a sell can never sell more shares than are held, whatever the next
open turns out to be.

Valuation: positions are marked at the latest available close (today's, or the last one
before a gap). Equity is recorded once per day, after that day's fills.

Phase 5: a signal is a whole target portfolio ({symbol: weight}). The Portfolio turns it
into sells first, then buys, records every rebalance's turnover and costs, and closes any
holding whose data has stopped (exit at the last price, then hold the cash until the next
rebalance; CLAUDE.md).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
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


@dataclass
class RebalanceRecord:
    """One rebalance and every trade it led to, until the next rebalance.

    ``date`` is the signal date (a close); its trades fill on later days. All rupee values
    are gross trade values (shares x fill price), before fees. Trades that happen between
    rebalances (a forced exit when a stock's data stops, or a fill delayed by a gap) are
    counted in the rebalance before them, so the records always add up to the totals.
    """

    date: date
    equity: float  # total equity at the signal's close: the base for turnover
    bought: float = 0.0
    sold: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0
    fills: int = 0

    @property
    def turnover(self) -> float:
        """Share of the portfolio traded, counting each rupee once: (bought + sold) / 2 / equity.

        Moving 10% of equity from one stock into another is 10% turnover (not 20%).
        Investing all cash on the first rebalance (buys only) is 50% by this definition.
        """
        return (self.bought + self.sold) / 2 / self.equity

    @property
    def costs(self) -> float:
        """Fees plus slippage, in rupees."""
        return self.commission + self.slippage


@dataclass(frozen=True)
class EquityPoint:
    """The portfolio's value at the close of one trading day."""

    date: date
    cash: float
    holdings_value: float
    total: float


class Portfolio:
    """Turns target-portfolio signals into orders and books fills.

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
        self._rebalances: list[RebalanceRecord] = []
        self._exiting: set[str] = set()  # holdings already ordered out because data ended

    # ----- read-only views -------------------------------------------------------------

    @property
    def cash(self) -> float:
        """Cash currently held, in rupees."""
        return self._cash

    @property
    def positions(self) -> dict[str, float]:
        """Shares held per symbol (a copy; changing it does not change the portfolio)."""
        return dict(self._positions)

    @property
    def equity_curve(self) -> list[EquityPoint]:
        """Daily equity points recorded so far (a copy)."""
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

    @property
    def rebalances(self) -> list[RebalanceRecord]:
        """Every rebalance so far with its turnover and costs (copies)."""
        return [replace(r) for r in self._rebalances]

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
        """Cash plus holdings marked at the latest close."""
        return self._cash + self.holdings_value()

    # ----- event handlers --------------------------------------------------------------

    def on_signal(self, signal: SignalEvent) -> list[OrderEvent]:
        """Turn a target portfolio into the orders that move every position towards it.

        Sizing uses today's close (the latest price we are allowed to see) and total equity
        at that close; orders fill at the next open, so realised weights will differ slightly
        from the targets. That gap is real and is not "corrected" with future data.

        Sells come first in the returned list, then buys. Sells are sized in shares (a full
        exit sells every share). Buys are sized in rupees, and if they add up to more than
        today's cash plus the expected sell proceeds (at today's close), they are all scaled
        down by the same factor: no leverage. The broker checks again at fill time with the
        real proceeds.

        A stock whose data has ended is skipped: it cannot be traded, and if it is held,
        ``exit_ended_positions`` closes it.
        """
        equity = self.total_equity()
        self._rebalances.append(RebalanceRecord(signal.date, equity))

        sells: list[OrderEvent] = []
        buys: list[tuple[str, float]] = []
        expected_proceeds = 0.0
        # Sorted, so the order of orders never depends on dict ordering (reproducible runs).
        for symbol in sorted(set(self._positions) | set(signal.weights)):
            target = signal.weight(symbol)
            held = self._positions.get(symbol, 0.0)
            if self._data.has_ended(symbol):
                continue
            bar = self._data.get_latest_bar(symbol)
            if bar is None:
                if target > 0.0:
                    raise ValueError(f"signal for {symbol} before it has any price")
                continue
            price = bar.close
            delta_value = target * equity - held * price

            if target == 0.0 and held > 0:
                # Close out: sell every share, so nothing is left over whatever the open is.
                quantity = held
            elif delta_value < -_RUPEE_TOLERANCE:
                quantity = min(held, -delta_value / price)
            else:
                if delta_value > _RUPEE_TOLERANCE:
                    buys.append((symbol, delta_value))
                continue
            sells.append(OrderEvent(signal.date, symbol, Side.SELL, quantity=quantity))
            expected_proceeds += quantity * price

        # Never plan to spend more than we have now plus what the sells should bring in.
        budget = self._cash + expected_proceeds
        wanted = sum(amount for _, amount in buys)
        scale = min(1.0, budget / wanted) if wanted > 0 else 1.0
        orders = list(sells)
        for symbol, amount in buys:
            notional = amount * scale
            if notional > _RUPEE_TOLERANCE:
                orders.append(OrderEvent(signal.date, symbol, Side.BUY, notional=notional))
        return orders

    def exit_ended_positions(self, today: date) -> list[OrderEvent]:
        """Sell every holding whose data has stopped (CLAUDE.md rule).

        Called by the main loop once per day, after the day's events. The broker fills these
        at the stock's last available close. The cash then waits for the next rebalance;
        nothing reinvests it early.
        """
        orders = []
        for symbol, held in sorted(self._positions.items()):
            if symbol not in self._exiting and self._data.has_ended(symbol):
                self._exiting.add(symbol)
                orders.append(OrderEvent(today, symbol, Side.SELL, quantity=held))
        return orders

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
            self._exiting.discard(fill.symbol)
        else:
            self._positions[fill.symbol] = held
        self._fills.append(fill)

        if self._rebalances:  # every fill follows some signal; attribute it to the latest
            record = self._rebalances[-1]
            if fill.side is Side.BUY:
                record.bought += fill.gross_value
            else:
                record.sold += fill.gross_value
            record.commission += fill.commission
            record.slippage += fill.slippage
            record.fills += 1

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

    def rebalance_frame(self) -> pd.DataFrame:
        """Per-rebalance turnover and costs as a DataFrame indexed by signal date."""
        frame = pd.DataFrame(
            [
                (r.date, r.equity, r.bought, r.sold, r.turnover, r.commission, r.slippage, r.fills)
                for r in self._rebalances
            ],
            columns=[
                "date",
                "equity",
                "bought",
                "sold",
                "turnover",
                "commission",
                "slippage",
                "fills",
            ],
        )
        frame["date"] = pd.to_datetime(frame["date"])
        return frame.set_index("date")
