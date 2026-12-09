"""Strategies: turn market data into target-weight signals.

A strategy sees the market only through the DataHandler (so only bars up to today) and only
says what it wants to hold. It never sizes orders, never sees cash, and never touches the
event queue: it returns signals and the main loop queues them. That keeps it testable on its
own and swappable without changing any other component.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from typing import Any

from backtester.data import DataHandler
from backtester.events import MarketEvent, SignalEvent
from backtester.membership import Universe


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
        """Buy the symbol (weight 1.0) on its first bar, then do nothing."""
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

    It rebalances on the first trading day and then every ``rebalance_every`` trading days;
    with ``rebalance_every=None`` it buys once and holds (an equal-weight buy-and-hold).

    Alternatively (Phase 7 benchmark) it trades ONLY on the dates in ``rebalance_dates``, not
    on the first day: given the momentum strategy's signal dates, both portfolios are in cash
    until the same first signal and then rebalance on the same month-ends, so the only
    difference between them is which stocks are held.

    With a point-in-time ``universe`` (Phase 9), only stocks that are index members on the
    rebalance day count, so the portfolio is "every Nifty 100 member of that day at 1/N". A
    stock that leaves the index is sold at the next rebalance, like any other dropped stock.
    """

    def __init__(
        self,
        symbols: Sequence[str],
        rebalance_every: int | None = None,
        rebalance_dates: Iterable[date] | None = None,
        universe: Universe | None = None,
    ) -> None:
        if not symbols:
            raise ValueError("at least one symbol is required")
        if rebalance_every is not None and rebalance_every < 1:
            raise ValueError(f"rebalance_every must be at least 1, got {rebalance_every}")
        if rebalance_every is not None and rebalance_dates is not None:
            raise ValueError("give rebalance_every or rebalance_dates, not both")
        self.symbols = tuple(symbols)
        self.rebalance_every = rebalance_every
        self.rebalance_dates = None if rebalance_dates is None else frozenset(rebalance_dates)
        self.universe = universe
        self._days_since: int | None = None  # trading days since the last rebalance

    def on_market(self, event: MarketEvent, data: DataHandler) -> list[SignalEvent]:
        """Emit equal target weights on rebalance days; otherwise emit nothing."""
        if self.rebalance_dates is not None:
            if event.date not in self.rebalance_dates:
                return []
        elif self._days_since is not None:
            self._days_since += 1
            if self.rebalance_every is None or self._days_since < self.rebalance_every:
                return []
        active = [
            s
            for s in self.symbols
            if data.is_active(s)
            and (self.universe is None or self.universe.is_member(s, event.date))
        ]
        if not active:
            return []  # nothing has listed yet: try again tomorrow
        self._days_since = 0
        return [SignalEvent(event.date, {s: 1.0 / len(active) for s in active})]


# ----- Phase 6: cross-sectional momentum ----------------------------------------------------


def month_end_dates(calendar: Iterable[date]) -> list[date]:
    """Last trading day of each month: a day whose next trading day is in another month.

    The calendar's final day is never included, because without a next trading day we cannot
    tell whether its month is over (and a signal there could not be filled anyway).

    Plain Python on purpose: the strategy calls this once at set-up, and keeping pandas out
    of strategy code keeps the event loop free of it (CLAUDE.md).
    """
    days = sorted(set(calendar))
    return [
        d
        for d, nxt in zip(days, days[1:], strict=False)
        if (d.year, d.month) != (nxt.year, nxt.month)
    ]


class CrossSectionalMomentum(Strategy):
    """Long-only 12-1 momentum: each month-end, hold the top ``top_n`` stocks at equal weight.

    On the last trading day of month t (signal at that day's close, trades at the next open):

    1. Momentum = close at month-end t-``skip_months`` / close at month-end
       t-``lookback_months`` - 1. With the defaults (12, 1) that is the return from 12 months
       ago to 1 month ago. The most recent month is skipped because one-month returns tend to
       reverse (short-term reversal), which would work against the signal.
    2. Eligible stocks only: a bar today (it is trading now), a price on or before month-end
       t-``lookback_months`` (full history), and at most ``max_missing_days`` trading days
       without a bar from that month-end through today (no gappy recent data).
    3. Rank by momentum, highest first; ties go to the alphabetically first symbol so runs are
       reproducible. Hold the top ``top_n`` at 1/k each, where k = number picked (k < top_n
       only if fewer stocks are eligible). Everything else goes to zero. If none is eligible,
       the target is all cash.

    Prices come only from the DataHandler, so only bars up to today are used. "Close at
    month-end" means the stock's last close on or before that day, which matters only for
    the rare stock with no bar exactly on it (bounded by ``max_missing_days``).

    The strategy is given the trading CALENDAR (dates only, no prices) up front. It uses it to
    know today is the month's last trading day (which needs tomorrow's date) and to count
    missing days. That is fair: NSE publishes its holiday list in advance. The one small
    stretch is an unscheduled closure, which the calendar built from data would "know" about.

    Point-in-time universe (Phase 9, optional): with a ``universe``, a stock is only eligible
    if it is an index member ON THE SIGNAL DATE (step 2 gets one more condition). Its price
    history before it joined the index is still used for the momentum: that history was public
    at the time; only membership is "as of today". A held stock that leaves the index mid-month
    is kept until the next month-end, when it is no longer eligible and is sold. Without a
    universe (v1) every symbol given is a candidate, which is today's list.

    Rankings are kept in ``scores`` ({signal date: {symbol: momentum}}, eligible stocks only)
    so every pick can be inspected and checked against pandas in the tests.
    """

    def __init__(
        self,
        symbols: Sequence[str],
        calendar: Iterable[date],
        lookback_months: int = 12,
        skip_months: int = 1,
        top_n: int = 10,
        max_missing_days: int = 0,
        universe: Universe | None = None,
    ) -> None:
        if not symbols:
            raise ValueError("at least one symbol is required")
        if skip_months < 0:
            raise ValueError(f"skip_months cannot be negative, got {skip_months}")
        if lookback_months <= skip_months:
            raise ValueError(
                f"lookback_months ({lookback_months}) must be more than skip_months ({skip_months})"
            )
        if top_n < 1:
            raise ValueError(f"top_n must be at least 1, got {top_n}")
        if max_missing_days < 0:
            raise ValueError(f"max_missing_days cannot be negative, got {max_missing_days}")
        self.symbols = tuple(symbols)
        self.lookback_months = lookback_months
        self.skip_months = skip_months
        self.top_n = top_n
        self.max_missing_days = max_missing_days
        self.universe = universe

        days = sorted(set(calendar))
        self._day_pos = {d: i for i, d in enumerate(days)}  # trading-day number, for counting
        self._month_ends = month_end_dates(days)
        self._month_end_pos = {d: i for i, d in enumerate(self._month_ends)}
        self.scores: dict[date, dict[str, float]] = {}

    @classmethod
    def from_config(
        cls,
        settings: Mapping[str, Any],
        symbols: Sequence[str],
        calendar: Iterable[date],
        universe: Universe | None = None,
    ) -> CrossSectionalMomentum:
        """Build from the ``momentum`` section of config/backtest.yaml."""
        return cls(
            symbols,
            calendar,
            lookback_months=int(settings["lookback_months"]),
            skip_months=int(settings["skip_months"]),
            top_n=int(settings["top_n"]),
            max_missing_days=int(settings["max_missing_days"]),
            universe=universe,
        )

    @property
    def rebalance_dates(self) -> list[date]:
        """Every month-end in the calendar (signals start once the lookback is covered)."""
        return list(self._month_ends)

    def on_market(self, event: MarketEvent, data: DataHandler) -> list[SignalEvent]:
        """On a month-end, rank eligible stocks by momentum and emit top-N equal weights."""
        i = self._month_end_pos.get(event.date)
        if i is None or i < self.lookback_months:
            return []  # not a month-end, or the calendar does not reach back a full lookback
        scores = self.momentum_scores(event.date, data)
        self.scores[event.date] = scores
        ranked = sorted(scores, key=lambda s: (-scores[s], s))
        picks = ranked[: self.top_n]
        weights = {s: 1.0 / len(picks) for s in picks}
        return [SignalEvent(event.date, weights)]

    def momentum_scores(self, today: date, data: DataHandler) -> dict[str, float]:
        """Momentum of every eligible stock on month-end ``today`` (ineligible ones left out)."""
        i = self._month_end_pos[today]
        start = self._month_ends[i - self.lookback_months]
        end = self._month_ends[i - self.skip_months]
        # Trading days from the lookback month-end through today, both included.
        window_days = self._day_pos[today] - self._day_pos[start] + 1

        scores: dict[str, float] = {}
        for symbol in self.symbols:
            if self.universe is not None and not self.universe.is_member(symbol, today):
                continue  # not in the index on the signal date (v2 point-in-time universe)
            if not data.has_bar_today(symbol):
                continue  # not trading now (gap, not listed yet, or data has ended)
            # A stock with every bar returns exactly the window; one with k missing days
            # returns k older bars too, which is what finds its last close before ``start``.
            bars = data.get_latest_bars(symbol, window_days)
            dates = [b.date for b in bars]
            in_window = len(bars) - bisect_left(dates, start)  # bars dated start..today
            if window_days - in_window > self.max_missing_days:
                continue
            k0 = bisect_right(dates, start)  # bars[:k0] are on or before the lookback start
            if k0 == 0:
                continue  # no price 12 months ago: not enough history
            k1 = bisect_right(dates, end)
            scores[symbol] = bars[k1 - 1].close / bars[k0 - 1].close - 1.0
        return scores
