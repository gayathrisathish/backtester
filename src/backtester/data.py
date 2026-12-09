"""DataHandler: replays stored daily bars one trading day at a time.

The DataHandler is the only component that holds price data, and it only hands out bars dated
on or before the current simulated day. Everything else (strategy, portfolio, execution) asks
it for bars, so look-ahead is prevented in one place instead of being every component's job.

pandas is used only in ``from_frame``/``from_parquet`` to load and convert the data up front.
The replay itself works on plain Python lists of frozen ``Bar`` objects.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from backtester.events import MarketEvent
from backtester.prep.store import load_prices


@dataclass(frozen=True)
class Bar:
    """One day of adjusted OHLCV prices for one symbol."""

    date: date
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: float


class DataHandler(ABC):
    """Interface every data source must provide (historic replay now, possibly live later)."""

    @property
    @abstractmethod
    def symbols(self) -> tuple[str, ...]:
        """Symbols this handler streams."""

    @property
    @abstractmethod
    def current_date(self) -> date | None:
        """The simulated "today", or None before the first ``update_bars`` call."""

    @abstractmethod
    def update_bars(self) -> MarketEvent | None:
        """Advance to the next trading day and return its MarketEvent, or None when finished."""

    @abstractmethod
    def get_latest_bars(self, symbol: str, n: int = 1) -> list[Bar]:
        """Return up to ``n`` most recent bars for ``symbol``, oldest first, none after today."""

    def get_latest_bar(self, symbol: str) -> Bar | None:
        """The most recent bar for ``symbol`` up to today, or None if it has none yet."""
        bars = self.get_latest_bars(symbol, 1)
        return bars[-1] if bars else None

    def has_bar_today(self, symbol: str) -> bool:
        """True if ``symbol`` traded on the current date (False on a gap or before listing)."""
        bar = self.get_latest_bar(symbol)
        return bar is not None and bar.date == self.current_date

    @abstractmethod
    def has_ended(self, symbol: str) -> bool:
        """True once ``symbol``'s data has stopped for good: it will never trade again.

        Becomes True on the first trading day AFTER its last bar, never on the last bar
        itself. This stands in for a delisting notice, which a live system would get from
        the exchange: on the day it happens we know the stock is gone, but not before.
        """

    def is_active(self, symbol: str) -> bool:
        """Listed (has traded at least once up to today) and its data has not ended.

        An active stock may still have a one-off gap today; orders for it then wait.
        """
        return self.get_latest_bar(symbol) is not None and not self.has_ended(symbol)


class HistoricDataHandler(DataHandler):
    """Replays historic bars day by day, following a trading calendar.

    The calendar (built from the data in Phase 1) drives the clock, not each stock's own
    dates, so every stock moves forward in sync: on each trading day, every symbol's bar for
    that day (if it has one) is released at the same moment. A stock with no bar on a trading
    day simply has nothing new that day; its latest bar stays the previous one. Missing days
    are never filled in. A stock that lists late is invisible (no bars) until its first day.

    A stock's data "ends" after its last loaded bar (``has_ended``). One edge case: data is
    only loaded up to ``end``, so a stock whose only missing day is the very last day of the
    window looks ended on that last day. That can only affect the final day of a run.

    Only bars dated up to ``end`` are loaded at all, so the backtest cannot reach data after
    its own window even by mistake.

    Warm-up (Phase 6): bars from ``history_start`` up to the day before ``start`` are loaded
    as already-past history. They are visible through ``get_latest_bars`` from the first
    replayed day, but those days are never replayed, so no strategy can trade on them and the
    equity curve starts at ``start``. This is how the 12-month momentum lookback gets its
    2009 data while trading starts in 2010. Without ``history_start`` nothing before ``start``
    is loaded.
    """

    def __init__(
        self,
        bars: Iterable[Bar],
        calendar: Sequence[date],
        symbols: Sequence[str],
        start: date,
        end: date,
        history_start: date | None = None,
    ) -> None:
        if start > end:
            raise ValueError(f"start {start} is after end {end}")
        if history_start is not None and history_start > start:
            raise ValueError(f"history_start {history_start} is after start {start}")
        first = start if history_start is None else history_start
        if not symbols:
            raise ValueError("at least one symbol is required")
        if len(set(symbols)) != len(symbols):
            raise ValueError(f"duplicate symbols in {list(symbols)}")

        self._symbols = tuple(symbols)
        loaded_days = sorted(d for d in calendar if first <= d <= end)
        # Only [start, end] is replayed; earlier loaded days are warm-up history.
        self._calendar: list[date] = [d for d in loaded_days if d >= start]
        if not self._calendar:
            raise ValueError(f"no trading days between {start} and {end}")
        trading_days = set(loaded_days)

        self._bars: dict[str, list[Bar]] = {s: [] for s in self._symbols}
        for bar in bars:
            # Rows outside the window or on non-trading days are never stored.
            if bar.symbol in self._bars and bar.date in trading_days:
                self._bars[bar.symbol].append(bar)
        for symbol, series in self._bars.items():
            series.sort(key=lambda b: b.date)
            dates = [b.date for b in series]
            if len(dates) != len(set(dates)):
                raise ValueError(f"duplicate bars for {symbol}")

        empty = [s for s, series in self._bars.items() if not series]
        if empty:
            raise ValueError(f"no bars between {first} and {end} for {empty}")

        # Replay state: index of the next calendar day, and per symbol how many of its bars
        # have been "released" (bars[:released] are visible; the rest are the future).
        # Warm-up bars (before start) count as released from the outset, but nothing at all is
        # visible until the first update_bars() call, so "before the first day" stays empty.
        self._day_index = 0
        self._current_date: date | None = None
        self._released: dict[str, int] = {s: 0 for s in self._symbols}
        self._history: dict[str, int] = {
            s: sum(1 for b in series if b.date < start) for s, series in self._bars.items()
        }

    @classmethod
    def from_frame(
        cls,
        prices: pd.DataFrame,
        calendar: Iterable[date] | pd.DatetimeIndex,
        symbols: Sequence[str],
        start: date,
        end: date,
        history_start: date | None = None,
    ) -> HistoricDataHandler:
        """Build from long-format prices (date, symbol, open, high, low, close, volume).

        Filtering happens here with pandas, before any Bar objects exist, so data after ``end``
        (and before the warm-up) is dropped at load time.
        """
        first = start if history_start is None else history_start
        df = prices[prices["symbol"].isin(symbols)].copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df[(df["date"] >= pd.Timestamp(first)) & (df["date"] <= pd.Timestamp(end))]
        bars = [
            Bar(
                date=row.date.date(),
                symbol=str(row.symbol),
                open=float(row.open),
                high=float(row.high),
                low=float(row.low),
                close=float(row.close),
                volume=float(row.volume),
            )
            for row in df.itertuples(index=False)
        ]
        cal = [pd.Timestamp(d).date() for d in calendar]
        return cls(bars, cal, symbols, start, end, history_start)

    @classmethod
    def from_parquet(
        cls,
        prices_path: Path,
        calendar_path: Path,
        symbols: Sequence[str],
        start: date,
        end: date,
        history_start: date | None = None,
    ) -> HistoricDataHandler:
        """Load the cleaned Phase 1 Parquet files. Never downloads; fails if they are missing."""
        prices = load_prices(prices_path)
        if not calendar_path.exists():
            raise FileNotFoundError(
                f"{calendar_path} not found. Run `uv run python scripts/clean_data.py` first."
            )
        calendar = pd.DatetimeIndex(pd.read_parquet(calendar_path)["date"])
        return cls.from_frame(prices, calendar, symbols, start, end, history_start)

    @property
    def symbols(self) -> tuple[str, ...]:
        """All symbols this handler streams, in load order."""
        return self._symbols

    @property
    def current_date(self) -> date | None:
        """The simulated date of the latest bar released, or None before the first one."""
        return self._current_date

    def update_bars(self) -> MarketEvent | None:
        """Release the next trading day's bars; return its MarketEvent, or None at the end."""
        if self._day_index >= len(self._calendar):
            return None
        today = self._calendar[self._day_index]
        self._day_index += 1
        self._current_date = today
        for symbol, series in self._bars.items():
            n = max(self._released[symbol], self._history[symbol])
            while n < len(series) and series[n].date <= today:
                n += 1
            self._released[symbol] = n
        return MarketEvent(today)

    def get_latest_bars(self, symbol: str, n: int = 1) -> list[Bar]:
        """Return the last ``n`` bars of ``symbol`` up to the current simulated date."""
        if symbol not in self._bars:
            raise KeyError(f"unknown symbol {symbol!r}")
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        released = self._released[symbol]
        # Slicing returns a new list, so callers cannot reach the hidden future bars.
        return self._bars[symbol][max(0, released - n) : released]

    def has_ended(self, symbol: str) -> bool:
        """True once every bar of ``symbol`` is released and today is past its last one."""
        if symbol not in self._bars:
            raise KeyError(f"unknown symbol {symbol!r}")
        series = self._bars[symbol]
        # All bars released and today is past the last one: nothing more will ever arrive.
        return (
            self._current_date is not None
            and self._released[symbol] == len(series)
            and self._current_date > series[-1].date
        )
