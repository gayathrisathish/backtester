"""Shared pieces for the correctness tests: datasets, test-only strategies, a runner.

Phase 4: every correctness test runs twice, FRICTIONLESS (Phase 2 behaviour, so results can
be checked against plain pandas arithmetic) and REALISTIC (the fees, slippage and whole
shares from config/backtest.yaml).

The strategies here exist only to exercise the engine (lots of buys, partial sells and full
exits). They are not trading ideas and are never tuned.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import pytest

from backtester.backtest import Backtest
from backtester.config import load_config, repo_path
from backtester.data import DataHandler, HistoricDataHandler
from backtester.events import MarketEvent, OrderEvent, SignalEvent
from backtester.execution import ExecutionSettings, SimulatedExecutionHandler
from backtester.portfolio import Portfolio
from backtester.strategy import EqualWeight, Strategy

CAPITAL = 1_000_000.0

FRICTIONLESS = ExecutionSettings()
REALISTIC = ExecutionSettings.from_config(load_config("config/backtest.yaml")["execution"])
SETTINGS = {"frictionless": FRICTIONLESS, "realistic": REALISTIC}


# ----- datasets -----------------------------------------------------------------------


@dataclass(frozen=True)
class Dataset:
    """One stock's long-format prices plus the trading calendar and backtest window."""

    name: str
    prices: pd.DataFrame  # long format: date, symbol, open, high, low, close, volume
    calendar: pd.DatetimeIndex
    symbol: str
    start: date
    end: date

    def window_calendar(self) -> pd.DatetimeIndex:
        """Trading days inside [start, end]."""
        cal = self.calendar
        return cal[(cal >= pd.Timestamp(self.start)) & (cal <= pd.Timestamp(self.end))]

    def stock_bars(self) -> pd.DataFrame:
        """The symbol's bars inside the window and on trading days, indexed by date."""
        px = self.prices[self.prices["symbol"] == self.symbol].set_index("date").sort_index()
        return px[px.index.isin(self.window_calendar())]


def random_walk_prices(
    symbol: str, days: pd.DatetimeIndex, seed: int, gap_prob: float = 0.0
) -> pd.DataFrame:
    """Lognormal random-walk bars with an overnight gap, so open never equals the prior close.

    ``gap_prob`` randomly removes that share of days (missing bars inside the stock's life).
    """
    rng = np.random.default_rng(seed)
    n = len(days)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, n)))
    prev_close = np.concatenate([[100.0], close[:-1]])
    open_ = prev_close * np.exp(rng.normal(0.0, 0.01, n))
    df = pd.DataFrame(
        {
            "date": days,
            "symbol": symbol,
            "open": open_,
            "high": np.maximum(open_, close) * 1.01,
            "low": np.minimum(open_, close) * 0.99,
            "close": close,
            "volume": 1_000_000.0,
        }
    )
    keep = rng.random(n) >= gap_prob
    keep[:1] = True  # always trade on the first day so the dataset is not empty
    return df[keep].reset_index(drop=True)


def synthetic_datasets() -> dict[str, Dataset]:
    """Synthetic cases chosen to hit the edge cases of the engine's timing rules."""
    days = pd.bdate_range("2010-01-01", "2011-12-30", name="date")
    start, end = date(2010, 1, 1), date(2011, 12, 30)

    gappy = random_walk_prices("AAA", days, seed=1, gap_prob=0.05)

    late = random_walk_prices("AAA", days[days >= "2010-04-01"], seed=2)

    # The stock has no bar on the day after the buy signal, so the fill must wait a day.
    no_next = random_walk_prices("AAA", days, seed=3)
    no_next = no_next.drop(index=1).reset_index(drop=True)

    return {
        d.name: d
        for d in [
            Dataset("random_walk_with_gaps", gappy, days, "AAA", start, end),
            Dataset("lists_after_start", late, days, "AAA", start, end),
            Dataset("gap_after_signal", no_next, days, "AAA", start, end),
        ]
    }


def real_dataset() -> Dataset:
    """The cleaned Phase 1 data for the configured symbol and in-sample window, or skip.

    Rows after the in-sample end are filtered out while the Parquet file is read, so
    out-of-sample prices never even reach memory.
    """
    cfg = load_config("config/backtest.yaml")
    paths = load_config(cfg["data_config"])["paths"]
    prices_path, cal_path = repo_path(paths["clean_prices"]), repo_path(paths["calendar"])
    if not (prices_path.exists() and cal_path.exists()):
        pytest.skip("real data not found in data/clean/ (run the Phase 1 scripts)")

    in_sample_end = pd.Timestamp(str(cfg["in_sample_end"]))
    start, end = pd.Timestamp(str(cfg["start"])), pd.Timestamp(str(cfg["end"]))
    assert end <= in_sample_end, "tests must never touch the out-of-sample period"

    only_in_sample = [("date", "<=", in_sample_end)]
    prices = pd.read_parquet(prices_path, filters=only_in_sample)
    prices["date"] = pd.to_datetime(prices["date"])
    calendar = pd.DatetimeIndex(pd.read_parquet(cal_path, filters=only_in_sample)["date"])
    return Dataset(
        "real_in_sample",
        prices,
        calendar,
        str(cfg["buy_and_hold"]["symbol"]),
        start.date(),
        end.date(),
    )


# ----- test-only strategies -----------------------------------------------------------


class RecordingStrategy(Strategy):
    """Base class that remembers every signal it emitted."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        self.signals: list[SignalEvent] = []

    def on_market(self, event: MarketEvent, data: DataHandler) -> list[SignalEvent]:
        if not data.has_bar_today(self.symbol):
            return []
        weight = self.weight(event, data)
        if weight is None:
            return []
        signal = SignalEvent(event.date, {self.symbol: weight})
        self.signals.append(signal)
        return [signal]

    def weight(self, event: MarketEvent, data: DataHandler) -> float | None:
        raise NotImplementedError


class UpDayFraction(RecordingStrategy):
    """Weight = share of the last 5 closes that were up days (0, 0.2, ..., 1).

    It depends on recent history, so it trades often and in partial sizes, and any peek at
    the future would change its decisions.
    """

    def weight(self, event: MarketEvent, data: DataHandler) -> float | None:
        bars = data.get_latest_bars(self.symbol, 6)
        if len(bars) < 6:
            return None
        ups = sum(b.close > a.close for a, b in zip(bars, bars[1:], strict=False))
        return ups / 5


class CyclingWeights(RecordingStrategy):
    """Cycles through fixed weights on each trading day: buys, full exits, partial sells."""

    CYCLE = (1.0, 0.0, 0.5, 0.25, 1.0, 0.6)

    def __init__(self, symbol: str) -> None:
        super().__init__(symbol)
        self._i = 0

    def weight(self, event: MarketEvent, data: DataHandler) -> float | None:
        w = self.CYCLE[self._i % len(self.CYCLE)]
        self._i += 1
        return w


class PeekingStrategy(RecordingStrategy):
    """DELIBERATELY BROKEN: reads tomorrow's close from the raw data, bypassing the engine.

    Used only as a positive control, to prove the perturbation test catches look-ahead.
    """

    def __init__(self, symbol: str, prices: pd.DataFrame) -> None:
        super().__init__(symbol)
        px = prices[prices["symbol"] == symbol].sort_values("date")
        self._dates = [d.date() for d in px["date"]]
        self._close = px["close"].tolist()

    def weight(self, event: MarketEvent, data: DataHandler) -> float | None:
        i = self._dates.index(event.date)
        if i + 1 >= len(self._dates):
            return None
        return min(1.0, self._close[i + 1] / self._close[i] / 2)


# ----- runner -------------------------------------------------------------------------


class RecordingExecution(SimulatedExecutionHandler):
    """The normal simulated broker, plus a log of every order it received.

    The look-ahead test compares orders, not just fills: an order decided on the cutoff day
    fills after it, so a leak in order sizing would otherwise go unseen.
    """

    def __init__(self, data: DataHandler, settings: ExecutionSettings | None = None) -> None:
        super().__init__(data, settings)
        self.orders: list[OrderEvent] = []

    def on_order(self, order: OrderEvent) -> None:
        self.orders.append(order)
        super().on_order(order)


def run_engine(
    ds: Dataset,
    strategy: Strategy,
    prices: pd.DataFrame | None = None,
    settings: ExecutionSettings = FRICTIONLESS,
) -> Backtest:
    """Run a full backtest on one dataset (optionally with replacement prices)."""
    data = HistoricDataHandler.from_frame(
        ds.prices if prices is None else prices, ds.calendar, [ds.symbol], ds.start, ds.end
    )
    backtest = Backtest(
        data, strategy, Portfolio(data, CAPITAL), RecordingExecution(data, settings)
    )
    backtest.run()
    return backtest


# ----- Phase 5: many stocks -------------------------------------------------------------


@dataclass(frozen=True)
class Universe:
    """Many stocks' long-format prices plus the trading calendar and backtest window."""

    name: str
    prices: pd.DataFrame
    calendar: pd.DatetimeIndex
    symbols: tuple[str, ...]
    start: date
    end: date

    def window_calendar(self) -> pd.DatetimeIndex:
        cal = self.calendar
        return cal[(cal >= pd.Timestamp(self.start)) & (cal <= pd.Timestamp(self.end))]

    def wide(self, column: str) -> pd.DataFrame:
        """One column (open/close) as a calendar x symbol table; NaN where a stock has no bar."""
        px = self.prices[self.prices["symbol"].isin(self.symbols)]
        table = px.pivot(index="date", columns="symbol", values=column)
        return table.reindex(index=self.window_calendar(), columns=list(self.symbols))


def synthetic_universes() -> dict[str, Universe]:
    """A tidy universe, and a messy one with every awkward case a real universe has."""
    days = pd.bdate_range("2010-01-01", "2011-12-30", name="date")
    start, end = date(2010, 1, 1), date(2011, 12, 30)

    clean = pd.concat(
        [random_walk_prices(s, days, seed=10 + i) for i, s in enumerate("ABCDE")],
        ignore_index=True,
    )

    no_next = random_walk_prices("EEE", days, seed=24)
    messy = pd.concat(
        [
            random_walk_prices("AAA", days, seed=20, gap_prob=0.05),  # random missing days
            random_walk_prices("BBB", days[days >= "2010-04-01"], seed=21),  # lists late
            random_walk_prices("CCC", days[days <= "2011-03-31"], seed=22),  # data stops
            random_walk_prices("DDD", days, seed=23),
            no_next.drop(index=1),  # no bar on the day after the first signal
            random_walk_prices("FFF", days[(days >= "2010-06-01") & (days <= "2011-06-30")], 25),
        ],
        ignore_index=True,
    )
    symbols = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    return {
        u.name: u
        for u in [
            Universe("clean_universe", clean, days, tuple("ABCDE"), start, end),
            Universe("messy_universe", messy, days, symbols, start, end),
        ]
    }


def real_universe() -> Universe:
    """Every stock with in-sample data in the cleaned Phase 1 prices, or skip.

    Stocks that only list after the in-sample end are left out (they have no bars to replay).
    """
    ds = real_dataset()
    window = ds.prices[
        (ds.prices["date"] >= pd.Timestamp(ds.start)) & (ds.prices["date"] <= pd.Timestamp(ds.end))
    ]
    symbols = tuple(sorted(window["symbol"].unique()))
    return Universe("real_universe", window, ds.calendar, symbols, ds.start, ds.end)


class RotatingWeights(Strategy):
    """Every ``every`` trading days, hand out weights from a fixed cycle, shifted each time.

    Each rebalance therefore has buys, partial sells and full exits across many stocks at
    once. Test-only; not a trading idea.
    """

    CYCLE = (0.3, 0.0, 0.15, 0.05, 0.2, 0.0, 0.1)

    def __init__(self, symbols: tuple[str, ...], every: int = 5) -> None:
        self.symbols = symbols
        self.every = every
        self.signals: list[SignalEvent] = []
        self._day = 0

    def on_market(self, event: MarketEvent, data: DataHandler) -> list[SignalEvent]:
        self._day += 1
        if (self._day - 1) % self.every:
            return []
        active = [s for s in self.symbols if data.is_active(s)]
        k = self._day // self.every
        raw = {s: self.CYCLE[(i + k) % len(self.CYCLE)] for i, s in enumerate(active)}
        total = sum(raw.values())
        weights = {s: w / max(total, 1.0) for s, w in raw.items()}
        signal = SignalEvent(event.date, weights)
        self.signals.append(signal)
        return [signal]


class RecordingEqualWeight(EqualWeight):
    """EqualWeight that also remembers its signals."""

    def __init__(self, symbols: tuple[str, ...], rebalance_every: int | None = None) -> None:
        super().__init__(symbols, rebalance_every)
        self.signals: list[SignalEvent] = []

    def on_market(self, event: MarketEvent, data: DataHandler) -> list[SignalEvent]:
        signals = super().on_market(event, data)
        self.signals += signals
        return signals


def run_universe(
    u: Universe,
    strategy: Strategy,
    prices: pd.DataFrame | None = None,
    settings: ExecutionSettings = FRICTIONLESS,
) -> Backtest:
    """Run a full backtest over a whole universe (optionally with replacement prices)."""
    data = HistoricDataHandler.from_frame(
        u.prices if prices is None else prices, u.calendar, list(u.symbols), u.start, u.end
    )
    backtest = Backtest(
        data, strategy, Portfolio(data, CAPITAL), RecordingExecution(data, settings)
    )
    backtest.run()
    return backtest
