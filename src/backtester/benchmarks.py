"""Benchmarks to compare the strategy against (docs/PROJECT.md: two of them).

1. **Nifty 100 index**: what a passive investor in the same universe would have earned. It is
   read from the cleaned index file and rebased to the starting capital. Two caveats, both
   written into every saved run:
   - ^CNX100 on Yahoo is a PRICE index: dividends are not included, while the stock prices
     the strategy trades are dividend-adjusted (auto_adjust=True). The index is therefore
     handicapped by roughly the dividend yield (about 1-1.5% a year).
   - It pays no costs (an index fund would pay a small expense ratio).
2. **Equal-weight universe**: every stock in the same universe at 1/N, run through the SAME
   engine with the same costs, slippage and month-end rebalance dates as the strategy. This
   is the "no skill" portfolio: any gap between it and momentum comes from stock selection,
   not from the universe (survivorship bias affects both equally) or from the cost model.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import pandas as pd

from backtester.backtest import Backtest
from backtester.data import HistoricDataHandler
from backtester.execution import ExecutionSettings, SimulatedExecutionHandler
from backtester.membership import Universe
from backtester.portfolio import Portfolio
from backtester.strategy import EqualWeight, Strategy


def index_benchmark(
    index_prices: pd.DataFrame, dates: pd.DatetimeIndex, initial_capital: float
) -> pd.Series:
    """Index closes on the strategy's trading days, scaled so the first day = initial capital.

    ``index_prices`` is the long-format clean index file (date, close, ...). If the index has
    no row on a trading day, the last earlier close is used (carried forward, never back).
    """
    closes = index_prices.assign(date=pd.to_datetime(index_prices["date"]))
    closes = closes.drop_duplicates("date").set_index("date")["close"].sort_index()
    # Carry forward only from earlier dates: reindex on the union, then forward-fill.
    union = closes.index.union(dates)
    aligned = closes.reindex(union).ffill().reindex(dates)
    if aligned.isna().any():
        missing = aligned[aligned.isna()].index[0]
        raise ValueError(f"no Nifty 100 close on or before {missing:%Y-%m-%d}")
    return (aligned / aligned.iloc[0] * initial_capital).rename("nifty100")


def run_engine(
    prices: pd.DataFrame,
    calendar: Sequence[date],
    symbols: Sequence[str],
    strategy: Strategy,
    start: date,
    end: date,
    initial_capital: float,
    settings: ExecutionSettings,
    history_start: date | None = None,
) -> tuple[Portfolio, HistoricDataHandler]:
    """Run one strategy through the event-driven engine and return its books.

    A fresh DataHandler, Portfolio and broker every call, so two runs (strategy and
    benchmark) can never share state.
    """
    data = HistoricDataHandler.from_frame(prices, calendar, symbols, start, end, history_start)
    portfolio = Portfolio(data, initial_capital)
    Backtest(data, strategy, portfolio, SimulatedExecutionHandler(data, settings)).run()
    return portfolio, data


def equal_weight_benchmark(
    prices: pd.DataFrame,
    calendar: Sequence[date],
    symbols: Sequence[str],
    rebalance_dates: Sequence[date],
    start: date,
    end: date,
    initial_capital: float,
    settings: ExecutionSettings,
    universe: Universe | None = None,
) -> Portfolio:
    """Equal-weight portfolio of every active stock, trading only on ``rebalance_dates``.

    Pass the strategy's own signal dates: then both sit in cash until the same first signal
    (end of January 2010 for 12-1 momentum) and rebalance on the same month-ends, so the gap
    between them is stock selection alone. No warm-up is needed: it reads no history.

    With a point-in-time ``universe`` (Phase 9) it holds only that day's index members, so
    both portfolios still choose from exactly the same stocks.
    """
    strategy = EqualWeight(symbols, rebalance_dates=rebalance_dates, universe=universe)
    portfolio, _ = run_engine(
        prices, calendar, symbols, strategy, start, end, initial_capital, settings
    )
    return portfolio
