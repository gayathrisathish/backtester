"""Phase 3, test 1: buy-and-hold through the engine matches a one-line pandas calculation.

The engine path (events, queue, DataHandler, Portfolio, ExecutionHandler) and the pandas
path share no code, so agreement to ~1e-10 means the engine's timing and bookkeeping are
right: signal on the first close, fill at the next open, mark every day at the close.
"""

import pandas as pd
import pytest

from backtester.strategy import BuyAndHold
from tests.engine_testkit import CAPITAL, Dataset, real_dataset, run_engine


def pandas_buy_and_hold(ds: Dataset) -> pd.Series:
    """The reference answer, computed with pandas only."""
    px, cal = ds.stock_bars(), ds.window_calendar()
    # All capital buys at the open of the stock's 2nd bar (the signal is the 1st bar's close),
    # then equity = shares x latest close, carried over gap days; all cash before the fill.
    return (
        (CAPITAL / px["open"].iloc[1] * px["close"])
        .reindex(cal)
        .ffill()
        .where(cal >= px.index[1], CAPITAL)
    )


def assert_engine_matches_pandas(ds: Dataset) -> None:
    bt = run_engine(ds, BuyAndHold(ds.symbol))
    actual = bt.portfolio.equity_frame()["total"]
    expected = pandas_buy_and_hold(ds)

    assert len(actual) == len(expected)
    assert (actual.index == expected.index).all()
    pd.testing.assert_series_equal(
        actual, expected, check_names=False, check_index=False, check_freq=False, rtol=1e-10
    )

    # And the single trade happened where and at the price the formula assumes.
    px = ds.stock_bars()
    (fill,) = bt.portfolio.fills
    assert pd.Timestamp(fill.date) == px.index[1]
    assert fill.fill_price == px["open"].iloc[1]
    assert bt.execution.pending_orders == []


def test_buy_and_hold_matches_one_line_pandas(dataset: Dataset):
    assert_engine_matches_pandas(dataset)


def test_buy_and_hold_matches_pandas_for_every_real_stock():
    """Same check for every stock in the universe, in-sample only. Skipped without data."""
    ds = real_dataset()
    in_window = ds.prices[
        (ds.prices["date"] >= pd.Timestamp(ds.start)) & (ds.prices["date"] <= pd.Timestamp(ds.end))
    ]
    counts = in_window.groupby("symbol").size()
    symbols = counts[counts >= 2].index  # needs a signal bar and a fill bar
    assert len(symbols) > 0
    failures = []
    for symbol in symbols:
        try:
            assert_engine_matches_pandas(
                Dataset(ds.name, in_window, ds.calendar, symbol, ds.start, ds.end)
            )
        except AssertionError as err:
            failures.append(f"{symbol}: {err}")
    if failures:
        pytest.fail("\n".join(failures))
