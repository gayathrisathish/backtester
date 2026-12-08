"""Phase 3, test 1: buy-and-hold through the engine matches a one-line pandas calculation.

The engine path (events, queue, DataHandler, Portfolio, ExecutionHandler) and the pandas
path share no code, so agreement to ~1e-10 means the engine's timing and bookkeeping are
right: signal on the first close, fill at the next open, mark every day at the close.

Phase 4 adds the same check with realism switched on (fees, slippage, whole shares). The
reference then buys the most whole shares that fit in the capital at the slipped open, pays
the fees, and keeps the leftover rupees as cash. The fee formula is written out again here
rather than imported, so the check does not just repeat the engine's own code.
"""

import math

import pandas as pd
import pytest

from backtester.costs import CostModel
from backtester.events import Side
from backtester.strategy import BuyAndHold
from tests.engine_testkit import CAPITAL, REALISTIC, Dataset, real_dataset, run_engine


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

    # And the buy happened where and at the price the formula assumes.
    px = ds.stock_bars()
    fill, *exit_fill = bt.portfolio.fills
    assert pd.Timestamp(fill.date) == px.index[1]
    assert fill.fill_price == px["open"].iloc[1]
    assert bt.execution.pending_orders == []

    # Phase 5: if the stock's data stops before the window ends, the whole holding is sold
    # at its last close (CLAUDE.md rule). Frictionless, that is exactly the value the
    # formula carries forward, so the equity check above covers it.
    if px.index[-1] < ds.window_calendar()[-2]:  # ended with at least one day to exit in
        (sale,) = exit_fill
        assert (sale.side, sale.quantity) == (Side.SELL, fill.quantity)
        assert sale.fill_price == px["close"].iloc[-1]
    else:
        assert exit_fill == []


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


# ----- Phase 4: with fees, slippage and whole shares ----------------------------------


def buy_fee(value: float, c: CostModel) -> float:
    """Delivery buy fees, written out independently of CostModel.breakdown."""
    brokerage = min(value * c.brokerage_rate, c.brokerage_max)
    fees_with_gst = (brokerage + value * (c.exchange_rate + c.sebi_rate)) * (1 + c.gst_rate)
    return fees_with_gst + value * (c.stt_rate + c.stamp_duty_rate)


def pandas_buy_and_hold_with_costs(ds: Dataset) -> tuple[pd.Series, int, float]:
    """Reference equity curve, share count and fill price with realism switched on."""
    px, cal = ds.stock_bars(), ds.window_calendar()
    price = px["open"].iloc[1] * (1 + REALISTIC.slippage_bps / 10_000)
    shares = math.floor(CAPITAL / price)
    while shares > 0 and shares * price + buy_fee(shares * price, REALISTIC.costs) > CAPITAL:
        shares -= 1
    cash = CAPITAL - shares * price - buy_fee(shares * price, REALISTIC.costs)
    equity = (cash + shares * px["close"]).reindex(cal).ffill().where(cal >= px.index[1], CAPITAL)
    return equity, shares, price


def test_buy_and_hold_with_costs_matches_pandas(dataset: Dataset):
    bt = run_engine(dataset, BuyAndHold(dataset.symbol), settings=REALISTIC)
    actual = bt.portfolio.equity_frame()["total"]
    expected, shares, price = pandas_buy_and_hold_with_costs(dataset)
    pd.testing.assert_series_equal(
        actual, expected, check_names=False, check_index=False, check_freq=False, rtol=1e-10
    )
    (fill,) = bt.portfolio.fills
    assert fill.quantity == shares
    assert fill.fill_price == pytest.approx(price, rel=1e-15)
    assert 0 <= bt.portfolio.cash < price + buy_fee(price, REALISTIC.costs)  # under one share
