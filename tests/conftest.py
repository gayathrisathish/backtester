"""Shared synthetic data for the data-prep and engine tests. No network, no real prices."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from backtester.data import Bar, HistoricDataHandler


def make_bars(symbol: str, dates: pd.DatetimeIndex, start_price: float = 100.0) -> pd.DataFrame:
    """Well-behaved daily bars: slow upward drift, consistent OHLC, positive volume."""
    close = start_price * np.cumprod(np.full(len(dates), 1.001))
    return pd.DataFrame(
        {
            "date": dates,
            "symbol": symbol,
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1_000_000.0,
        }
    )


@pytest.fixture
def weekdays() -> pd.DatetimeIndex:
    """Two years of weekdays, used as the 'true' trading calendar in tests."""
    return pd.bdate_range("2009-01-01", "2010-12-31", name="date")


@pytest.fixture
def clean_universe(weekdays: pd.DatetimeIndex) -> pd.DataFrame:
    """Three stocks trading every day, plus one that lists halfway through."""
    late = weekdays[weekdays >= "2010-01-01"]
    return pd.concat(
        [
            make_bars("AAA", weekdays),
            make_bars("BBB", weekdays, 50.0),
            make_bars("CCC", weekdays, 200.0),
            make_bars("NEW", late, 10.0),
        ],
        ignore_index=True,
    )


# ----- Engine (Phase 2) helpers ----------------------------------------------------------

TOY_DAYS = [date(2010, 1, 4) + timedelta(days=i) for i in range(5)]  # Mon 4 to Fri 8 Jan 2010


def toy_bars(symbol: str = "AAA", days: list[date] | None = None) -> list[Bar]:
    """Bars whose prices make every test number easy to check by hand.

    Day i (0-based) has open = 100 + 10i and close = 105 + 10i, so open and close always
    differ: a fill at the wrong one is caught immediately.
    """
    days = TOY_DAYS if days is None else days
    return [
        Bar(d, symbol, 100.0 + 10 * i, 120.0 + 10 * i, 95.0 + 10 * i, 105.0 + 10 * i, 1000.0)
        for i, d in enumerate(days)
    ]


def toy_handler(bars: list[Bar] | None = None, symbols: tuple[str, ...] = ("AAA",)):
    """A HistoricDataHandler over TOY_DAYS."""
    bars = toy_bars() if bars is None else bars
    return HistoricDataHandler(bars, TOY_DAYS, list(symbols), TOY_DAYS[0], TOY_DAYS[-1])


# ----- Correctness (Phase 3) datasets ------------------------------------------------------


@pytest.fixture(
    params=["random_walk_with_gaps", "lists_after_start", "gap_after_signal", "real_in_sample"]
)
def dataset(request):
    """Every correctness test runs on each synthetic edge case and, if present, real data."""
    from tests.engine_testkit import real_dataset, synthetic_datasets

    if request.param == "real_in_sample":
        return real_dataset()  # skips when data/clean/ is missing
    return synthetic_datasets()[request.param]


@pytest.fixture(params=["clean_universe", "messy_universe", "real_universe"])
def universe(request):
    """Phase 5 multi-stock tests run on a tidy and a messy synthetic universe, and real data."""
    from tests.engine_testkit import real_universe, synthetic_universes

    if request.param == "real_universe":
        return real_universe()  # skips when data/clean/ is missing
    return synthetic_universes()[request.param]
