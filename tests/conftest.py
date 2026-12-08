"""Shared synthetic data for the data-prep tests. No network, no real prices."""

import numpy as np
import pandas as pd
import pytest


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
