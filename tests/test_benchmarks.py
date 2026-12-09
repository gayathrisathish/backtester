"""Phase 7 benchmarks: the Nifty 100 index series and the equal-weight universe."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from backtester.benchmarks import equal_weight_benchmark, index_benchmark
from backtester.strategy import month_end_dates
from tests.engine_testkit import CAPITAL, SETTINGS
from tests.test_momentum import synthetic_universes

# ----- Nifty 100 index ----------------------------------------------------------------------


def index_frame(dates, closes):
    return pd.DataFrame({"date": pd.to_datetime(dates), "symbol": "^CNX100", "close": closes})


def test_index_is_rebased_to_capital_on_the_first_day():
    idx = index_frame(["2010-01-01", "2010-01-04", "2010-01-05"], [5000.0, 5100.0, 4950.0])
    out = index_benchmark(idx, pd.DatetimeIndex(idx["date"]), CAPITAL)
    assert out.iloc[0] == CAPITAL
    np.testing.assert_allclose(out.to_numpy(), CAPITAL * np.array([1.0, 1.02, 0.99]))
    assert out.name == "nifty100"


def test_missing_index_day_uses_the_previous_close_never_a_later_one():
    idx = index_frame(["2009-12-31", "2010-01-04", "2010-01-06"], [4000.0, 5000.0, 9999.0])
    days = pd.DatetimeIndex(["2010-01-01", "2010-01-04", "2010-01-05", "2010-01-06"])
    out = index_benchmark(idx, days, CAPITAL)
    # 1 Jan has no index row: last close before it (31 Dec) is the base. 5 Jan carries 4 Jan.
    np.testing.assert_allclose(out.to_numpy(), CAPITAL * np.array([1.0, 1.25, 1.25, 9999 / 4000]))


def test_index_with_no_close_before_the_start_is_an_error():
    idx = index_frame(["2010-01-05"], [5000.0])
    with pytest.raises(ValueError, match="no Nifty 100 close"):
        index_benchmark(idx, pd.DatetimeIndex(["2010-01-04", "2010-01-05"]), CAPITAL)


# ----- equal-weight universe ----------------------------------------------------------------


def run_ew(u, signal_dates, realism="frictionless"):
    return equal_weight_benchmark(
        u.prices, u.calendar, u.symbols, signal_dates, u.start, u.end, CAPITAL, SETTINGS[realism]
    )


@pytest.mark.parametrize("realism", ["frictionless", "realistic"])
def test_equal_weight_trades_only_after_the_given_signal_dates(realism):
    u = synthetic_universes()["messy"]
    signal_dates = [d for d in month_end_dates(u.calendar) if d >= date(2010, 1, 29)]
    pf = run_ew(u, signal_dates, realism)
    days = sorted(d for d in u.calendar if u.start <= d <= u.end)
    next_day = dict(zip(days, days[1:], strict=False))

    equity = pf.equity_frame()["total"]
    assert (equity[:"2010-01-29"] == CAPITAL).all()  # all cash until the first signal
    assert [r.date for r in pf.rebalances] == signal_dates
    assert min(f.date for f in pf.fills) == next_day[signal_dates[0]]
    assert all(f.date > signal_dates[0] for f in pf.fills)


def test_equal_weight_one_rebalance_matches_pandas():
    # Buy 1/N of every stock at the next open (frictionless), hold to the end:
    # final value = capital * mean(last close / fill open).
    u = synthetic_universes()["tidy"]
    signal = date(2010, 1, 29)
    pf = run_ew(u, [signal])
    px = u.prices.set_index(["date", "symbol"])
    fill_day = pd.Timestamp("2010-02-01")
    opens = px.xs(fill_day, level="date")["open"]
    last = px.xs(pd.Timestamp(u.end), level="date")["close"]
    expected = CAPITAL * (last / opens).mean()
    assert pf.equity_frame()["total"].iloc[-1] == pytest.approx(expected, rel=1e-9)
