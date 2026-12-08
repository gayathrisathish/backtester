"""Tests for the eligible-stock count used to confirm the start date."""

import pandas as pd

from backtester.prep.calendar import month_end_dates
from backtester.prep.eligibility import eligible_counts


def test_needs_full_lookback_history(clean_universe, weekdays):
    ends = month_end_dates(weekdays)
    counts = eligible_counts(clean_universe, weekdays, ends, lookback_months=12)
    # 2009: nobody has 12 months of history yet (data starts 2009-01-01).
    assert counts[:"2009-12-30"].eq(0).all()
    # Jan 2010 onward: AAA, BBB, CCC are eligible; NEW (listed 2010) never reaches 12 months.
    assert counts["2010-01-29":].eq(3).all()


def test_missing_days_in_lookback_can_disqualify(clean_universe, weekdays):
    gaps = pd.bdate_range("2010-03-01", "2010-03-05")  # 5 missing days for AAA
    df = clean_universe[~((clean_universe["symbol"] == "AAA") & clean_universe["date"].isin(gaps))]
    d = pd.DatetimeIndex([pd.Timestamp("2010-06-30")])
    assert eligible_counts(df, weekdays, d, max_missing_days=5).iloc[0] == 3
    assert eligible_counts(df, weekdays, d, max_missing_days=4).iloc[0] == 2


def test_stock_must_trade_on_the_date(clean_universe, weekdays):
    d = pd.Timestamp("2010-06-30")
    df = clean_universe[~((clean_universe["symbol"] == "BBB") & (clean_universe["date"] == d))]
    assert eligible_counts(df, weekdays, pd.DatetimeIndex([d]), max_missing_days=5).iloc[0] == 2


def test_no_look_ahead(clean_universe, weekdays):
    # Deleting everything after date d must not change the count on d.
    d = pd.Timestamp("2010-06-30")
    full = eligible_counts(clean_universe, weekdays, pd.DatetimeIndex([d]))
    cut = eligible_counts(
        clean_universe[clean_universe["date"] <= d], weekdays[weekdays <= d], pd.DatetimeIndex([d])
    )
    assert full.iloc[0] == cut.iloc[0]
