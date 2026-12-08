"""Tests for building the NSE trading calendar from data."""

import pandas as pd

from backtester.prep.calendar import (
    build_trading_calendar,
    compare_with_index,
    month_end_dates,
)


def test_calendar_matches_days_everyone_traded(clean_universe, weekdays):
    cal = build_trading_calendar(clean_universe)
    assert cal.equals(weekdays)


def test_single_stray_row_on_a_holiday_is_excluded(clean_universe, weekdays):
    # One stock has a row on a Sunday; the other three do not, so it is not a trading day.
    stray = clean_universe.iloc[[0]].assign(date=pd.Timestamp("2009-06-07"))
    cal = build_trading_calendar(pd.concat([clean_universe, stray]))
    assert pd.Timestamp("2009-06-07") not in cal
    assert cal.equals(weekdays)


def test_weekend_session_kept_when_most_stocks_traded(clean_universe):
    # A Muhurat-style Sunday session: every listed stock has a bar, so it IS a trading day.
    sunday = pd.Timestamp("2009-10-18")
    extra = clean_universe[clean_universe["date"] == "2009-10-16"].assign(date=sunday)
    cal = build_trading_calendar(pd.concat([clean_universe, extra]))
    assert sunday in cal


def test_not_yet_listed_stocks_do_not_count_against_a_day(clean_universe, weekdays):
    # In 2009 only 3 stocks are listed; NEW must not drag the fraction down.
    cal = build_trading_calendar(clean_universe, min_fraction=1.0)
    assert cal.equals(weekdays)


def test_day_most_stocks_missed_is_dropped(clean_universe):
    day = pd.Timestamp("2009-03-10")
    # Only AAA keeps its bar: 1 of 3 listed stocks < 50%.
    thinned = clean_universe[
        ~((clean_universe["date"] == day) & (clean_universe["symbol"] != "AAA"))
    ]
    assert day not in build_trading_calendar(thinned, min_fraction=0.5)


def test_compare_with_index_reports_both_directions():
    cal = pd.DatetimeIndex(["2010-01-04", "2010-01-05", "2010-01-06"])
    idx = pd.DatetimeIndex(["2010-01-04", "2010-01-06", "2010-01-07"])
    diff = compare_with_index(cal, idx)
    assert list(diff["only_in_calendar"]) == [pd.Timestamp("2010-01-05")]
    # 2010-01-07 is outside the overlapping range, so it is not reported.
    assert len(diff["only_in_index"]) == 0


def test_month_end_dates_are_last_trading_days(weekdays):
    ends = month_end_dates(weekdays)
    assert len(ends) == 24
    assert ends[0] == pd.Timestamp("2009-01-30")  # 31 Jan 2009 was a Saturday
    assert ends[-1] == pd.Timestamp("2010-12-31")
