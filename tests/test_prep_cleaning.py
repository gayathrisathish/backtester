"""Tests for the data cleaning checks."""

import numpy as np
import pandas as pd

from backtester.prep.cleaning import (
    clean_prices,
    drop_invalid_prices,
    drop_off_calendar,
    find_missing_days,
    flag_jumps,
    flag_ohlc_inconsistent,
    flag_spikes,
    flag_zero_volume,
)


def _set(df, symbol, date, **values):
    df = df.copy()
    mask = (df["symbol"] == symbol) & (df["date"] == pd.Timestamp(date))
    assert mask.sum() == 1
    for col, val in values.items():
        df.loc[mask, col] = val
    return df


def test_clean_data_produces_no_issues(clean_universe, weekdays):
    clean, issues = clean_prices(clean_universe, weekdays, 0.4, 0.25)
    assert issues.empty
    assert len(clean) == len(clean_universe)


def test_zero_negative_and_missing_prices_are_dropped(clean_universe):
    df = _set(clean_universe, "AAA", "2009-02-02", close=0.0)
    df = _set(df, "BBB", "2009-02-03", low=-1.0)
    df = _set(df, "CCC", "2009-02-04", close=np.nan)
    clean, issues = drop_invalid_prices(df)
    assert len(clean) == len(df) - 3
    assert set(issues["symbol"]) == {"AAA", "BBB", "CCC"}
    assert (issues["action"] == "dropped").all()
    assert (clean[["open", "high", "low", "close"]] > 0).all().all()


def test_off_calendar_rows_are_dropped(clean_universe, weekdays):
    stray = clean_universe.iloc[[0]].assign(date=pd.Timestamp("2009-06-07"))
    clean, issues = drop_off_calendar(pd.concat([clean_universe, stray]), weekdays)
    assert len(clean) == len(clean_universe)
    assert issues["date"].tolist() == [pd.Timestamp("2009-06-07")]


def test_large_jump_is_flagged_not_removed(clean_universe):
    df = clean_universe.copy()
    # A permanent 50% drop from 2009-05-01 onward (a real crash, not a bad tick).
    mask = (df["symbol"] == "AAA") & (df["date"] >= "2009-05-01")
    df.loc[mask, ["open", "high", "low", "close"]] *= 0.5
    issues = flag_jumps(df, threshold=0.4)
    assert len(issues) == 1
    assert issues.iloc[0]["date"] == pd.Timestamp("2009-05-01")
    assert issues.iloc[0]["action"] == "flagged"
    assert flag_spikes(df, threshold=0.25).empty  # it did not reverse, so it is not a spike


def test_move_below_threshold_is_not_flagged(clean_universe):
    df = clean_universe.copy()
    mask = (df["symbol"] == "AAA") & (df["date"] >= "2009-05-01")
    df.loc[mask, "close"] *= 0.7  # 30% drop
    assert flag_jumps(df, threshold=0.4).empty


def test_one_day_spike_is_flagged(clean_universe):
    row = clean_universe[
        (clean_universe["symbol"] == "BBB") & (clean_universe["date"] == "2009-07-15")
    ]
    df = _set(clean_universe, "BBB", "2009-07-15", close=float(row["close"].iloc[0]) * 1.6)
    spikes = flag_spikes(df, threshold=0.25)
    assert spikes["date"].tolist() == [pd.Timestamp("2009-07-15")]
    assert spikes["symbol"].tolist() == ["BBB"]


def test_ohlc_inconsistency_is_flagged(clean_universe):
    row = clean_universe[
        (clean_universe["symbol"] == "CCC") & (clean_universe["date"] == "2009-08-03")
    ]
    df = _set(clean_universe, "CCC", "2009-08-03", high=float(row["close"].iloc[0]) * 0.9)
    issues = flag_ohlc_inconsistent(df)
    assert issues["symbol"].tolist() == ["CCC"]


def test_zero_volume_is_flagged(clean_universe):
    df = _set(clean_universe, "AAA", "2009-09-01", volume=0.0)
    assert flag_zero_volume(df)["date"].tolist() == [pd.Timestamp("2009-09-01")]


def test_missing_days_reported_only_inside_a_stocks_life(clean_universe, weekdays):
    gap = pd.Timestamp("2010-03-03")
    df = clean_universe[~((clean_universe["symbol"] == "NEW") & (clean_universe["date"] == gap))]
    missing = find_missing_days(df, weekdays)
    # NEW was not listed in 2009, so those days are NOT missing; only the real gap is.
    assert missing["symbol"].tolist() == ["NEW"]
    assert missing["date"].tolist() == [gap]
    assert (missing["action"] == "reported").all()


def test_missing_days_are_not_filled(clean_universe, weekdays):
    gap = pd.Timestamp("2010-03-03")
    df = clean_universe[~((clean_universe["symbol"] == "AAA") & (clean_universe["date"] == gap))]
    clean, issues = clean_prices(df, weekdays, 0.4, 0.25)
    assert not ((clean["symbol"] == "AAA") & (clean["date"] == gap)).any()
    assert (issues["check"] == "missing_day").sum() == 1


def test_flags_never_change_prices(clean_universe, weekdays):
    df = _set(clean_universe, "AAA", "2009-09-01", volume=0.0)
    clean, issues = clean_prices(df, weekdays, 0.4, 0.25)
    pd.testing.assert_frame_equal(
        clean.reset_index(drop=True),
        df.sort_values(["symbol", "date"]).reset_index(drop=True),
    )
    assert issues["check"].tolist() == ["zero_volume"]
