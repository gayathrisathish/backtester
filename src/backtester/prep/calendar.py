"""Build the NSE trading calendar from the downloaded data itself.

Why from the data and not weekdays minus a holiday list: NSE's holiday list changes every year,
and NSE sometimes trades on weekends (Diwali Muhurat sessions, the Saturday Budget session on
1 Feb 2025). The data already records which days really traded.
"""

import pandas as pd


def build_trading_calendar(prices: pd.DataFrame, min_fraction: float = 0.5) -> pd.DatetimeIndex:
    """Return the sorted dates on which the market traded.

    A date counts if at least ``min_fraction`` of the stocks *listed at that time* (between
    their own first and last bar) have a bar on it. Comparing to listed stocks, not all 100,
    matters early on, when many of today's constituents did not exist yet. A single ticker's
    stray row on a holiday is filtered out by this vote.
    """
    if not 0 < min_fraction <= 1:
        raise ValueError("min_fraction must be in (0, 1]")
    if prices.empty:
        return pd.DatetimeIndex([], name="date")

    dates = pd.DatetimeIndex(sorted(prices["date"].unique()), name="date")
    with_bar = prices.groupby("date")["symbol"].nunique().reindex(dates, fill_value=0)

    spans = prices.groupby("symbol")["date"].agg(["min", "max"])
    # Count listed stocks per date: +1 on each first date, -1 the day after each last date.
    starts = spans["min"].value_counts().reindex(dates, fill_value=0)
    ends = spans["max"].value_counts().reindex(dates, fill_value=0)
    listed = starts.cumsum() - ends.cumsum().shift(1, fill_value=0)

    keep = with_bar >= min_fraction * listed
    return pd.DatetimeIndex(dates[keep.to_numpy()], name="date")


def compare_with_index(
    calendar: pd.DatetimeIndex, index_dates: pd.DatetimeIndex
) -> dict[str, pd.DatetimeIndex]:
    """Cross-check the stock-built calendar against the Nifty 100 index's own dates.

    Disagreements are reported, not fixed: they usually point at a data problem in one source.
    The comparison only covers the overlapping date range.
    """
    if len(calendar) == 0 or len(index_dates) == 0:
        empty = pd.DatetimeIndex([], name="date")
        return {"only_in_calendar": empty, "only_in_index": empty}
    lo = max(calendar.min(), index_dates.min())
    hi = min(calendar.max(), index_dates.max())
    cal = calendar[(calendar >= lo) & (calendar <= hi)]
    idx = index_dates[(index_dates >= lo) & (index_dates <= hi)]
    return {
        "only_in_calendar": cal.difference(idx),
        "only_in_index": idx.difference(cal),
    }


def month_end_dates(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each calendar month (the momentum strategy's signal dates)."""
    s = pd.Series(calendar, index=calendar)
    return pd.DatetimeIndex(s.groupby(calendar.to_period("M")).max().to_numpy(), name="date")
