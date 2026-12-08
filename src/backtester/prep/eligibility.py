"""Count how many stocks would be eligible for the momentum strategy over time.

Used in Phase 1 only to sanity-check the start date (we want roughly 40+ eligible stocks so that
picking a top 10 is meaningful). The strategy's own eligibility filter comes in Phase 6.
"""

import pandas as pd


def eligible_counts(
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    dates: pd.DatetimeIndex,
    lookback_months: int = 12,
    max_missing_days: int = 0,
) -> pd.Series:
    """Number of eligible stocks on each date in ``dates``.

    A stock is eligible on date d if:
    1. it has a bar on d (it is trading now),
    2. its first bar is on or before d minus ``lookback_months`` (full lookback history), and
    3. it is missing at most ``max_missing_days`` trading days inside that lookback window.

    Only data up to d is used for d, so there is no look-ahead.
    """
    present = (
        prices.assign(v=True)
        .pivot_table(index="date", columns="symbol", values="v", aggfunc="any")
        .reindex(calendar)
        .fillna(False)
        .astype(bool)
    )
    first_bar = prices.groupby("symbol")["date"].min().reindex(present.columns)
    # Cumulative count of bars per stock, so any window's count is a subtraction.
    cum = present.cumsum()

    counts = {}
    for d in dates:
        if d not in present.index:
            counts[d] = 0
            continue
        start = d - pd.DateOffset(months=lookback_months)
        window = calendar[(calendar > start) & (calendar <= d)]
        before = calendar[calendar <= start]
        bars_in_window = cum.loc[d] - (cum.loc[before[-1]] if len(before) else 0)
        missing = len(window) - bars_in_window
        ok = present.loc[d] & (first_bar <= start) & (missing <= max_missing_days)
        counts[d] = int(ok.sum())
    return pd.Series(counts, name="eligible", dtype=int).rename_axis("date")
