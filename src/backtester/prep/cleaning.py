"""Data quality checks.

Policy, in one line each:
- Rows that cannot be prices (missing close, zero or negative OHLC) are DROPPED: they are
  unusable, and treating them as missing is safer than guessing a value.
- Rows on dates that are not NSE trading days are DROPPED (stray rows from the data vendor).
- Everything else that merely looks odd (big jumps, one-day spikes, high/low inconsistent with
  open/close, zero volume) is FLAGGED for manual review and left unchanged. Real markets do
  produce 40% days, so deleting them automatically would bias results.
- Missing days are REPORTED, never filled here. How to treat gaps is a strategy/engine decision
  (eligibility filter, exit-at-last-price rule), not a cleaning one.

Every action is written to one issues table so the cleaning is auditable.
"""

import pandas as pd

ISSUE_COLUMNS = ["symbol", "date", "check", "action", "detail"]
OHLC = ["open", "high", "low", "close"]


def _issues(df: pd.DataFrame, check: str, action: str, detail: pd.Series | str) -> pd.DataFrame:
    out = pd.DataFrame(
        {"symbol": df["symbol"].to_numpy(), "date": df["date"].to_numpy(), "check": check}
    )
    out["action"] = action
    out["detail"] = detail.to_numpy() if isinstance(detail, pd.Series) else detail
    return out[ISSUE_COLUMNS]


def drop_invalid_prices(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop rows with a missing close or any zero/negative open, high, low or close."""
    no_close = prices["close"].isna()
    non_positive = (prices[OHLC] <= 0).any(axis=1)
    bad = no_close | non_positive
    detail = pd.Series("missing close", index=prices.index).where(no_close, "price <= 0")
    issues = _issues(prices[bad], "invalid_price", "dropped", detail[bad])
    return prices[~bad].reset_index(drop=True), issues


def drop_off_calendar(
    prices: pd.DataFrame, calendar: pd.DatetimeIndex
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop rows whose date is not a trading day in ``calendar``."""
    off = ~prices["date"].isin(calendar)
    issues = _issues(prices[off], "off_calendar", "dropped", "date is not an NSE trading day")
    return prices[~off].reset_index(drop=True), issues


def flag_jumps(prices: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Flag close-to-close moves larger than ``threshold`` (0.40 = 40%) in either direction.

    Returns are measured between consecutive available bars of the same symbol.
    """
    ret = prices.groupby("symbol")["close"].pct_change()
    hit = ret.abs() > threshold
    return _issues(prices[hit], "jump", "flagged", ret[hit].map(lambda r: f"return {r:+.1%}"))


def flag_spikes(prices: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Flag one-day spikes: a move bigger than ``threshold`` that reverses the next day.

    Example: 100 -> 160 -> 101. A genuine price rarely does that; a bad tick often does.
    """
    g = prices.groupby("symbol")["close"]
    ret_in = g.pct_change()
    ret_out = g.pct_change().groupby(prices["symbol"]).shift(-1)
    hit = (
        (ret_in.abs() > threshold)
        & (ret_out.abs() > threshold)
        & (ret_in.mul(ret_out) < 0)  # opposite directions
    )
    detail = [f"in {a:+.1%}, out {b:+.1%}" for a, b in zip(ret_in[hit], ret_out[hit], strict=True)]
    return _issues(prices[hit], "spike", "flagged", pd.Series(detail, dtype=object))


def flag_ohlc_inconsistent(prices: pd.DataFrame, tolerance: float = 1e-6) -> pd.DataFrame:
    """Flag bars where high < max(open, close) or low > min(open, close).

    A small relative tolerance absorbs floating-point noise from price adjustment.
    """
    top = prices[["open", "close"]].max(axis=1)
    bottom = prices[["open", "close"]].min(axis=1)
    bad = (prices["high"] < top * (1 - tolerance)) | (prices["low"] > bottom * (1 + tolerance))
    return _issues(prices[bad], "ohlc_inconsistent", "flagged", "high/low outside open/close")


def flag_zero_volume(prices: pd.DataFrame) -> pd.DataFrame:
    """Flag bars with zero volume (for Nifty 100 stocks this usually means a stale vendor row)."""
    bad = prices["volume"].fillna(0) <= 0
    return _issues(prices[bad], "zero_volume", "flagged", "volume is 0")


def find_missing_days(prices: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """List trading days with no bar, for each symbol, between its first and last bar.

    Days before a stock's first bar (not yet listed) are not counted as missing.
    """
    frames = []
    for symbol, dates in prices.groupby("symbol")["date"]:
        span = calendar[(calendar >= dates.min()) & (calendar <= dates.max())]
        gaps = span.difference(pd.DatetimeIndex(dates))
        if len(gaps):
            frames.append(
                pd.DataFrame(
                    {"symbol": symbol, "date": gaps, "check": "missing_day", "action": "reported"}
                ).assign(detail="no bar on a trading day")
            )
    if not frames:
        return pd.DataFrame(columns=ISSUE_COLUMNS)
    return pd.concat(frames, ignore_index=True)[ISSUE_COLUMNS]


def clean_prices(
    prices: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    jump_threshold: float,
    spike_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every check in order and return (cleaned prices, issues table).

    The calendar must be built from the invalid-price-free data before this is called.
    """
    prices = prices.sort_values(["symbol", "date"]).reset_index(drop=True)
    prices, dropped_invalid = drop_invalid_prices(prices)
    prices, dropped_off = drop_off_calendar(prices, calendar)
    flags = [
        flag_jumps(prices, jump_threshold),
        flag_spikes(prices, spike_threshold),
        flag_ohlc_inconsistent(prices),
        flag_zero_volume(prices),
        find_missing_days(prices, calendar),
    ]
    parts = [p for p in [dropped_invalid, dropped_off, *flags] if not p.empty]
    issues = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=ISSUE_COLUMNS)
    return prices, issues.sort_values(["symbol", "date", "check"]).reset_index(drop=True)


def summarize_issues(issues: pd.DataFrame) -> pd.DataFrame:
    """Count issues per check and action, for a quick printout."""
    if issues.empty:
        return pd.DataFrame(columns=["check", "action", "rows", "symbols"])
    return (
        issues.groupby(["check", "action"])
        .agg(rows=("symbol", "size"), symbols=("symbol", "nunique"))
        .reset_index()
    )
