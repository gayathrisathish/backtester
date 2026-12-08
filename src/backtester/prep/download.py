"""Download daily OHLCV from Yahoo Finance (via yfinance) and reshape it to long format.

This is the ONLY module that touches the network. It is run once by scripts/download_data.py;
backtests read the saved Parquet files and never call it.
"""

import time

import pandas as pd

PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]
LONG_COLUMNS = ["date", "symbol", *PRICE_COLUMNS]


def to_long_format(raw: pd.DataFrame, suffix: str = ".NS") -> pd.DataFrame:
    """Turn yfinance's wide output into one row per (date, symbol).

    ``raw`` is what ``yf.download(..., group_by="ticker")`` returns: a date index and
    (ticker, field) column pairs. Long format is easier to clean, filter and store in one file.
    The Yahoo suffix is stripped so symbols match the NSE constituent list.
    """
    if raw.empty:
        return pd.DataFrame(columns=LONG_COLUMNS)
    if not isinstance(raw.columns, pd.MultiIndex):
        raise ValueError("expected (ticker, field) MultiIndex columns from yf.download")

    frames = []
    for ticker in raw.columns.get_level_values(0).unique():
        part = raw[ticker].copy()
        part.columns = [str(c).lower() for c in part.columns]
        missing = [c for c in PRICE_COLUMNS if c not in part.columns]
        if missing:
            raise ValueError(f"{ticker}: missing columns {missing}")
        part = part[PRICE_COLUMNS].dropna(how="all")  # yfinance pads absent dates with NaN
        part.index.name = "date"
        part = part.reset_index()
        part["symbol"] = ticker.removesuffix(suffix) if suffix else ticker
        frames.append(part)

    long = pd.concat(frames, ignore_index=True)[LONG_COLUMNS]
    long["date"] = pd.to_datetime(long["date"]).dt.tz_localize(None).dt.normalize()
    long["symbol"] = long["symbol"].astype(str)
    return long.sort_values(["symbol", "date"]).reset_index(drop=True)


def download_prices(
    tickers: list[str],
    start: str,
    end_inclusive: str,
    auto_adjust: bool = True,
    batch_size: int = 20,
    pause_seconds: float = 2.0,
    suffix: str = ".NS",
) -> tuple[pd.DataFrame, list[str]]:
    """Download daily bars for ``tickers`` in batches.

    Returns (long-format prices, tickers that came back empty). ``repair`` is left off on
    purpose: we want to see yfinance's raw problems in our own cleaning report rather than
    have them silently patched.
    """
    import yfinance as yf  # imported here so the rest of the package never depends on it

    end_exclusive = (pd.Timestamp(end_inclusive) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    frames: list[pd.DataFrame] = []
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        print(f"  downloading {i + 1}-{i + len(batch)} of {len(tickers)}")
        raw = yf.download(
            batch,
            start=start,
            end=end_exclusive,
            interval="1d",
            auto_adjust=auto_adjust,
            actions=False,
            repair=False,
            group_by="ticker",
            threads=True,
            progress=False,
            multi_level_index=True,
        )
        if raw is not None and not raw.empty:
            frames.append(to_long_format(raw, suffix=suffix))
        if i + batch_size < len(tickers):
            time.sleep(pause_seconds)

    prices = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=LONG_COLUMNS)
    got = set(prices["symbol"])
    failed = [t for t in tickers if (t.removesuffix(suffix) if suffix else t) not in got]
    return prices, failed
