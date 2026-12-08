"""The v1 universe: the CURRENT Nifty 100 constituent list from niftyindices.com.

Using today's list for a backtest that starts in 2010 introduces survivorship bias (stocks that
were dropped from the index or delisted are missing). That is accepted for v1 and measured in v2.
"""

import urllib.request
from pathlib import Path

import pandas as pd

# niftyindices.com rejects requests without a browser-like User-Agent.
_HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}


def fetch_constituents_csv(url: str, dest: Path, timeout: float = 30.0) -> Path:
    """Download the official constituent CSV and save it unchanged to ``dest``."""
    request = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        content = response.read()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
    return dest


def load_constituents(path: Path) -> pd.DataFrame:
    """Read the constituent CSV and check it looks like the niftyindices format.

    Expected columns: Company Name, Industry, Symbol, Series, ISIN Code.
    Returns the frame with whitespace stripped from column names and symbols.
    """
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    if "Symbol" not in df.columns:
        raise ValueError(f"{path} has no 'Symbol' column; columns are {list(df.columns)}")
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    if df["Symbol"].duplicated().any():
        dupes = df.loc[df["Symbol"].duplicated(), "Symbol"].tolist()
        raise ValueError(f"duplicate symbols in constituent list: {dupes}")
    return df


def to_yahoo_tickers(symbols: list[str], suffix: str = ".NS") -> list[str]:
    """Map NSE symbols to Yahoo Finance tickers (RELIANCE -> RELIANCE.NS)."""
    return [f"{s}{suffix}" for s in symbols]
