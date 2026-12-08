"""Tests for reshaping yfinance output, the download wrapper (mocked) and Parquet storage."""

from pathlib import Path

import pandas as pd
import pytest

from backtester.prep import download
from backtester.prep.constituents import load_constituents, to_yahoo_tickers
from backtester.prep.store import load_prices, save_prices


def _fake_yf_frame(tickers: list[str], dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Mimic yf.download(..., group_by='ticker'): (ticker, field) columns, date index."""
    fields = ["Open", "High", "Low", "Close", "Volume"]
    cols = pd.MultiIndex.from_product([tickers, fields])
    df = pd.DataFrame(1.0, index=dates, columns=cols)
    df.index.name = "Date"
    return df


def test_to_long_format_shapes_and_strips_suffix():
    dates = pd.bdate_range("2010-01-01", periods=3)
    raw = _fake_yf_frame(["AAA.NS", "BBB.NS"], dates)
    raw.loc[dates[0], ("BBB.NS", slice(None))] = float("nan")  # BBB not trading on day 1
    long = download.to_long_format(raw, suffix=".NS")
    assert list(long.columns) == download.LONG_COLUMNS
    assert sorted(long["symbol"].unique()) == ["AAA", "BBB"]
    assert len(long) == 5  # the all-NaN padding row is dropped


def test_download_prices_uses_exclusive_end_and_reports_failures(monkeypatch):
    import yfinance

    calls = []

    def fake_download(tickers, **kwargs):
        calls.append(kwargs)
        present = [t for t in tickers if t != "GONE.NS"]
        return _fake_yf_frame(present, pd.bdate_range("2026-11-25", "2026-11-30"))

    monkeypatch.setattr(yfinance, "download", fake_download)
    prices, failed = download.download_prices(
        ["AAA.NS", "GONE.NS"], "2008-01-01", "2026-11-30", pause_seconds=0
    )
    assert calls[0]["end"] == "2026-12-01"  # end date is inclusive for us, exclusive for Yahoo
    assert calls[0]["auto_adjust"] is True
    assert calls[0]["repair"] is False
    assert failed == ["GONE.NS"]
    assert set(prices["symbol"]) == {"AAA"}


def test_parquet_round_trip(tmp_path: Path, clean_universe):
    path = tmp_path / "prices.parquet"
    save_prices(clean_universe, path)
    loaded = load_prices(path)
    pd.testing.assert_frame_equal(
        loaded,
        clean_universe.sort_values(["symbol", "date"]).reset_index(drop=True),
        check_dtype=False,
    )


def test_load_never_downloads_when_file_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="never download"):
        load_prices(tmp_path / "missing.parquet")


def test_load_constituents_and_tickers(tmp_path: Path):
    csv = tmp_path / "n100.csv"
    csv.write_text(
        "Company Name,Industry,Symbol,Series,ISIN Code\n"
        "Reliance Industries Ltd.,Oil Gas,RELIANCE ,EQ,INE002A01018\n"
        "Mahindra & Mahindra Ltd.,Automobile,M&M,EQ,INE101A01026\n"
    )
    df = load_constituents(csv)
    assert to_yahoo_tickers(df["Symbol"].tolist()) == ["RELIANCE.NS", "M&M.NS"]


def test_load_constituents_rejects_duplicates(tmp_path: Path):
    csv = tmp_path / "n100.csv"
    csv.write_text("Symbol\nAAA\nAAA\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_constituents(csv)
