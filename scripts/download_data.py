"""Download the Phase 1 data ONCE: Nifty 100 constituents, stock prices and the index.

Usage (from the repo root):
    uv run python scripts/download_data.py            # refuses to overwrite existing data
    uv run python scripts/download_data.py --force    # re-download everything

The raw files are a frozen snapshot. Re-downloading later can change history (Yahoo revises
adjusted prices after each dividend), so overwriting needs --force.
"""

import argparse
import json
import sys
from datetime import UTC, datetime

import pandas as pd
import yfinance as yf

from backtester.config import load_config, repo_path
from backtester.prep.constituents import (
    fetch_constituents_csv,
    load_constituents,
    to_yahoo_tickers,
)
from backtester.prep.download import download_prices
from backtester.prep.store import save_prices


def main() -> int:
    """Parse the command line, run, and return the exit code (0 = success)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/data.yaml")
    parser.add_argument("--force", action="store_true", help="overwrite existing raw data")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = {k: repo_path(v) for k, v in cfg["paths"].items()}
    dl = cfg["download"]
    suffix = cfg["universe"]["yahoo_suffix"]

    if paths["raw_prices"].exists() and not args.force:
        print(f"{paths['raw_prices']} already exists. Use --force to re-download.")
        return 1

    # 1. Constituents. If niftyindices blocks the script, download the CSV in a browser from
    #    the URL in config/data.yaml and save it to the constituents_csv path, then rerun.
    csv_path = repo_path(cfg["universe"]["constituents_csv"])
    if not csv_path.exists() or args.force:
        print(f"Fetching constituent list -> {csv_path}")
        fetch_constituents_csv(cfg["universe"]["constituents_url"], csv_path)
    constituents = load_constituents(csv_path)
    symbols = constituents["Symbol"].tolist()
    print(f"{len(symbols)} constituents loaded")

    # 2. Stock prices.
    print("Downloading stock prices")
    prices, failed = download_prices(
        to_yahoo_tickers(symbols, suffix),
        start=dl["start"],
        end_inclusive=dl["end"],
        auto_adjust=dl["auto_adjust"],
        batch_size=dl["batch_size"],
        pause_seconds=dl["pause_seconds"],
        suffix=suffix,
    )
    save_prices(prices, paths["raw_prices"])
    print(f"Saved {len(prices):,} rows for {prices['symbol'].nunique()} stocks")

    # 3. Benchmark index (no suffix to strip; symbol is stored as the Yahoo ticker).
    print("Downloading Nifty 100 index")
    index, index_failed = download_prices(
        [cfg["benchmark"]["index_ticker"]],
        start=dl["start"],
        end_inclusive=dl["end"],
        auto_adjust=dl["auto_adjust"],
        suffix="",
    )
    save_prices(index, paths["raw_index"])
    print(f"Saved {len(index):,} index rows")

    # 4. Metadata, so we always know when and how the snapshot was taken.
    meta = {
        "downloaded_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "yfinance_version": yf.__version__,
        "pandas_version": pd.__version__,
        "config": cfg,
        "n_constituents": len(symbols),
        "failed_tickers": failed + index_failed,
    }
    paths["download_meta"].write_text(json.dumps(meta, indent=2))

    if failed or index_failed:
        print(f"WARNING: no data for {failed + index_failed}. Check the symbols on Yahoo.")
    print("Done. Next: uv run python scripts/clean_data.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
