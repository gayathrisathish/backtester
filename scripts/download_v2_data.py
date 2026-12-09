"""Phase 9: download prices ONCE for past Nifty 100 members that are not in today's list.

Usage (from the repo root, on your Mac, after the Phase 1 download):
    uv run python scripts/download_v2_data.py            # refuses to overwrite existing data
    uv run python scripts/download_v2_data.py --force    # re-download the extra stocks

It reads the point-in-time membership file (data/constituents/pit/), finds every stock that
was in the Nifty 100 at some point since 2015 but is not in the v1 download, and downloads
those with exactly the Phase 1 settings (same dates, adjusted prices, no repair). They go to
a SEPARATE file (paths.raw_prices_v2_extra), so the v1 files stay byte-for-byte unchanged.

Stocks Yahoo has no data for (mostly companies that merged or delisted) are listed in the
metadata file and printed at the end. That is expected and reported, not hidden: those stocks
are the survivorship bias v2 cannot remove.
"""

import argparse
import json
import sys
from datetime import UTC, datetime

import pandas as pd
import yfinance as yf

from backtester.config import load_config, repo_path
from backtester.membership import Membership
from backtester.prep.constituents import to_yahoo_tickers
from backtester.prep.download import download_prices
from backtester.prep.store import load_prices, save_prices
from backtester.survivorship import extra_symbols


def main() -> int:
    """Parse the command line, run, and return the exit code (0 = success)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/data.yaml")
    parser.add_argument("--force", action="store_true", help="overwrite existing v2 raw data")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = {k: repo_path(v) for k, v in cfg["paths"].items()}
    dl = cfg["download"]
    suffix = cfg["universe"]["yahoo_suffix"]

    out = paths["raw_prices_v2_extra"]
    if out.exists() and not args.force:
        print(f"{out} already exists. Use --force to re-download.")
        return 1

    membership = Membership.from_csv(repo_path(cfg["universe"]["pit_membership_csv"]))
    v1_symbols = set(load_prices(paths["raw_prices"])["symbol"].unique())
    extra = extra_symbols(membership, v1_symbols)
    print(
        f"{len(membership.symbols)} stocks were Nifty 100 members since "
        f"{membership.coverage_start}; {len(extra)} are not in the v1 download."
    )

    prices, failed = download_prices(
        to_yahoo_tickers(extra, suffix),
        start=dl["start"],
        end_inclusive=dl["end"],
        auto_adjust=dl["auto_adjust"],
        batch_size=dl["batch_size"],
        pause_seconds=dl["pause_seconds"],
        suffix=suffix,
    )
    save_prices(prices, out)
    print(f"Saved {len(prices):,} rows for {prices['symbol'].nunique()} stocks -> {out}")

    meta = {
        "downloaded_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "yfinance_version": yf.__version__,
        "pandas_version": pd.__version__,
        "membership_file": cfg["universe"]["pit_membership_csv"],
        "requested": extra,
        "failed_tickers": failed,
    }
    paths["download_meta_v2"].write_text(json.dumps(meta, indent=2))

    if failed:
        print(f"\nNo Yahoo data for {len(failed)} ex-members (expected for merged/delisted):")
        print("  " + ", ".join(failed))
    print("Done. Next: uv run python scripts/clean_v2_data.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
