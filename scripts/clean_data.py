"""Clean the raw data, build the trading calendar and write a data quality report.

Usage (from the repo root):
    uv run python scripts/clean_data.py

Reads data/raw/, writes data/clean/ and reports/data_quality.csv. Safe to rerun: it never
downloads anything and never changes the raw files.
"""

import argparse
import sys

import pandas as pd

from backtester.config import load_config, repo_path
from backtester.prep.calendar import build_trading_calendar, compare_with_index
from backtester.prep.cleaning import (
    clean_prices,
    drop_invalid_prices,
    summarize_issues,
)
from backtester.prep.store import load_prices, save_prices


def main() -> int:
    """Parse the command line, run, and return the exit code (0 = success)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/data.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = {k: repo_path(v) for k, v in cfg["paths"].items()}
    cc = cfg["cleaning"]

    raw = load_prices(paths["raw_prices"])
    raw_index = load_prices(paths["raw_index"])

    # The calendar is built from rows that are at least valid prices.
    valid, _ = drop_invalid_prices(raw)
    calendar = build_trading_calendar(valid, cc["calendar_min_fraction"])
    print(
        f"Trading calendar: {len(calendar):,} days, {calendar.min():%Y-%m-%d} "
        f"to {calendar.max():%Y-%m-%d}"
    )

    diff = compare_with_index(calendar, pd.DatetimeIndex(raw_index["date"].unique()))
    print(f"Days in calendar but not in index data: {len(diff['only_in_calendar'])}")
    print(f"Days in index data but not in calendar: {len(diff['only_in_index'])}")

    clean, issues = clean_prices(raw, calendar, cc["jump_threshold"], cc["spike_threshold"])
    clean_index, index_issues = clean_prices(
        raw_index, calendar, cc["jump_threshold"], cc["spike_threshold"]
    )
    issues = pd.concat([issues, index_issues], ignore_index=True)

    save_prices(clean, paths["clean_prices"])
    save_prices(clean_index, paths["clean_index"])
    paths["calendar"].parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": calendar}).to_parquet(paths["calendar"], index=False)
    paths["quality_report"].parent.mkdir(parents=True, exist_ok=True)
    issues.to_csv(paths["quality_report"], index=False)

    print(f"\nRows: {len(raw):,} raw -> {len(clean):,} clean")
    summary = summarize_issues(issues)
    print("No issues found." if summary.empty else summary.to_string(index=False))
    print(f"\nFull list: {paths['quality_report']}  (review the 'flagged' rows by hand)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
