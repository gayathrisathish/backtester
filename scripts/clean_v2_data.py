"""Phase 9: clean the ex-members' prices and build the v2 price file.

Usage (from the repo root, after scripts/download_v2_data.py):
    uv run python scripts/clean_v2_data.py

The extra stocks go through the SAME checks as Phase 1, with the SAME thresholds. They are
also checked against the EXISTING trading calendar, which is not rebuilt. So v1 and v2
trade on identical days, and no v1 file changes (the freeze record fingerprints them).

Writes:
- paths.clean_prices_v2: the v1 clean prices, copied unchanged, plus the cleaned extra stocks
- paths.quality_report_v2: every row of the extra stocks that was dropped or flagged
- <clean_prices_v2>.meta.json: the SHA-256 of the v1 file it was built from, so later runs
  can check the v1 part is still the data the frozen out-of-sample run used
"""

import argparse
import json
import sys

import pandas as pd

from backtester.config import load_config, repo_path
from backtester.membership import Membership
from backtester.prep.cleaning import clean_prices, summarize_issues
from backtester.prep.store import load_prices, save_prices
from backtester.reporting import file_sha256


def main() -> int:
    """Parse the command line, run, and return the exit code (0 = success)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/data.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = {k: repo_path(v) for k, v in cfg["paths"].items()}
    cc = cfg["cleaning"]

    if not paths["calendar"].exists():
        print(f"{paths['calendar']} not found. Run scripts/clean_data.py (Phase 1) first.")
        return 1
    calendar = pd.DatetimeIndex(pd.read_parquet(paths["calendar"])["date"])
    v1 = load_prices(paths["clean_prices"])
    extra_raw = load_prices(paths["raw_prices_v2_extra"])

    overlap = set(extra_raw["symbol"]) & set(v1["symbol"])
    if overlap:
        print(f"These symbols are in both the v1 and the extra file: {sorted(overlap)}")
        return 1

    extra, issues = clean_prices(extra_raw, calendar, cc["jump_threshold"], cc["spike_threshold"])
    combined = pd.concat([v1, extra], ignore_index=True).sort_values(["symbol", "date"])
    save_prices(combined, paths["clean_prices_v2"])
    meta_path = paths["clean_prices_v2"].with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps(
            {
                "built_from_v1_clean_prices_sha256": file_sha256(paths["clean_prices"]),
                "extra_symbols": sorted(extra["symbol"].unique()),
            },
            indent=2,
        )
    )
    paths["quality_report_v2"].parent.mkdir(parents=True, exist_ok=True)
    issues.to_csv(paths["quality_report_v2"], index=False)

    membership = Membership.from_csv(repo_path(cfg["universe"]["pit_membership_csv"]))
    have = set(combined["symbol"].unique())
    missing = [s for s in membership.symbols if s not in have]

    print(f"Extra stocks: {len(extra_raw):,} raw rows -> {len(extra):,} clean rows, "
          f"{extra['symbol'].nunique()} stocks")  # fmt: skip
    summary = summarize_issues(issues)
    print("No issues found." if summary.empty else summary.to_string(index=False))
    print(f"\nv2 price file: {combined['symbol'].nunique()} stocks -> {paths['clean_prices_v2']}")
    print(
        f"Ever-members with no price data at all ({len(missing)}): {', '.join(missing) or 'none'}"
    )
    print(f"Review the flagged rows in {paths['quality_report_v2']}.")
    print("Next: uv run python scripts/run_survivorship.py --window in-sample")
    return 0


if __name__ == "__main__":
    sys.exit(main())
