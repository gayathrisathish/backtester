"""Plot how many stocks are eligible for momentum on each month-end (2009-2018 only).

Usage (from the repo root):
    uv run python scripts/plot_eligibility.py

Writes reports/eligible_stocks.png and reports/eligible_stocks.csv. The plot stops at the end
of the in-sample period so the out-of-sample years stay unseen.
"""

import argparse
import sys

import matplotlib

matplotlib.use("Agg")  # write to file, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from backtester.config import load_config, repo_path
from backtester.prep.calendar import month_end_dates
from backtester.prep.eligibility import eligible_counts
from backtester.prep.store import load_prices


def main() -> int:
    """Parse the command line, run, and return the exit code (0 = success)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/data.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = {k: repo_path(v) for k, v in cfg["paths"].items()}
    el = cfg["eligibility"]

    prices = load_prices(paths["clean_prices"])
    calendar = pd.DatetimeIndex(pd.read_parquet(paths["calendar"])["date"])
    start, end = pd.Timestamp(el["plot_start"]), pd.Timestamp(el["plot_end"])

    # Only in-sample rows are passed in, so nothing after plot_end is ever read into the counts.
    prices = prices[prices["date"] <= end]
    calendar = calendar[calendar <= end]
    month_ends = month_end_dates(calendar)
    month_ends = month_ends[month_ends >= start]

    counts = eligible_counts(
        prices, calendar, month_ends, el["lookback_months"], el["max_missing_days"]
    )
    counts.to_csv(paths["eligibility_csv"])

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.step(counts.index, counts.to_numpy(), where="post", color="#1f4e79", linewidth=1.8)
    ax.axhline(el["min_eligible_target"], color="#999999", linestyle="--", linewidth=1)
    ax.text(
        counts.index[0],
        el["min_eligible_target"] + 1,
        f"target: {el['min_eligible_target']}+",
        color="#666666",
        fontsize=9,
    )
    ax.axvline(pd.Timestamp("2010-01-01"), color="#c0504d", linewidth=1)
    ax.text(pd.Timestamp("2010-01-15"), 2, "planned start (2010)", color="#c0504d", fontsize=9)
    ax.set_title(
        "Eligible stocks per month-end (current Nifty 100 list, "
        f"{el['lookback_months']}m history, ≤{el['max_missing_days']} missing days)"
    )
    ax.set_ylabel("eligible stocks")
    ax.set_ylim(0, max(100, counts.max() + 5))
    ax.grid(axis="y", alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(paths["eligibility_plot"], dpi=150)

    first_ok = counts[counts >= el["min_eligible_target"]]
    print(counts.resample("YE").last().to_string())
    if len(first_ok):
        print(
            f"\nFirst month-end with {el['min_eligible_target']}+ eligible: "
            f"{first_ok.index[0]:%Y-%m-%d}"
        )
    print(f"Plot: {paths['eligibility_plot']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
