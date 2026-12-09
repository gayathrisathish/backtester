"""Run the 12-1 momentum strategy and both benchmarks, then save a complete run folder.

Usage (from the repo root):
    uv run python scripts/run_momentum.py
    uv run python scripts/run_momentum.py --frictionless       # no costs, no slippage, fractions
    uv run python scripts/run_momentum.py --name first-look    # extra label in the folder name

Every parameter comes from config/backtest.yaml (dates, warm-up, `momentum`, `execution`,
`reporting`). Reads the cleaned Phase 1 Parquet files and never downloads. Refuses to run past
the in-sample end date. Three series are produced, all over the same trading days and starting
from the same capital:

- strategy:      12-1 momentum, top N, equal weight, monthly (the Phase 6 strategy);
- equal_weight:  every stock in the universe at 1/N, same engine, costs and rebalance dates;
- nifty100:      the Nifty 100 price index, rebased (no dividends, no costs).

Results go to runs/<timestamp>_<name>/ (see docs/REPORTING.md); a summary table is printed.
The work itself is in backtester.experiment, shared with the Phase 8 scripts.
"""

import argparse
import sys
from datetime import date

from backtester.config import load_config
from backtester.experiment import (
    OutOfSampleError,
    Period,
    check_in_sample,
    fail,
    load_market_data,
    momentum_name,
    run_momentum_experiment,
    summary_table,
)
from backtester.reporting import git_state


def main() -> int:
    """Parse the command line, run, and return the exit code (0 = success)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/backtest.yaml")
    parser.add_argument(
        "--frictionless", action="store_true", help="no costs, no slippage, fractional shares"
    )
    parser.add_argument("--name", default="", help="extra label for the run folder")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    period = Period.in_sample(cfg)
    try:
        # Checked before any data is read.
        check_in_sample(period, date.fromisoformat(str(cfg["in_sample_end"])))
        market = load_market_data(data_cfg, period)
    except (OutOfSampleError, FileNotFoundError) as exc:
        return fail(str(exc))

    name = momentum_name(cfg["momentum"])
    if args.frictionless:
        name += "-frictionless"
    if args.name:
        name += f"-{args.name}"
    result = run_momentum_experiment(
        cfg,
        data_cfg,
        market=market,
        period=period,
        frictionless=args.frictionless,
        name=name,
        command=" ".join(["scripts/run_momentum.py", *sys.argv[1:]]),
    )

    metrics, labels = result.metrics, result.labels
    eq = metrics["strategy"]
    print(
        f"{labels['strategy']}, {result.universe_size} stocks, {eq.start} to {eq.end}"
        + ("  (frictionless)" if args.frictionless else "")
    )
    print(summary_table(metrics, labels).to_string())
    rf = float(cfg["reporting"]["risk_free_rate"])
    print(f"\nSharpe uses a {rf:.0%} risk-free rate. Cost rates are placeholders.")
    print(f"Total return {eq.total_return:+.2%}")
    print(f"Saved run: {result.run_dir}")
    if git_state()["uncommitted_changes"]:
        print("Note: the code had uncommitted changes, so this run is not tied to one commit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
