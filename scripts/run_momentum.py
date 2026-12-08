"""Run the 12-1 cross-sectional momentum strategy on the in-sample period.

Usage (from the repo root):
    uv run python scripts/run_momentum.py
    uv run python scripts/run_momentum.py --frictionless     # no costs, no slippage, fractions

Every parameter comes from config/backtest.yaml (dates, warm-up, the `momentum` section, costs).
Reads the cleaned Phase 1 Parquet files and never downloads. Refuses to run past the in-sample
end date. Prints a short summary and writes one row per month-end (picks, turnover, costs) to
the CSV named in the config. Proper metrics, benchmarks and plots are Phase 7.
"""

import argparse
import sys
from datetime import date

import pandas as pd

from backtester.backtest import Backtest
from backtester.config import load_config, repo_path
from backtester.data import HistoricDataHandler
from backtester.execution import ExecutionSettings, SimulatedExecutionHandler
from backtester.portfolio import Portfolio
from backtester.strategy import CrossSectionalMomentum


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/backtest.yaml")
    parser.add_argument(
        "--frictionless", action="store_true", help="no costs, no slippage, fractional shares"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_paths = load_config(cfg["data_config"])["paths"]
    warmup = date.fromisoformat(str(cfg["warmup_start"]))
    start = date.fromisoformat(str(cfg["start"]))
    end = date.fromisoformat(str(cfg["end"]))
    in_sample_end = date.fromisoformat(str(cfg["in_sample_end"]))
    if end > in_sample_end:
        print(
            f"Refusing to run: end {end} is after the in-sample end {in_sample_end}. "
            "The out-of-sample period stays untouched until the rules are frozen.",
            file=sys.stderr,
        )
        return 1

    # Data preparation with pandas, before the event loop. Rows are filtered while the
    # Parquet file is read, so out-of-sample prices never even reach memory.
    prices_path = repo_path(data_paths["clean_prices"])
    cal_path = repo_path(data_paths["calendar"])
    for path in (prices_path, cal_path):
        if not path.exists():
            print(f"{path} not found. Run the Phase 1 scripts first.", file=sys.stderr)
            return 1
    window = [("date", ">=", pd.Timestamp(warmup)), ("date", "<=", pd.Timestamp(end))]
    prices = pd.read_parquet(prices_path, filters=window)
    prices["date"] = pd.to_datetime(prices["date"])
    # Today's Nifty 100 members that had not listed by `end` have no bars to replay; leave
    # them out (they could never have been picked anyway).
    symbols = sorted(prices["symbol"].unique())
    calendar = [
        d.date() for d in pd.DatetimeIndex(pd.read_parquet(cal_path, filters=window)["date"])
    ]

    data = HistoricDataHandler.from_frame(prices, calendar, symbols, start, end, warmup)
    strategy = CrossSectionalMomentum.from_config(cfg["momentum"], symbols, calendar)
    settings = (
        ExecutionSettings()
        if args.frictionless
        else ExecutionSettings.from_config(cfg["execution"])
    )
    portfolio = Portfolio(data, cfg["initial_capital"])
    Backtest(data, strategy, portfolio, SimulatedExecutionHandler(data, settings)).run()

    m = cfg["momentum"]
    equity = portfolio.equity_frame()["total"]
    rebalances = portfolio.rebalance_frame()
    print(
        f"Momentum {m['lookback_months']}-{m['skip_months']}, top {m['top_n']}, "
        f"{len(symbols)} stocks, {equity.index[0]:%Y-%m-%d} to {equity.index[-1]:%Y-%m-%d}"
    )
    print(f"  Rebalances:        {len(rebalances)} (first signal {rebalances.index[0]:%Y-%m-%d})")
    eligible = [len(s) for s in strategy.scores.values()]
    print(f"  Eligible stocks:   {min(eligible)} to {max(eligible)} per month-end")
    print(f"  Avg turnover:      {rebalances['turnover'].mean():.1%} per rebalance")
    print(f"  Fees paid:         ₹{portfolio.total_commission:,.0f} (placeholder rates)")
    print(f"  Slippage:          ₹{portfolio.total_slippage:,.0f} ({settings.slippage_bps:g} bps)")
    print(f"  Start equity:      ₹{portfolio.initial_capital:,.0f}")
    print(f"  End equity:        ₹{equity.iloc[-1]:,.0f}")
    print(f"  Total return:      {equity.iloc[-1] / portfolio.initial_capital - 1:+.2%}")
    if args.frictionless:
        print("  (Frictionless run: no costs, no slippage, fractional shares.)")

    picks = {
        pd.Timestamp(d): ", ".join(sorted(s, key=lambda x: (-s[x], x))[: m["top_n"]])
        for d, s in strategy.scores.items()
    }
    eligible_n = {pd.Timestamp(d): len(s) for d, s in strategy.scores.items()}
    table = rebalances.assign(eligible=pd.Series(eligible_n), picks=pd.Series(picks))
    out = repo_path(cfg["momentum_output"]["rebalances_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out)
    print(f"Per-rebalance table: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
