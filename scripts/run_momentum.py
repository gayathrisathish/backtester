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
"""

import argparse
import sys
from datetime import date

import pandas as pd

from backtester.benchmarks import equal_weight_benchmark, index_benchmark, run_engine
from backtester.config import load_config, repo_path
from backtester.execution import ExecutionSettings
from backtester.metrics import compute_metrics
from backtester.reporting import file_sha256, git_state, make_run_id, save_run, trades_frame
from backtester.strategy import CrossSectionalMomentum

LABELS = {
    "strategy": "Momentum 12-1, top 10",  # replaced below with the configured values
    "equal_weight": "Equal-weight universe",
    "nifty100": "Nifty 100 index",
}

NOTES = [
    "In-sample run: it ends on or before in_sample_end ({ise}). The out-of-sample period has "
    "not been run.",
    "Sharpe uses a risk-free rate of {rf:.1%} (CLAUDE.md decision). Indian T-bills paid roughly "
    "4-8% over this period, so this Sharpe is higher than an excess-return Sharpe would be.",
    "Cost rates are PLACEHOLDERS until verified (docs/COSTS.md); do not present them as accurate.",
    "Universe = today's Nifty 100 list (survivorship bias: stocks that left the index are "
    "missing). It affects the strategy and the equal-weight benchmark alike.",
    "Nifty 100 benchmark is a price index: no dividends (handicapped by ~1-1.5% a year vs the "
    "dividend-adjusted stocks) and no costs.",
    "Equal-weight benchmark trades through the same engine with the same costs, on the "
    "strategy's own signal dates.",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/backtest.yaml")
    parser.add_argument(
        "--frictionless", action="store_true", help="no costs, no slippage, fractional shares"
    )
    parser.add_argument("--name", default="", help="extra label for the run folder")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = load_config(cfg["data_config"])
    data_paths = data_cfg["paths"]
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
    # Parquet files are read, so out-of-sample prices never even reach memory.
    prices_path = repo_path(data_paths["clean_prices"])
    cal_path = repo_path(data_paths["calendar"])
    index_path = repo_path(data_paths["clean_index"])
    for path in (prices_path, cal_path, index_path):
        if not path.exists():
            print(f"{path} not found. Run the Phase 1 scripts first.", file=sys.stderr)
            return 1
    window = [("date", ">=", pd.Timestamp(warmup)), ("date", "<=", pd.Timestamp(end))]
    prices = pd.read_parquet(prices_path, filters=window)
    prices["date"] = pd.to_datetime(prices["date"])
    index_prices = pd.read_parquet(index_path, filters=window)
    # Today's Nifty 100 members that had not listed by `end` have no bars to replay; leave
    # them out (they could never have been picked anyway).
    symbols = sorted(prices["symbol"].unique())
    calendar = [
        d.date() for d in pd.DatetimeIndex(pd.read_parquet(cal_path, filters=window)["date"])
    ]

    settings = (
        ExecutionSettings()
        if args.frictionless
        else ExecutionSettings.from_config(cfg["execution"])
    )
    capital = float(cfg["initial_capital"])
    m = cfg["momentum"]
    rep = cfg["reporting"]

    # 1. The strategy.
    strategy = CrossSectionalMomentum.from_config(m, symbols, calendar)
    portfolio, _ = run_engine(
        prices, calendar, symbols, strategy, start, end, capital, settings, warmup
    )
    equity = portfolio.equity_frame()["total"].rename("strategy")
    rebalances = portfolio.rebalance_frame()
    signal_dates = [d.date() for d in rebalances.index]

    # 2. Equal-weight universe, same engine, same costs, same signal dates.
    ew = equal_weight_benchmark(
        prices, calendar, symbols, signal_dates, start, end, capital, settings
    )
    ew_equity = ew.equity_frame()["total"].rename("equal_weight")

    # 3. Nifty 100 index on the same days.
    nifty = index_benchmark(index_prices, pd.DatetimeIndex(equity.index), capital)

    curves = pd.concat([equity, ew_equity, nifty], axis=1)
    labels = dict(LABELS)
    labels["strategy"] = f"Momentum {m['lookback_months']}-{m['skip_months']}, top {m['top_n']}"
    rf, periods = float(rep["risk_free_rate"]), int(rep["periods_per_year"])
    metrics = {
        "strategy": compute_metrics(equity, rebalances, capital, rf, periods),
        "equal_weight": compute_metrics(ew_equity, ew.rebalance_frame(), capital, rf, periods),
        "nifty100": compute_metrics(nifty, None, capital, rf, periods),
    }

    picks = {
        pd.Timestamp(d): ", ".join(sorted(s, key=lambda x: (-s[x], x))[: m["top_n"]])
        for d, s in strategy.scores.items()
    }
    eligible_n = {pd.Timestamp(d): len(s) for d, s in strategy.scores.items()}
    table = rebalances.assign(eligible=pd.Series(eligible_n), picks=pd.Series(picks))

    name = f"momentum-{m['lookback_months']}-{m['skip_months']}-top{m['top_n']}"
    if args.frictionless:
        name += "-frictionless"
    if args.name:
        name += f"-{args.name}"
    run_id = make_run_id(name)
    data_files = {
        "clean_prices": prices_path,
        "calendar": cal_path,
        "clean_index": index_path,
    }
    run_dir = save_run(
        repo_path(rep["runs_dir"]),
        run_id,
        config={"backtest": cfg, "data": data_cfg},
        equity=curves,
        labels=labels,
        metrics=metrics,
        rebalances=table,
        trades=trades_frame(portfolio.fills),
        manifest={
            "strategy": "cross_sectional_momentum",
            "frictionless": args.frictionless,
            "command": " ".join(["scripts/run_momentum.py", *sys.argv[1:]]),
            "period": {
                "start": f"{equity.index[0]:%Y-%m-%d}",
                "end": f"{equity.index[-1]:%Y-%m-%d}",
            },
            "universe_size": len(symbols),
            "data_sha256": {k: file_sha256(p) for k, p in data_files.items()},
            "notes": [n.format(rf=rf, ise=in_sample_end) for n in NOTES]
            + (
                ["Frictionless run: no costs, no slippage, fractional shares."]
                if args.frictionless
                else []
            ),
        },
        title=labels["strategy"],
    )

    print(
        f"{labels['strategy']}, {len(symbols)} stocks, "
        f"{equity.index[0]:%Y-%m-%d} to {equity.index[-1]:%Y-%m-%d}"
        + ("  (frictionless)" if args.frictionless else "")
    )
    print(summary_table(metrics, labels).to_string())
    print(f"\nSharpe uses a {rf:.0%} risk-free rate. Cost rates are placeholders.")
    print(f"Total return {metrics['strategy'].total_return:+.2%}")
    print(f"Saved run: {run_dir}")
    if git_state()["uncommitted_changes"]:
        print("Note: the code had uncommitted changes, so this run is not tied to one commit.")
    return 0


def summary_table(metrics: dict, labels: dict) -> pd.DataFrame:
    """Headline metrics side by side, formatted for the terminal."""
    rows = {
        "CAGR": ("cagr", "{:.2%}"),
        "Volatility (ann.)": ("annualized_volatility", "{:.2%}"),
        "Sharpe": ("sharpe", "{:.2f}"),
        "Max drawdown": ("max_drawdown", "{:.2%}"),
        "Turnover / year": ("annual_turnover", "{:.0%}"),
        "Total costs (₹)": ("total_costs", "{:,.0f}"),
        "Costs / year": ("annual_cost_drag", "{:.2%}"),
        "End value (₹)": ("end_value", "{:,.0f}"),
    }
    out = {}
    for key, m in metrics.items():
        d = m.to_dict()
        out[labels[key]] = {
            row: ("-" if d[field] is None else fmt.format(d[field]))
            for row, (field, fmt) in rows.items()
        }
    return pd.DataFrame(out)


if __name__ == "__main__":
    sys.exit(main())
