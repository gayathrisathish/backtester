"""Run buy-and-hold on one stock through the event-driven engine and plot its equity curve.

Usage (from the repo root):
    uv run python scripts/run_buy_and_hold.py                    # symbol from config
    uv run python scripts/run_buy_and_hold.py --symbol TCS

Costs, slippage and whole shares come from the ``execution`` section of the config (Phase 4);
pass --frictionless to switch all three off (the Phase 2 behaviour). Reads the cleaned Parquet
files from Phase 1 and never downloads. Refuses to run past the in-sample end date.
"""

import argparse
import sys
from datetime import date

import matplotlib

matplotlib.use("Agg")  # write to file, no window needed
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from backtester.backtest import Backtest
from backtester.config import load_config, repo_path
from backtester.data import HistoricDataHandler
from backtester.execution import ExecutionSettings, SimulatedExecutionHandler
from backtester.portfolio import Portfolio
from backtester.strategy import BuyAndHold


def main() -> int:
    """Parse the command line, run, and return the exit code (0 = success)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="config/backtest.yaml")
    parser.add_argument("--symbol", help="override buy_and_hold.symbol from the config")
    parser.add_argument(
        "--frictionless", action="store_true", help="no costs, no slippage, fractional shares"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_paths = load_config(cfg["data_config"])["paths"]
    symbol = args.symbol or cfg["buy_and_hold"]["symbol"]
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

    data = HistoricDataHandler.from_parquet(
        repo_path(data_paths["clean_prices"]),
        repo_path(data_paths["calendar"]),
        [symbol],
        start,
        end,
    )
    settings = (
        ExecutionSettings()
        if args.frictionless
        else ExecutionSettings.from_config(cfg["execution"])
    )
    portfolio = Portfolio(data, cfg["initial_capital"])
    execution = SimulatedExecutionHandler(data, settings)
    backtest = Backtest(data, BuyAndHold(symbol), portfolio, execution)
    backtest.run()

    equity = portfolio.equity_frame()["total"]
    first_fill = portfolio.fills[0]
    print(f"Buy-and-hold {symbol}, {equity.index[0]:%Y-%m-%d} to {equity.index[-1]:%Y-%m-%d}")
    print(
        f"  Bought {first_fill.quantity:,.4f} shares at {first_fill.fill_price:,.2f} "
        f"(open of {first_fill.date}, incl. slippage)"
    )
    print(f"  Fees paid:    ₹{portfolio.total_commission:,.2f} (placeholder rates)")
    print(f"  Slippage:     ₹{portfolio.total_slippage:,.2f} ({settings.slippage_bps:g} bps)")
    print(f"  Cash left:    ₹{portfolio.cash:,.2f}")
    print(f"  Start equity: ₹{portfolio.initial_capital:,.0f}")
    print(f"  End equity:   ₹{equity.iloc[-1]:,.0f}")
    print(f"  Total return: {equity.iloc[-1] / portfolio.initial_capital - 1:+.2%}")
    if args.frictionless:
        print("  (Frictionless run: no costs, no slippage, fractional shares.)")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(equity.index, equity.to_numpy() / 1e5, color="#257de0", linewidth=2)
    label = "no costs" if args.frictionless else "with costs and slippage"
    ax.set_title(f"Buy-and-hold {symbol}: portfolio equity ({label})", color="#191919")
    ax.set_ylabel("equity (₹ lakh)", color="#666666")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.tick_params(colors="#666666")
    ax.grid(axis="y", alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = repo_path(cfg["output"]["plot"].format(symbol=symbol))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Plot: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
