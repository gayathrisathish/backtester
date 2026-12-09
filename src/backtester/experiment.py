"""One momentum backtest + both benchmarks, saved as a run folder. Shared by every script.

Phase 7's run_momentum.py did all of this inline. Phase 8 needs the same run many times
(the robustness grid, the cost sensitivity check, the out-of-sample run), so the steps live
here once and every script calls them. That way a grid cell and the main run cannot drift
apart: they are the same code with different parameters.

The in-sample guard is enforced HERE, not only in the scripts: ``run_momentum_experiment``
refuses any period that ends after ``in_sample_end`` unless the caller passes
``allow_out_of_sample=True``. Only scripts/run_out_of_sample.py does that, after its freeze
checks (backtester.freeze). And ``load_market_data`` filters rows while reading the Parquet
files, so an in-sample run never even has 2019+ prices in memory.

pandas is used here for loading and for metrics only; the event loop itself is untouched.
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from backtester.benchmarks import equal_weight_benchmark, index_benchmark, run_engine
from backtester.config import repo_path
from backtester.execution import ExecutionSettings
from backtester.membership import Membership
from backtester.metrics import Metrics, compute_metrics
from backtester.portfolio import Portfolio
from backtester.reporting import file_sha256, make_run_id, save_run, trades_frame
from backtester.strategy import CrossSectionalMomentum

# Caveats written into every run's manifest.json (and shown by the dashboard).
COMMON_NOTES = [
    "Sharpe uses a risk-free rate of {rf:.1%} (CLAUDE.md decision). Indian T-bills paid roughly "
    "4-8% over this period, so this Sharpe is higher than an excess-return Sharpe would be.",
    "Cost rates are PLACEHOLDERS until verified (docs/COSTS.md); do not present them as accurate.",
    "{universe_note}",
    "Nifty 100 benchmark is a price index: no dividends (handicapped by ~1-1.5% a year vs the "
    "dividend-adjusted stocks) and no costs.",
    "Equal-weight benchmark trades through the same engine with the same costs, on the "
    "strategy's own signal dates.",
]
IN_SAMPLE_NOTE = (
    "In-sample run: it ends on or before in_sample_end ({ise}). The out-of-sample period has "
    "not been run."
)
OUT_OF_SAMPLE_NOTE = (
    "OUT-OF-SAMPLE run (after in_sample_end {ise}), made once by scripts/run_out_of_sample.py "
    "with rules frozen beforehand; the freeze record is in this manifest."
)

# Which universe a run used. v1 is the default everywhere; v2 only comes from Phase 9.
V1_UNIVERSE_NOTE = (
    "Universe = today's Nifty 100 list (survivorship bias: stocks that left the index are "
    "missing). It affects the strategy and the equal-weight benchmark alike."
)
V2_UNIVERSE_NOTE = (
    "Universe = point-in-time Nifty 100 membership (v2, Phase 9): on each signal date only "
    "that day's index members can be picked, by the strategy and the equal-weight benchmark "
    "alike. Ex-members with no Yahoo price data cannot be picked, so a little survivorship "
    "bias remains; docs/SURVIVORSHIP.md reports that coverage."
)

SERIES_LABELS = {"equal_weight": "Equal-weight universe", "nifty100": "Nifty 100 index"}


class OutOfSampleError(RuntimeError):
    """Raised when an in-sample tool is asked for dates after ``in_sample_end``."""


@dataclass(frozen=True)
class Period:
    """The dates of one run. Bars from ``warmup`` to ``start`` are history only (not replayed)."""

    warmup: date
    start: date
    end: date

    def __post_init__(self) -> None:
        if not self.warmup <= self.start <= self.end:
            raise ValueError(f"need warmup <= start <= end, got {self}")

    @classmethod
    def in_sample(cls, cfg: Mapping[str, Any]) -> Period:
        """The main in-sample period from config/backtest.yaml (warmup_start, start, end)."""
        return cls(_d(cfg["warmup_start"]), _d(cfg["start"]), _d(cfg["end"]))

    @classmethod
    def out_of_sample(cls, cfg: Mapping[str, Any]) -> Period:
        """The out-of-sample period from the ``out_of_sample`` section of the config."""
        oos = cfg["out_of_sample"]
        return cls(_d(oos["warmup_start"]), _d(oos["start"]), _d(oos["end"]))


def _d(value: Any) -> date:
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def check_in_sample(period: Period, in_sample_end: date) -> None:
    """Raise OutOfSampleError if the period reaches past the in-sample end."""
    if period.end > in_sample_end:
        raise OutOfSampleError(
            f"Refusing to run: end {period.end} is after the in-sample end {in_sample_end}. "
            "The out-of-sample period stays untouched until the rules are frozen "
            "(scripts/freeze_rules.py, then scripts/run_out_of_sample.py)."
        )


@dataclass
class MarketData:
    """Prices, index and calendar for one period, already cut to [warmup, end]."""

    prices: pd.DataFrame
    index_prices: pd.DataFrame
    calendar: list[date]
    symbols: list[str]
    files: dict[str, Path]

    def data_hashes(self) -> dict[str, str]:
        """SHA-256 of every input data file, so a saved run records exactly what it read."""
        return {k: file_sha256(p) for k, p in self.files.items()}


def data_files(data_cfg: Mapping[str, Any], prices_key: str = "clean_prices") -> dict[str, Path]:
    """The three cleaned files every backtest reads.

    ``prices_key`` picks the stock-price file from ``paths`` in config/data.yaml: the v1 file
    by default, or ``clean_prices_v2`` (v1 prices plus ex-members' prices) for Phase 9. The
    calendar and index files are the same for both, so v1 and v2 trade on identical days.
    """
    paths = data_cfg["paths"]
    return {
        prices_key: repo_path(paths[prices_key]),
        "calendar": repo_path(paths["calendar"]),
        "clean_index": repo_path(paths["clean_index"]),
    }


def load_market_data(
    data_cfg: Mapping[str, Any],
    period: Period,
    prices_key: str = "clean_prices",
    symbols: Sequence[str] | None = None,
) -> MarketData:
    """Read the cleaned Parquet files, keeping only rows from warm-up to end.

    The filter is applied while reading, so prices after ``period.end`` never reach memory.
    Stocks with no bar in the window (listed after ``end``) are left out: they could never be
    picked. ``symbols`` keeps only those stocks (Phase 9: the ex-members of the window).
    """
    files = data_files(data_cfg, prices_key)
    for path in files.values():
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run the Phase 1 scripts first.")
    window = [("date", ">=", pd.Timestamp(period.warmup)), ("date", "<=", pd.Timestamp(period.end))]
    prices = pd.read_parquet(files[prices_key], filters=window)
    if symbols is not None:
        prices = prices[prices["symbol"].isin(set(symbols))].reset_index(drop=True)
    prices["date"] = pd.to_datetime(prices["date"])
    index_prices = pd.read_parquet(files["clean_index"], filters=window)
    calendar = [
        d.date()
        for d in pd.DatetimeIndex(pd.read_parquet(files["calendar"], filters=window)["date"])
    ]
    symbols = sorted(prices["symbol"].unique())
    return MarketData(prices, index_prices, calendar, symbols, files)


def scale_costs(
    execution_cfg: Mapping[str, Any], multiplier: float, scale_slippage: bool = True
) -> dict[str, Any]:
    """A copy of the ``execution`` config with every cost multiplied by ``multiplier``.

    "Costs doubled" means: every fee rate AND every flat rupee amount (brokerage cap, DP
    charge) x2, plus slippage x2 if ``scale_slippage``. The GST RATE is left alone: GST is
    18% of the fees it applies to, so doubling those fees already doubles the GST paid.
    Doubling the rate as well would quadruple it.
    """
    if multiplier < 0:
        raise ValueError(f"cost multiplier cannot be negative, got {multiplier}")
    out = copy.deepcopy(dict(execution_cfg))
    out["costs"] = {
        k: (float(v) if k == "gst_rate" else float(v) * multiplier)
        for k, v in execution_cfg["costs"].items()
    }
    if scale_slippage:
        out["slippage_bps"] = float(execution_cfg["slippage_bps"]) * multiplier
    return out


@dataclass
class ExperimentResult:
    """What one saved run produced (the run folder holds everything else)."""

    run_dir: Path
    name: str
    labels: dict[str, str]
    metrics: dict[str, Metrics]
    universe_size: int
    period: Period


@dataclass
class BenchmarkCache:
    """Reuse the equal-weight benchmark across runs that would compute the identical thing.

    Every grid cell rebalances on the same month-ends with the same costs, so its equal-weight
    portfolio is the same; caching it makes the 9-cell grid roughly twice as fast. The key is
    everything that portfolio depends on, so a different input can never hit a stale entry.
    """

    entries: dict[tuple, Portfolio] = field(default_factory=dict)

    def get(self, key: tuple) -> Portfolio | None:
        """Return the cached benchmark portfolio for ``key``, if one was already run."""
        return self.entries.get(key)

    def put(self, key: tuple, portfolio: Portfolio) -> None:
        """Store a finished benchmark portfolio under ``key``."""
        self.entries[key] = portfolio


def run_momentum_experiment(
    cfg: Mapping[str, Any],
    data_cfg: Mapping[str, Any],
    *,
    market: MarketData,
    period: Period,
    momentum: Mapping[str, Any] | None = None,
    execution: Mapping[str, Any] | None = None,
    frictionless: bool = False,
    name: str,
    command: str,
    extra_notes: Sequence[str] = (),
    manifest_extra: Mapping[str, Any] | None = None,
    allow_out_of_sample: bool = False,
    benchmark_cache: BenchmarkCache | None = None,
    universe: Membership | None = None,
) -> ExperimentResult:
    """Run momentum + equal-weight + Nifty 100 over ``period`` and save one run folder.

    ``momentum`` / ``execution`` override the config's sections (the grid and the cost check
    use this); the saved config.yaml holds the values actually used, so every run folder is
    reproducible on its own and the dashboard's "settings that differ" view is accurate.

    ``universe`` (Phase 9) restricts the strategy AND the equal-weight benchmark to the
    point-in-time index members of each signal date. None = v1, today's list.
    """
    in_sample_end = _d(cfg["in_sample_end"])
    out_of_sample = period.end > in_sample_end
    if out_of_sample and not allow_out_of_sample:
        check_in_sample(period, in_sample_end)

    m = dict(momentum if momentum is not None else cfg["momentum"])
    exec_cfg = dict(execution if execution is not None else cfg["execution"])
    settings = ExecutionSettings() if frictionless else ExecutionSettings.from_config(exec_cfg)
    capital = float(cfg["initial_capital"])
    rep = cfg["reporting"]
    rf, periods = float(rep["risk_free_rate"]), int(rep["periods_per_year"])
    prices, calendar, symbols = market.prices, market.calendar, market.symbols

    # 1. The strategy.
    strategy = CrossSectionalMomentum.from_config(m, symbols, calendar, universe)
    portfolio, _ = run_engine(
        prices, calendar, symbols, strategy, period.start, period.end, capital, settings,
        period.warmup,
    )  # fmt: skip
    equity = portfolio.equity_frame()["total"].rename("strategy")
    rebalances = portfolio.rebalance_frame()
    signal_dates = [d.date() for d in rebalances.index]

    # 2. Equal-weight universe: same engine, same costs, same signal dates.
    key = (tuple(signal_dates), settings, period, tuple(symbols), capital, id(market), id(universe))
    ew = benchmark_cache.get(key) if benchmark_cache is not None else None
    if ew is None:
        ew = equal_weight_benchmark(
            prices, calendar, symbols, signal_dates, period.start, period.end, capital, settings,
            universe,
        )  # fmt: skip
        if benchmark_cache is not None:
            benchmark_cache.put(key, ew)
    ew_equity = ew.equity_frame()["total"].rename("equal_weight")

    # 3. Nifty 100 index on the same days.
    nifty = index_benchmark(market.index_prices, pd.DatetimeIndex(equity.index), capital)

    curves = pd.concat([equity, ew_equity, nifty], axis=1)
    labels = {
        "strategy": f"Momentum {m['lookback_months']}-{m['skip_months']}, top {m['top_n']}",
        **SERIES_LABELS,
    }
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

    # The config exactly as used: overridden sections and this run's dates.
    used = copy.deepcopy(dict(cfg))
    used.update(
        momentum=m,
        execution=exec_cfg,
        warmup_start=period.warmup.isoformat(),
        start=period.start.isoformat(),
        end=period.end.isoformat(),
    )
    ise = in_sample_end.isoformat()
    notes = [(OUT_OF_SAMPLE_NOTE if out_of_sample else IN_SAMPLE_NOTE).format(ise=ise)]
    universe_note = V1_UNIVERSE_NOTE if universe is None else V2_UNIVERSE_NOTE
    notes += [n.format(rf=rf, universe_note=universe_note) for n in COMMON_NOTES]
    if frictionless:
        notes.append("Frictionless run: no costs, no slippage, fractional shares.")
    notes += list(extra_notes)

    run_id = make_run_id(name)
    run_dir = save_run(
        repo_path(rep["runs_dir"]),
        run_id,
        config={"backtest": used, "data": dict(data_cfg)},
        equity=curves,
        labels=labels,
        metrics=metrics,
        rebalances=table,
        trades=trades_frame(portfolio.fills),
        manifest={
            "strategy": "cross_sectional_momentum",
            "frictionless": frictionless,
            "out_of_sample": out_of_sample,
            "command": command,
            "period": {
                "start": f"{equity.index[0]:%Y-%m-%d}",
                "end": f"{equity.index[-1]:%Y-%m-%d}",
            },
            "universe_size": len(symbols),
            "universe": (
                {"kind": "v1_current_list"}
                if universe is None
                else {
                    "kind": "v2_point_in_time",
                    "name": universe.name,
                    "coverage_start": universe.coverage_start.isoformat(),
                }
            ),
            "data_sha256": market.data_hashes(),
            "notes": notes,
            **(manifest_extra or {}),
        },
        title=labels["strategy"],
    )
    return ExperimentResult(run_dir, name, labels, metrics, len(symbols), period)


def momentum_name(m: Mapping[str, Any], prefix: str = "") -> str:
    """Run-folder name for a momentum setting, e.g. ``momentum-12-1-top10``."""
    base = f"momentum-{m['lookback_months']}-{m['skip_months']}-top{m['top_n']}"
    return f"{prefix}-{base}" if prefix else base


SUMMARY_ROWS = {
    "CAGR": ("cagr", "{:.2%}"),
    "Volatility (ann.)": ("annualized_volatility", "{:.2%}"),
    "Sharpe": ("sharpe", "{:.2f}"),
    "Max drawdown": ("max_drawdown", "{:.2%}"),
    "Turnover / year": ("annual_turnover", "{:.0%}"),
    "Total costs (₹)": ("total_costs", "{:,.0f}"),
    "Costs / year": ("annual_cost_drag", "{:.2%}"),
    "End value (₹)": ("end_value", "{:,.0f}"),
}


def summary_table(metrics: Mapping[str, Metrics], labels: Mapping[str, str]) -> pd.DataFrame:
    """Headline metrics side by side, formatted for the terminal."""
    out = {}
    for key, met in metrics.items():
        d = met.to_dict()
        out[labels[key]] = {
            row: ("-" if d[f] is None else fmt.format(d[f]))
            for row, (f, fmt) in SUMMARY_ROWS.items()
        }
    return pd.DataFrame(out)


def fail(message: str) -> int:
    """Print an error for a script and return its exit code."""
    print(message, file=sys.stderr)
    return 1
