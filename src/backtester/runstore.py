"""Read saved runs back from disk, for the dashboard (and notebooks).

Phase 7 writes one folder per run (docs/REPORTING.md). This module only READS those folders:
it never runs a backtest, never touches price data and never changes a parameter. That keeps
the dashboard a viewer: every number it shows was produced by a scripted run whose config and
git commit are saved next to the results.

Everything here is plain pandas / json / yaml (pandas is fine here: this is reporting, not the
event loop). The Streamlit page in dashboard/app.py is a thin layer on top of these functions,
so the logic can be tested without a browser.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from backtester.config import REPO_ROOT, load_config

SERIES = ("strategy", "equal_weight", "nifty100")
DEFAULT_LABELS = {
    "strategy": "Strategy",
    "equal_weight": "Equal-weight universe",
    "nifty100": "Nifty 100 index",
}


@dataclass(frozen=True)
class RunInfo:
    """What the run picker needs about one run, read from its manifest.json and config.yaml."""

    run_id: str
    path: Path
    created_at: datetime | None
    name: str  # the part of the folder name after the timestamp, e.g. momentum-12-1-top10
    strategy_label: str
    start: date | None
    end: date | None
    in_sample_end: date | None
    frictionless: bool
    commit: str | None
    uncommitted_changes: bool | None

    @property
    def out_of_sample(self) -> bool:
        """True if the run reaches past the in-sample end date saved in its own config.

        A run with no recorded in-sample end is treated as out-of-sample, so a run the
        dashboard cannot vouch for is hidden by default rather than shown by mistake.
        """
        if self.end is None or self.in_sample_end is None:
            return True
        return self.end > self.in_sample_end

    @property
    def short_commit(self) -> str:
        """First 7 characters of the git commit the run was made from."""
        return (self.commit or "unknown")[:7]

    def display_name(self) -> str:
        """Label for the run picker: when it ran, then its name."""
        when = f"{self.created_at:%d %b %Y, %H:%M}" if self.created_at else self.run_id
        return f"{self.name}  ·  {when}"


@dataclass
class Run:
    """Every file of one saved run, loaded into memory."""

    info: RunInfo
    manifest: dict[str, Any]
    config: dict[str, Any]
    metrics: dict[str, dict[str, Any]]
    equity: pd.DataFrame  # index date, one column per series, rupees
    drawdown: pd.DataFrame  # same shape, fractions <= 0
    monthly: pd.DataFrame  # long: month, series, return
    rebalances: pd.DataFrame  # index = signal date
    trades: pd.DataFrame
    labels: dict[str, str] = field(default_factory=dict)
    images: dict[str, Path] = field(default_factory=dict)

    @property
    def series(self) -> list[str]:
        """Names of the equity series saved in the run (strategy and benchmarks)."""
        return list(self.equity.columns)

    @property
    def backtest_config(self) -> dict[str, Any]:
        """The backtest part of config.yaml (run_momentum.py saves {backtest, data})."""
        return self.config.get("backtest", self.config)


# ----- discovering runs -----------------------------------------------------------------------


def _parse_date(value: Any) -> date | None:
    if value in (None, ""):
        return None
    try:
        return pd.Timestamp(str(value)).date()
    except (ValueError, TypeError):
        return None


def _fallback_in_sample_end() -> date | None:
    """The repo's own in_sample_end, for a run whose config does not record one."""
    try:
        return _parse_date(load_config(REPO_ROOT / "config" / "backtest.yaml").get("in_sample_end"))
    except (OSError, yaml.YAMLError):
        return None


def read_run_info(run_dir: Path) -> RunInfo:
    """Read the picker details of one run folder. Raises if manifest.json is missing or broken."""
    manifest = json.loads((run_dir / "manifest.json").read_text())
    config_path = run_dir / "config.yaml"
    config = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
    config = config or {}
    backtest = config.get("backtest", config)

    run_id = manifest.get("run_id", run_dir.name)
    # Folder names are <YYYY-MM-DD_HHMMSS>_<name> (reporting.make_run_id).
    parts = run_id.split("_", 2)
    name = parts[2] if len(parts) == 3 else run_id
    try:
        created = datetime.fromisoformat(manifest["created_at"])
    except (KeyError, ValueError, TypeError):
        created = None
    period = manifest.get("period", {})
    git = manifest.get("git", {}) or {}
    in_sample_end = _parse_date(backtest.get("in_sample_end")) or _fallback_in_sample_end()

    return RunInfo(
        run_id=run_id,
        path=run_dir,
        created_at=created,
        name=name,
        strategy_label=manifest.get("series", {}).get("strategy", DEFAULT_LABELS["strategy"]),
        start=_parse_date(period.get("start")),
        end=_parse_date(period.get("end")),
        in_sample_end=in_sample_end,
        frictionless=bool(manifest.get("frictionless", False)),
        commit=git.get("commit"),
        uncommitted_changes=git.get("uncommitted_changes"),
    )


def list_runs(runs_dir: Path) -> tuple[list[RunInfo], list[str]]:
    """Every readable run under ``runs_dir``, newest first, plus a list of folders skipped.

    A folder is skipped (and reported, not silently dropped) if its manifest is missing or
    unreadable, e.g. a run that crashed half-way through saving.
    """
    runs: list[RunInfo] = []
    skipped: list[str] = []
    if not runs_dir.is_dir():
        return runs, skipped
    for child in sorted(runs_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        try:
            runs.append(read_run_info(child))
        except (OSError, ValueError, yaml.YAMLError) as exc:
            skipped.append(f"{child.name}: {type(exc).__name__}")
    # Folder names start with a sortable timestamp, so reverse name order = newest first.
    runs.sort(key=lambda r: r.run_id, reverse=True)
    return runs, skipped


# ----- loading one run --------------------------------------------------------------------------


def _read_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs) if path.exists() else pd.DataFrame()


def load_run(run_dir: Path) -> Run:
    """Load every file of a run folder. Missing optional files come back as empty tables."""
    info = read_run_info(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    config = yaml.safe_load((run_dir / "config.yaml").read_text()) or {}
    metrics = json.loads((run_dir / "metrics.json").read_text())

    equity = pd.read_csv(run_dir / "equity.csv", index_col="date", parse_dates=["date"])
    dd_path = run_dir / "drawdown.csv"
    drawdown = (
        pd.read_csv(dd_path, index_col="date", parse_dates=["date"])
        if dd_path.exists()
        else equity / equity.cummax() - 1
    )
    monthly = _read_csv(run_dir / "monthly_returns.csv", parse_dates=["month"])
    rebalances = _read_csv(run_dir / "rebalances.csv", parse_dates=["date"])
    if not rebalances.empty:
        rebalances = rebalances.set_index("date")
    trades = _read_csv(run_dir / "trades.csv", parse_dates=["date"])

    labels = {s: DEFAULT_LABELS.get(s, s) for s in equity.columns}
    labels.update(manifest.get("series", {}))
    images = {p.stem: p for p in sorted(run_dir.glob("*.png"))}
    return Run(
        info=info,
        manifest=manifest,
        config=config,
        metrics=metrics,
        equity=equity,
        drawdown=drawdown,
        monthly=monthly,
        rebalances=rebalances,
        trades=trades,
        labels=labels,
        images=images,
    )


# ----- derived views (all computed from the saved files, nothing re-run) -----------------------


def monthly_grid(monthly: pd.DataFrame, series: str) -> pd.DataFrame:
    """Years x months (1..12) table of one series' monthly returns, plus a compounded 'Year'."""
    m = monthly[monthly["series"] == series]
    if m.empty:
        return pd.DataFrame(columns=[*range(1, 13), "Year"])
    grid = (
        m.assign(year=m["month"].dt.year, mon=m["month"].dt.month)
        .pivot_table(index="year", columns="mon", values="return", aggfunc="first")
        .reindex(columns=range(1, 13))
    )
    # Full-year return = compounded months that exist (a partial first/last year says so by
    # having blank months, it is not annualised).
    grid["Year"] = (1 + grid[list(range(1, 13))]).prod(axis=1, min_count=1) - 1
    return grid


def calendar_year_returns(equity: pd.DataFrame) -> pd.DataFrame:
    """Return of each series in each calendar year, from the last value of the previous year.

    The first year is measured from the first saved value (the starting capital).
    """
    year_end = equity.groupby(equity.index.year).last()
    base = year_end.shift(1)
    base.iloc[0] = equity.iloc[0]
    out = year_end / base - 1
    out.index.name = "year"
    return out


def rolling_returns(equity: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """Trailing ``window``-trading-day return of each series (252 ~ one year)."""
    return (equity / equity.shift(window) - 1).dropna(how="all")


def positions_after_fills(trades: pd.DataFrame) -> pd.DataFrame:
    """Shares held of every symbol at the end of each day that had a fill.

    Index = fill date, columns = symbols, values = shares (0 = not held). Rebuilt from the
    trade log alone: buys add, sells subtract, then a running total per symbol.
    """
    if trades.empty:
        return pd.DataFrame()
    signed = trades["quantity"].where(trades["side"].str.upper() == "BUY", -trades["quantity"])
    daily = (
        trades.assign(signed=signed)
        .pivot_table(index="date", columns="symbol", values="signed", aggfunc="sum")
        .fillna(0.0)
        .sort_index()
    )
    held = daily.cumsum()
    # Whole-share runs give exact integers; frictionless runs can leave float dust after a
    # full sell, which must read as "not held".
    return held.mask(held.abs() < 1e-6, 0.0)


def split_picks(picks: Any) -> list[str]:
    """The 'picks' cell of rebalances.csv ("A, B, C", best first) as a list."""
    if not isinstance(picks, str) or not picks.strip():
        return []
    return [p.strip() for p in picks.split(",") if p.strip()]


def holdings_by_rebalance(rebalances: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """One row per signal date: the target picks, the fill date, and what changed.

    Signals are decided on a month-end close and filled at the next open, so the fill date is
    the first trade date after the signal date (NaT if nothing traded afterwards).
    """
    if rebalances.empty:
        return pd.DataFrame(columns=["picks", "fill_date", "added", "removed"])
    trade_dates = pd.DatetimeIndex(sorted(trades["date"].unique())) if not trades.empty else None
    rows = []
    previous: list[str] = []
    for signal_date, row in rebalances.iterrows():
        picks = split_picks(row.get("picks"))
        fill_date = None
        if trade_dates is not None:
            later = trade_dates[trade_dates > signal_date]
            fill_date = later[0] if len(later) else None
        rows.append(
            {
                "signal_date": signal_date,
                "picks": picks,
                "fill_date": fill_date,
                "added": [p for p in picks if p not in previous],
                "removed": [p for p in previous if p not in picks],
            }
        )
        previous = picks
    return pd.DataFrame(rows).set_index("signal_date")


def membership_matrix(rebalances: pd.DataFrame) -> pd.DataFrame:
    """Signal dates x symbols: the pick's rank (1 = strongest momentum), NaN if not picked."""
    if rebalances.empty or "picks" not in rebalances:
        return pd.DataFrame()
    records = {
        d: {sym: rank for rank, sym in enumerate(split_picks(p), start=1)}
        for d, p in rebalances["picks"].items()
    }
    matrix = pd.DataFrame.from_dict(records, orient="index").sort_index()
    matrix.index.name = "date"
    return matrix


def costs_by_year(rebalances: pd.DataFrame) -> pd.DataFrame:
    """Fees and slippage paid at rebalances, summed per calendar year (rupees)."""
    cols = [c for c in ("commission", "slippage") if c in rebalances]
    if rebalances.empty or not cols:
        return pd.DataFrame(columns=["fees", "slippage"])
    out = rebalances[cols].groupby(rebalances.index.year).sum()
    out.index.name = "year"
    return out.rename(columns={"commission": "fees"})


def flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    """Nested dict -> {"a.b.c": value}, for showing which settings differ between runs."""
    if not isinstance(d, dict):
        return {prefix: d}
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        out.update(flatten(v, key) if isinstance(v, dict) else {key: v})
    return out


def config_differences(configs: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Settings that are not identical across runs: one row per setting, one column per run.

    Path-like keys (where files were read from or written to) are left out: they differ
    between machines without changing the backtest.
    """
    flat = {name: flatten(cfg) for name, cfg in configs.items()}
    keys = sorted(set().union(*[f.keys() for f in flat.values()])) if flat else []
    rows = {}
    for key in keys:
        if key.split(".")[-1] in {"data_config", "runs_dir"} or ".paths." in f".{key}.":
            continue
        values = [flat[n].get(key, "—") for n in flat]
        if len({json.dumps(v, default=str, sort_keys=True) for v in values}) > 1:
            rows[key] = [str(v) for v in values]
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(flat))


def finite(x: Any) -> float | None:
    """A metric value as a float, or None if missing / NaN (null in metrics.json)."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None
