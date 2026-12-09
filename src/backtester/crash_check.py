"""The 2020 check: how did momentum do through the COVID crash and the rebound after it?

Why 2020 specifically: momentum's known weak spot is the "momentum crash". After a sharp
fall, the stocks that fell most (low momentum, not held) often bounce back hardest, while the
portfolio still holds last year's winners, so it can lag badly in the rebound. Academic
examples: 1932 and 2009. March 2020 is the out-of-sample period's sharpest fall and fastest
rebound, so it is the natural place to look.

Everything here reads a SAVED run folder (equity.csv, rebalances.csv). It never runs a
backtest and never reads prices, so it cannot change a result, only describe it. The crash
dates are not typed in: the peak and trough are found in the Nifty 100 series inside a
configured search window, and the same dates are used for all three series.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from backtester.reporting import SERIES_COLORS, TEXT, TEXT_2, _save, _style  # noqa: E402


@dataclass(frozen=True)
class CrashDates:
    """Peak before the fall, the trough, and the end of each rebound window (trading days)."""

    peak: pd.Timestamp
    trough: pd.Timestamp
    rebound_ends: dict[int, pd.Timestamp]  # months after the trough -> last trading day by then


def find_crash(
    benchmark: pd.Series, search_start: date, search_end: date, rebound_months: list[int]
) -> CrashDates:
    """Trough = lowest close in the window; peak = highest close in the window before it."""
    window = benchmark.loc[pd.Timestamp(search_start) : pd.Timestamp(search_end)].dropna()
    if len(window) < 2:
        raise ValueError(f"no data between {search_start} and {search_end}")
    trough = window.idxmin()
    before = window.loc[:trough]
    peak = before.idxmax()
    if peak == trough:
        raise ValueError("no fall found in the search window (the low is its first day)")
    ends = {}
    for k in rebound_months:
        target = trough + pd.DateOffset(months=k)
        if target > benchmark.index[-1]:
            raise ValueError(f"the run ends before {k} months after the trough")
        ends[k] = benchmark.loc[:target].index[-1]
    return CrashDates(peak, trough, ends)


def value_on(equity: pd.DataFrame, when: pd.Timestamp) -> pd.Series:
    """Each series' value on the last trading day on or before ``when``."""
    return equity.loc[:when].iloc[-1]


def window_returns(equity: pd.DataFrame, crash: CrashDates, year: int) -> pd.DataFrame:
    """Rows: the crash fall, each rebound window, the calendar year; columns: series."""
    rows: dict[str, pd.Series] = {}
    rows[f"Fall: {crash.peak:%d %b} to {crash.trough:%d %b %Y}"] = (
        value_on(equity, crash.trough) / value_on(equity, crash.peak) - 1
    )
    for k, end in crash.rebound_ends.items():
        rows[f"Rebound: trough + {k} months (to {end:%d %b %Y})"] = (
            value_on(equity, end) / value_on(equity, crash.trough) - 1
        )
    prior = equity.loc[: pd.Timestamp(year - 1, 12, 31)]
    start_value = prior.iloc[-1] if len(prior) else equity.iloc[0]
    rows[f"Calendar year {year}"] = value_on(equity, pd.Timestamp(year, 12, 31)) / start_value - 1
    table = pd.DataFrame(rows).T
    table.index.name = "window"
    if {"strategy", "equal_weight"} <= set(table.columns):
        table["strategy_minus_ew"] = table["strategy"] - table["equal_weight"]
    if {"strategy", "nifty100"} <= set(table.columns):
        table["strategy_minus_nifty"] = table["strategy"] - table["nifty100"]
    return table


def year_drawdowns(equity: pd.DataFrame, year: int) -> pd.Series:
    """Worst peak-to-trough fall of each series measured within the year only."""
    y = equity.loc[str(year)]
    return (y / y.cummax() - 1).min()


def monthly_in_year(equity: pd.DataFrame, year: int) -> pd.DataFrame:
    """Month-by-month returns of each series in the year (from the previous month's end)."""
    month_end = equity.groupby(equity.index.to_period("M")).last()
    rets = month_end.pct_change()
    first = equity.index[0].to_period("M")
    if first in rets.index:  # first month: from the starting value
        rets.loc[first] = month_end.loc[first] / equity.iloc[0] - 1
    out = rets[rets.index.year == year].copy()
    if {"strategy", "equal_weight"} <= set(out.columns):
        out["strategy_minus_ew"] = out["strategy"] - out["equal_weight"]
    out.index = out.index.strftime("%b %Y")
    out.index.name = "month"
    return out


def rebalances_in_year(rebalances: pd.DataFrame, year: int) -> pd.DataFrame:
    """Each signal date in the year: turnover, eligible count, picks, names added / dropped."""
    if rebalances.empty:
        return pd.DataFrame()
    reb = rebalances.sort_index()
    picks = reb["picks"].fillna("").map(lambda s: [p.strip() for p in s.split(",") if p.strip()])
    prev = picks.shift(1)
    rows = []
    for d in reb.index[reb.index.year == year]:
        now, before = picks.loc[d], prev.loc[d] if isinstance(prev.loc[d], list) else []
        rows.append(
            {
                "signal_date": f"{d:%Y-%m-%d}",
                "turnover": reb.loc[d, "turnover"],
                "eligible": reb.loc[d].get("eligible"),
                "added": ", ".join(p for p in now if p not in before),
                "dropped": ", ".join(p for p in before if p not in now),
                "picks": ", ".join(now),
            }
        )
    return pd.DataFrame(rows)


def plot_year(
    equity: pd.DataFrame, crash: CrashDates, year: int, labels: dict[str, str], path: Path
) -> Path:
    """Top: each series rebased to 100 at the start of the year, crash and rebound shaded.
    Bottom: momentum / equal weight (falling = momentum lagging the no-skill portfolio)."""
    prior = equity.loc[: pd.Timestamp(year - 1, 12, 31)]
    base = prior.iloc[-1] if len(prior) else equity.iloc[0]
    y = equity.loc[str(year)] / base * 100
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]}
    )
    for col in y.columns:
        ax.plot(y.index, y[col], color=SERIES_COLORS.get(col), lw=2, label=labels.get(col, col))
    last_end = max(crash.rebound_ends.values()) if crash.rebound_ends else crash.trough
    for a in (ax, ax2):
        a.axvspan(crash.peak, crash.trough, color="#ec4647", alpha=0.08, lw=0)
        a.axvspan(crash.trough, last_end, color="#257de0", alpha=0.06, lw=0)
    ax.axhline(100, color="#bdbdbd", lw=0.8)
    ax.set_ylabel(f"value, start of {year} = 100", color=TEXT_2)
    ax.set_title(
        f"{year}: crash (red band) and rebound (blue band), same dates for every series",
        color=TEXT, loc="left", fontsize=11,
    )  # fmt: skip
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax)
    if {"strategy", "equal_weight"} <= set(y.columns):
        rel = y["strategy"] / y["equal_weight"] * 100
        ax2.plot(rel.index, rel, color=TEXT, lw=1.5)
        ax2.axhline(100, color="#bdbdbd", lw=0.8)
        ax2.set_ylabel("momentum / EW", color=TEXT_2)
        ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    _style(ax2)
    fig.tight_layout()
    return _save(fig, path)
