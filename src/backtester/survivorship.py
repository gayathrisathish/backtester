"""Measuring survivorship bias: v1 (today's list) vs v2 (point-in-time membership), Phase 9.

The rules, costs and capital are the frozen ones; only the universe changes. So the gap between the
two runs is the survivorship bias:

    bias = v1 result - v2 result     (a positive CAGR gap = v1 overstated returns)

Everything here works on saved run folders and price tables, after the backtests have run.
pandas is fine here (reporting, not the event loop).

The coverage tables are part of the measurement. An ex-member that Yahoo has no prices for
(typically a company that merged away or delisted) can never be picked, even in v2. So v2
still has a little survivorship bias. The coverage tables show how much: how many
member-days on signal dates had no price, and which stocks they were.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from backtester.membership import Membership  # noqa: E402
from backtester.reporting import SERIES_COLORS, TEXT, TEXT_2, _save, _style  # noqa: E402
from backtester.runstore import Run, split_picks  # noqa: E402

# Metrics compared between v1 and v2, with how to print them.
GAP_METRICS = {
    "cagr": ("CAGR", "pct"),
    "annualized_volatility": ("Volatility (ann.)", "pct"),
    "sharpe": ("Sharpe", "num"),
    "max_drawdown": ("Max drawdown", "pct"),
    "annual_turnover": ("Turnover / year", "pct0"),
    "annual_cost_drag": ("Costs / year", "pct"),
    "end_value": ("End value (₹)", "rupees"),
}
SERIES = {"strategy": "Momentum", "equal_weight": "Equal weight", "nifty100": "Nifty 100 index"}


def extra_symbols(membership: Membership, have: Iterable[str]) -> list[str]:
    """Ever-members that are not in ``have`` (the v1 symbols): what v2 must download."""
    have = set(have)
    return [s for s in membership.symbols if s not in have]


def trading_days(calendar: Sequence[date], start: date, end: date) -> list[date]:
    """Trading days in ``calendar`` from ``start`` to ``end``, both inclusive."""
    return [d for d in calendar if start <= d <= end]


def coverage_by_symbol(
    membership: Membership,
    prices: pd.DataFrame,
    calendar: Sequence[date],
    start: date,
    end: date,
) -> pd.DataFrame:
    """One row per stock that was a member at some point in [start, end].

    member_days: trading days in the window on which it was in the index.
    days_with_bar: how many of those days have a price bar.
    status: "full" (a bar on every member day), "partial", or "none" (never any price: it can
    never be picked, which is the survivorship bias v2 cannot remove).
    """
    days = trading_days(calendar, start, end)
    have = {
        sym: set(pd.to_datetime(g).dt.date)
        for sym, g in prices.groupby("symbol")["date"]
    }  # fmt: skip
    rows = []
    for sym in membership.symbols_between(start, end):
        member = [d for d in days if membership.is_member(sym, d)]
        if not member:
            continue  # a spell that sits between two trading days only
        with_bar = sum(d in have.get(sym, ()) for d in member)
        status = "full" if with_bar == len(member) else ("none" if with_bar == 0 else "partial")
        rows.append(
            {
                "symbol": sym,
                "first_member_day": member[0],
                "last_member_day": member[-1],
                "member_days": len(member),
                "days_with_bar": with_bar,
                "coverage": with_bar / len(member),
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def coverage_by_date(
    membership: Membership, prices: pd.DataFrame, dates: Sequence[date]
) -> pd.DataFrame:
    """For each signal date: index members, how many have a price bar that day, who is missing."""
    bars = prices.assign(date=pd.to_datetime(prices["date"]).dt.date)
    by_day = bars.groupby("date")["symbol"].agg(set).to_dict()
    rows = []
    for d in dates:
        members = membership.members(d)
        traded = by_day.get(d, set())
        missing = sorted(members - traded)
        rows.append(
            {
                "date": d,
                "members": len(members),
                "members_with_bar": len(members) - len(missing),
                "missing": ", ".join(missing),
            }
        )
    return pd.DataFrame(rows)


def nonmember_picks(rebalances: pd.DataFrame, membership: Membership) -> pd.DataFrame:
    """Which of a run's picks were NOT index members on the signal date.

    For the v1 run this is the bias at work: stocks bought "because" they are in today's list,
    at a time when they were not in the index yet. For a v2 run it must always be empty.
    """
    rows = []
    for d, picks in rebalances["picks"].items():
        day = pd.Timestamp(d).date()
        names = split_picks(picks)
        outside = [s for s in names if not membership.is_member(s, day)]
        rows.append(
            {
                "date": day,
                "picks": len(names),
                "non_members": len(outside),
                "non_member_symbols": ", ".join(outside),
            }
        )
    return pd.DataFrame(rows)


def gap_table(
    v1: Mapping[str, Mapping[str, Any]], v2: Mapping[str, Mapping[str, Any]]
) -> pd.DataFrame:
    """v1, v2 and v1 - v2 for each series and metric (numbers, not formatted)."""
    rows = []
    for series, label in SERIES.items():
        if series not in v1 or series not in v2:
            continue
        for key, (name, kind) in GAP_METRICS.items():
            a, b = v1[series].get(key), v2[series].get(key)
            gap = None if a is None or b is None else a - b
            rows.append(
                {
                    "series": label,
                    "metric": name,
                    "kind": kind,
                    "v1": a,
                    "v2": b,
                    "v1_minus_v2": gap,
                }
            )
    return pd.DataFrame(rows)


def _fmt(x: Any, kind: str, signed: bool = False) -> str:
    if x is None or pd.isna(x):
        return "-"
    sign = "+" if signed else ""
    if kind == "pct":
        return f"{x:{sign}.1%}" if not signed else f"{x * 100:+.1f} pts"
    if kind == "pct0":
        return f"{x:{sign}.0%}" if not signed else f"{x * 100:+.0f} pts"
    if kind == "rupees":
        return f"{x:{sign},.0f}"
    return f"{x:{sign}.2f}"


def formatted_gap_table(gaps: pd.DataFrame) -> pd.DataFrame:
    """The gap table as strings, for summary.md and the terminal."""
    return pd.DataFrame(
        {
            "Series": gaps["series"],
            "Metric": gaps["metric"],
            "v1 (today's list)": [
                _fmt(v, k) for v, k in zip(gaps["v1"], gaps["kind"], strict=True)
            ],
            "v2 (point-in-time)": [
                _fmt(v, k) for v, k in zip(gaps["v2"], gaps["kind"], strict=True)
            ],
            "v1 - v2 (bias)": [
                _fmt(v, k, signed=True)
                for v, k in zip(gaps["v1_minus_v2"], gaps["kind"], strict=True)
            ],
        }
    )


def plot_v1_v2(v1: Run, v2: Run, title: str, path: Path) -> Path:
    """Equity of momentum and equal weight under both universes (solid v1, dashed v2), log scale.

    The Nifty 100 index is drawn once: it is the same in both runs (an index is point-in-time
    by construction, so it never had survivorship bias).
    """
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for series in ("strategy", "equal_weight"):
        color = SERIES_COLORS[series]
        ax.plot(v1.equity.index, v1.equity[series] / 1e5, color=color, lw=2,
                label=f"{SERIES[series]}, v1 today's list")  # fmt: skip
        ax.plot(v2.equity.index, v2.equity[series] / 1e5, color=color, lw=2, ls="--",
                label=f"{SERIES[series]}, v2 point-in-time")  # fmt: skip
    ax.plot(v2.equity.index, v2.equity["nifty100"] / 1e5, color=SERIES_COLORS["nifty100"], lw=1.5,
            label="Nifty 100 index (same in both)")  # fmt: skip
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylabel("value, ₹ lakh (log scale)", color=TEXT_2)
    ax.set_title(title, color=TEXT, loc="left", fontsize=11)
    _style(ax)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    return _save(fig, path)


def summary_markdown(
    *,
    window_label: str,
    v1: Run,
    v2: Run,
    gaps: pd.DataFrame,
    by_symbol: pd.DataFrame,
    by_date: pd.DataFrame,
    v1_nonmembers: pd.DataFrame,
    notes: Sequence[str] = (),
) -> str:
    """summary.md for one window: the gap, where it comes from, and what v2 still misses."""
    p1, p2 = v1.manifest.get("period", {}), v2.manifest.get("period", {})
    member_days = int(by_date["members"].sum())
    covered = int(by_date["members_with_bar"].sum())
    none = by_symbol[by_symbol["status"] == "none"]
    partial = by_symbol[by_symbol["status"] == "partial"]
    picks = int(v1_nonmembers["picks"].sum())
    outside = int(v1_nonmembers["non_members"].sum())
    gap_md = _markdown(formatted_gap_table(gaps))
    cagr = gaps[(gaps["series"] == "Momentum") & (gaps["metric"] == "CAGR")]["v1_minus_v2"]
    ew = gaps[(gaps["series"] == "Equal weight") & (gaps["metric"] == "CAGR")]["v1_minus_v2"]

    lines = [
        f"# Survivorship bias, {window_label}",
        "",
        f"- v1 run (today's Nifty 100 list): `{v1.info.run_id}`, "
        f"{p1.get('start')} to {p1.get('end')}",
        f"- v2 run (point-in-time membership): `{v2.info.run_id}`, "
        f"{p2.get('start')} to {p2.get('end')}",
        "- Same frozen rules, costs, capital and trading days; only the universe differs.",
        "",
        "## The gap (bias = v1 - v2)",
        "",
        gap_md,
        "",
    ]
    if len(cagr) and len(ew):
        lines += [
            f"CAGR, v1 minus v2: momentum {_fmt(cagr.iloc[0], 'pct', True)}, equal weight "
            f"{_fmt(ew.iloc[0], 'pct', True)}. Positive = today's list overstated the return. "
            "The equal-weight gap is the bias of the universe alone (no stock picking); the "
            "momentum gap is how much of it reached the strategy's result.",
            "",
        ]
    lines += [
        "## Where the v1 bias comes from",
        "",
        f"{outside} of v1's {picks} picks ({_ratio(outside, picks)}) were stocks that were NOT in "
        "the Nifty 100 on the day they were picked: they are in v1 only because they are in "
        "today's list. Details: `v1_nonmember_picks.csv`.",
        "",
        "## What v2 still misses (data coverage)",
        "",
        f"- On the signal dates there were {member_days:,} member-days; {covered:,} "
        f"({_ratio(covered, member_days)}) had a price bar. The rest could not be picked.",
        f"- Ex-members with NO Yahoo price data in this window ({len(none)}): "
        + (", ".join(none["symbol"]) if len(none) else "none")
        + ".",
        f"- Members with partial data ({len(partial)}): "
        + (", ".join(partial["symbol"]) if len(partial) else "none")
        + ".",
        "- Stocks with no data are mostly companies that merged away or delisted. Their "
        "absence leaves a little survivorship bias in v2, in an unknown direction (a merger "
        "is often at a premium; a delisting is often a collapse). Details: "
        "`coverage_by_symbol.csv`, `coverage_by_date.csv`.",
        "",
        "## Caveats",
        "",
        "- Point-in-time membership is an independent reconstruction from NSE press releases "
        "(data/constituents/pit/SOURCE.md), not an official file.",
        "- Starts 2015: there is no point-in-time list for 2010-2014, so the main 2010-2018 "
        "in-sample result has no v2 counterpart.",
        "- Same caveats as every run: placeholder cost rates, Sharpe at 0% risk-free, Nifty 100 "
        "is a price index (no dividends).",
        *[f"- {n}" for n in notes],
        "",
    ]
    return "\n".join(lines)


def _ratio(a: int, b: int) -> str:
    return f"{a / b:.1%}" if b else "-"


def _markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.to_numpy()]
    return "\n".join(out)
